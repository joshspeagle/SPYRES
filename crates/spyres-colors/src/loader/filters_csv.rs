// SPDX-License-Identifier: GPL-3.0-or-later
//! Instrument filter passband loaders and SED CSV writer
//! (`colors_utils.f90`, `colors_history.f90`, `synthetic.f90`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::filters_data::{JOHNSON_FILTERS, JOHNSON_FILTER_NAMES};
use crate::photometry::{
    compute_ab_zero_point, compute_st_zero_point, compute_vega_zero_point,
};
use crate::types::ColorsError;
use crate::utils::remove_dat;

use super::atmosphere::{parse_fortran_f64, VegaSpectrum};
use super::paths::{
    is_canon_builtin_key, resolve_colors_path, CANON_GAIA_INST,
    CANON_JOHNSON_INST, CANON_VEGA_SED,
};
use super::LoadedFilter;

/// Parses a photometric filter transmission curve file `(wavelength,
/// transmission)` (`colors/private/colors_utils.f90:165-217`).
///
/// # Errors
/// Returns [`ColorsError::IoError`] if the file cannot be read or
/// [`ColorsError::InvalidData`] if numeric parsing fails or fewer than 2 rows
/// exist.
pub fn load_filter_file(
    path: &Path,
) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
    let text = fs::read_to_string(path).map_err(|e| ColorsError::IoError {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    parse_filter_text(&text, &path.display().to_string())
}

fn parse_filter_text(
    text: &str,
    label: &str,
) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .peekable();
    // Skip column header (`Wavelength,Transmission`) if first non-comment row
    // is non-numeric, matching `colors_utils.f90:load_filter`.
    if let Some(&first) = lines.peek() {
        let first_tok = first
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .find(|t| !t.is_empty())
            .unwrap_or("");
        if parse_fortran_f64(first_tok).is_err() {
            lines.next();
        }
    }

    let mut wavelengths = Vec::new();
    let mut transmission = Vec::new();
    for line in lines {
        let mut toks = line
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|t| !t.is_empty());
        let (Some(w_s), Some(t_s)) = (toks.next(), toks.next()) else {
            continue;
        };
        let w =
            parse_fortran_f64(w_s).map_err(|e| ColorsError::InvalidData {
                context: "load_filter_file",
                detail: format!("invalid wavelength '{w_s}' in '{label}': {e}"),
            })?;
        let t =
            parse_fortran_f64(t_s).map_err(|e| ColorsError::InvalidData {
                context: "load_filter_file",
                detail: format!(
                    "invalid transmission '{t_s}' in '{label}': {e}"
                ),
            })?;
        wavelengths.push(w);
        transmission.push(t);
    }
    if wavelengths.len() < 2 {
        return Err(ColorsError::InvalidData {
            context: "load_filter_file",
            detail: format!("filter '{label}' contains fewer than 2 rows"),
        });
    }
    Ok((wavelengths, transmission))
}

/// Reads filter identifiers from an instrument directory's index file (or
/// canonical built-in Johnson/Gaia defaults) without loading Vega or SED cubes
/// (`colors/private/colors_utils.f90:read_strings_from_file`,
/// `colors/private/colors_history.f90:how_many_colors_history_columns`).
pub(super) fn read_instrument_filter_names(
    instrument: &str,
    case_dir: Option<&Path>,
) -> Result<Vec<String>, ColorsError> {
    match resolve_colors_path(instrument, case_dir, true) {
        Ok(dir) => {
            let (_dir, fnames) = read_instrument_index_lines(&dir)?;
            Ok(fnames
                .into_iter()
                .map(|raw| remove_dat(&raw).to_string())
                .collect())
        }
        Err(err) => {
            if is_canon_builtin_key(instrument, CANON_JOHNSON_INST) {
                Ok(JOHNSON_FILTER_NAMES
                    .iter()
                    .map(|&s| s.to_string())
                    .collect())
            } else if is_canon_builtin_key(instrument, CANON_GAIA_INST) {
                Ok(["G", "Gbp", "Grp", "Grvs"]
                    .into_iter()
                    .map(str::to_string)
                    .collect())
            } else {
                Err(err)
            }
        }
    }
}

fn read_instrument_index_lines(
    dir: &Path,
) -> Result<(std::path::PathBuf, Vec<String>), ColorsError> {
    let basename_os = if let Some(name) = dir.file_name() {
        name.to_os_string()
    } else {
        let canon = dir.canonicalize().map_err(|e| ColorsError::IoError {
            path: dir.display().to_string(),
            detail: e.to_string(),
        })?;
        canon
            .file_name()
            .ok_or_else(|| ColorsError::InvalidControl {
                name: "instrument",
                detail: format!(
                    "cannot determine index filename for '{}'",
                    dir.display()
                ),
            })?
            .to_os_string()
    };
    let index_path = dir.join(&basename_os);
    let index_text =
        fs::read_to_string(&index_path).map_err(|e| ColorsError::IoError {
            path: index_path.display().to_string(),
            detail: e.to_string(),
        })?;
    let fnames = index_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect();
    Ok((dir.to_path_buf(), fnames))
}

fn validate_positive_zp(
    context: &'static str,
    zp: f64,
) -> Result<f64, ColorsError> {
    if zp > 0.0 && zp.is_finite() {
        Ok(zp)
    } else {
        Err(ColorsError::NonPositiveFlux { context, flux: zp })
    }
}

pub(super) fn load_instrument_filters(
    instrument: &str,
    vega_opt: Option<&VegaSpectrum>,
    case_dir: Option<&Path>,
) -> Result<Vec<LoadedFilter>, ColorsError> {
    match resolve_colors_path(instrument, case_dir, true) {
        Ok(dir) => {
            let Some(vega) = vega_opt else {
                return Err(ColorsError::IoError {
                    path: String::from(CANON_VEGA_SED),
                    detail: String::from(
                        "Vega SED file is required on disk for on-disk \
                         filter sets",
                    ),
                });
            };
            let (dir, fnames) = read_instrument_index_lines(&dir)?;
            let mut out = Vec::with_capacity(fnames.len());
            for fname in &fnames {
                let fpath = dir.join(fname);
                let (fw, ft) = load_filter_file(&fpath)?;
                let vega_zp = validate_positive_zp(
                    "load_instrument_filters (vega_zero_point)",
                    compute_vega_zero_point(
                        &vega.wavelengths,
                        &vega.fluxes,
                        &fw,
                        &ft,
                    )?,
                )?;
                let ab_zp = validate_positive_zp(
                    "load_instrument_filters (ab_zero_point)",
                    compute_ab_zero_point(&fw, &ft)?,
                )?;
                let st_zp = validate_positive_zp(
                    "load_instrument_filters (st_zero_point)",
                    compute_st_zero_point(&fw, &ft)?,
                )?;
                out.push(LoadedFilter {
                    raw_filename: fname.clone(),
                    name: remove_dat(fname).to_string(),
                    wavelengths: fw,
                    transmission: ft,
                    vega_zero_point: vega_zp,
                    ab_zero_point: ab_zp,
                    st_zero_point: st_zp,
                });
            }
            Ok(out)
        }
        Err(err) => {
            if is_canon_builtin_key(instrument, CANON_JOHNSON_INST) {
                builtin_johnson_loaded_filters(vega_opt)
            } else if is_canon_builtin_key(instrument, CANON_GAIA_INST) {
                builtin_gaia_loaded_filters(vega_opt)
            } else {
                Err(err)
            }
        }
    }
}

pub(super) fn builtin_johnson_loaded_filters(
    vega_opt: Option<&VegaSpectrum>,
) -> Result<Vec<LoadedFilter>, ColorsError> {
    JOHNSON_FILTERS
        .iter()
        .map(|f| {
            let vega_zp = match vega_opt {
                Some(v) => validate_positive_zp(
                    "builtin_johnson_loaded_filters (vega_zero_point)",
                    compute_vega_zero_point(
                        &v.wavelengths,
                        &v.fluxes,
                        f.wavelengths,
                        f.transmission,
                    )?,
                )?,
                None => f.vega_zero_point,
            };
            Ok(LoadedFilter {
                raw_filename: format!("{}.dat", f.name),
                name: f.name.to_string(),
                wavelengths: f.wavelengths.to_vec(),
                transmission: f.transmission.to_vec(),
                vega_zero_point: vega_zp,
                ab_zero_point: f.ab_zero_point,
                st_zero_point: f.st_zero_point,
            })
        })
        .collect()
}

pub(super) fn builtin_gaia_loaded_filters(
    vega_opt: Option<&VegaSpectrum>,
) -> Result<Vec<LoadedFilter>, ColorsError> {
    // Verbatim MESA 26.4.1 `data/colors_data/filters/GAIA/GAIA` curves with
    // exact Vega zero-point fluxes computed against `vega_flam.csv`.
    const GAIA_BANDS: [(&str, &str, &str, f64); 4] = [
        (
            "G",
            "G.dat",
            include_str!("../../data/gaia/G.dat"),
            4.69633530055375771e-12,
        ),
        (
            "Gbp",
            "Gbp.dat",
            include_str!("../../data/gaia/Gbp.dat"),
            4.03333366396942215e-09,
        ),
        (
            "Grp",
            "Grp.dat",
            include_str!("../../data/gaia/Grp.dat"),
            1.54248206144501547e-11,
        ),
        (
            "Grvs",
            "Grvs.dat",
            include_str!("../../data/gaia/Grvs.dat"),
            8.86733979418697526e-10,
        ),
    ];

    GAIA_BANDS
        .iter()
        .map(|&(name, raw_filename, body, precomputed_vega_zp)| {
            let (fw, ft) = parse_filter_text(body, raw_filename)?;
            let vega_zp = match vega_opt {
                Some(v) => validate_positive_zp(
                    "builtin_gaia_loaded_filters (vega_zero_point)",
                    compute_vega_zero_point(
                        &v.wavelengths,
                        &v.fluxes,
                        &fw,
                        &ft,
                    )?,
                )?,
                None => precomputed_vega_zp,
            };
            let ab_zp = validate_positive_zp(
                "builtin_gaia_loaded_filters (ab_zero_point)",
                compute_ab_zero_point(&fw, &ft)?,
            )?;
            let st_zp = validate_positive_zp(
                "builtin_gaia_loaded_filters (st_zero_point)",
                compute_st_zero_point(&fw, &ft)?,
            )?;
            Ok(LoadedFilter {
                raw_filename: raw_filename.to_string(),
                name: name.to_string(),
                wavelengths: fw,
                transmission: ft,
                vega_zero_point: vega_zp,
                ab_zero_point: ab_zp,
                st_zero_point: st_zp,
            })
        })
        .collect()
}

pub(crate) fn write_sed_csv_arrays(
    results_dir: &Path,
    filter_stem: &str,
    wavelengths: &[f64],
    fluxes: &[f64],
    filter_wavelengths: &[f64],
    filter_trans: &[f64],
    convolved_flux: &[f64],
    sed_per_model: bool,
    model_number: usize,
) -> Result<(), ColorsError> {
    let fname = if sed_per_model {
        format!("{filter_stem}_SED_{model_number:08}.csv")
    } else {
        format!("{filter_stem}_SED.csv")
    };
    let path = results_dir.join(fname);
    let max_size = wavelengths.len().max(filter_wavelengths.len());
    let mut out = String::with_capacity(64 + max_size * 80);
    out.push_str(
        "wavelengths,fluxes,convolved_flux,filter_wavelengths,filter_trans\n",
    );
    for i in 0..max_size {
        let wv = wavelengths.get(i).copied().unwrap_or(0.0);
        let fl = fluxes.get(i).copied().unwrap_or(0.0);
        let cf = convolved_flux.get(i).copied().unwrap_or(0.0);
        let fwv = filter_wavelengths.get(i).copied().unwrap_or(0.0);
        let ftr = filter_trans.get(i).copied().unwrap_or(0.0);
        push_fortran_es14_6(&mut out, wv);
        out.push(',');
        push_fortran_es14_6(&mut out, fl);
        out.push(',');
        push_fortran_es14_6(&mut out, cf);
        out.push(',');
        push_fortran_es14_6(&mut out, fwv);
        out.push(',');
        push_fortran_es14_6(&mut out, ftr);
        out.push('\n');
    }
    fs::write(&path, out).map_err(|e| ColorsError::IoError {
        path: path.display().to_string(),
        detail: e.to_string(),
    })
}

pub(super) fn write_sed_csv(
    results_dir: &Path,
    filt: &LoadedFilter,
    wavelengths: &[f64],
    fluxes: &[f64],
    filter_on_sed: &[f64],
    sed_per_model: bool,
    model_number: usize,
) -> Result<(), ColorsError> {
    let convolved: Vec<f64> = wavelengths
        .iter()
        .enumerate()
        .map(|(i, _)| {
            fluxes.get(i).copied().unwrap_or(0.0)
                * filter_on_sed.get(i).copied().unwrap_or(0.0)
        })
        .collect();
    write_sed_csv_arrays(
        results_dir,
        &filt.name,
        wavelengths,
        fluxes,
        &filt.wavelengths,
        &filt.transmission,
        &convolved,
        sed_per_model,
        model_number,
    )
}

fn push_fortran_es14_6(out: &mut String, val: f64) {
    if !val.is_finite() {
        let _ = write!(out, "{val:>14}");
        return;
    }
    let raw = format!("{val:.6E}");
    if let Some((mant, exp_str)) = raw.split_once('E') {
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        let abs_exp = exp.unsigned_abs();
        let formatted = if abs_exp < 100 {
            format!("{mant}E{sign}{abs_exp:02}")
        } else {
            format!("{mant}E{sign}{abs_exp}")
        };
        let _ = write!(out, "{formatted:>14}");
    } else {
        let _ = write!(out, "{raw:>14}");
    }
}
