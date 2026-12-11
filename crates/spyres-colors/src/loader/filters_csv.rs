// SPDX-License-Identifier: GPL-3.0-or-later
//! Instrument filter passband loaders and SED CSV writer
//! (`colors_utils.f90`, `colors_history.f90`, `synthetic.f90`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::photometry::{
    compute_ab_zero_point, compute_st_zero_point, compute_vega_zero_point,
};
use crate::types::ColorsError;
use crate::utils::{basename, remove_dat};

use super::atmosphere::VegaSpectrum;
use super::list_read::{read_pairs, truncate_chars};
use super::source::ColorsFs;
use super::LoadedFilter;

/// `load_filter` (`colors/private/colors_utils.f90:165-217`): the filter
/// transmission curve `(wavelength, transmission)` at `path`.
///
/// Every record after record 1 is counted as a data row (`:181-192`). The
/// file is then rewound and records are skipped up to and including the
/// first whose first character is not `#`, the column header (`:194-204`),
/// and the pairs are read list-directed from there (`read_pairs`).
///
/// # Errors
/// [`ColorsError::IoError`] if the file cannot be read (`mesa_error`,
/// `:174-178`); [`ColorsError::InvalidData`] if it is empty or holds only `#`
/// records (`mesa_error`, `:180-184, 198-201`), if the pairs read are not
/// the counted rows (upstream leaves array entries unset, #1288), or if
/// fewer than 2 pairs are read.
pub fn load_filter_file(
    path: &Path,
) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
    let text = fs::read_to_string(path).map_err(|e| ColorsError::IoError {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    parse_filter_text(&text, &path.display().to_string())
}

pub(crate) fn parse_filter_text(
    text: &str,
    label: &str,
) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
    let records: Vec<&str> = text.lines().collect();
    if records.is_empty() {
        return Err(ColorsError::InvalidData {
            context: "load_filter_file",
            detail: format!(
                "could not read filter '{label}' \
                 (colors/private/colors_utils.f90:180-184)"
            ),
        });
    }
    let n_rows = records.len() - 1;
    let Some(header) = records
        .iter()
        .position(|r| r.as_bytes().first() != Some(&b'#'))
    else {
        return Err(ColorsError::InvalidData {
            context: "load_filter_file",
            detail: format!(
                "could not rewind filter '{label}': no record without a \
                 leading '#' (colors/private/colors_utils.f90:196-204)"
            ),
        });
    };
    let (wavelengths, transmission) =
        read_pairs(records, header + 1, n_rows, "load_filter_file", label)?;
    if wavelengths.len() < 2 {
        return Err(ColorsError::InvalidData {
            context: "load_filter_file",
            detail: format!("filter '{label}' contains fewer than 2 rows"),
        });
    }
    Ok((wavelengths, transmission))
}

/// The filter names that `read_strings_from_file` reads for `instrument`
/// (`colors/private/colors_utils.f90:527-562`), each trimmed of `.dat`
/// (`remove_dat`, the history column name, `colors_history.f90:111`).
pub(super) fn read_instrument_filter_names(
    instrument: &str,
    fs_ctx: ColorsFs<'_>,
) -> Result<Vec<String>, ColorsError> {
    Ok(read_instrument_index_lines(instrument, fs_ctx)?
        .into_iter()
        .map(|raw| remove_dat(&raw).to_string())
        .collect())
}

/// `read_strings_from_file` (`colors/private/colors_utils.f90:527-562`):
/// the index at `trim(resolve_path(instrument))//"/"//
/// trim(basename(instrument))` (`character(len=512)`, `:537-538`). Every
/// record is a filter name, read into `character(len=100)` and used trimmed
/// of trailing blanks (`colors_lib.f90:174`).
fn read_instrument_index_lines(
    instrument: &str,
    fs_ctx: ColorsFs<'_>,
) -> Result<Vec<String>, ColorsError> {
    let index_path = truncate_chars(
        &format!(
            "{}/{}",
            fs_ctx.resolve(instrument),
            basename(instrument).trim_end_matches(' ')
        ),
        512,
    )
    .trim_end_matches(' ')
    .to_string();
    let index_text = fs_ctx.read_text(&index_path)?;
    let mut fnames = Vec::new();
    for (k, rec) in index_text.lines().enumerate() {
        let name = truncate_chars(rec, 100).trim_end().to_string();
        if name.is_empty() {
            // `filter_dir//'/'//''` names the directory itself, which
            // `load_filter` cannot open (`mesa_error`, `:174-178`).
            return Err(ColorsError::InvalidData {
                context: "read_strings_from_file",
                detail: format!(
                    "blank record {} in filter index '{index_path}' names \
                     the instrument directory, which load_filter cannot \
                     open (colors/private/colors_utils.f90:174-178)",
                    k + 1,
                ),
            });
        }
        fnames.push(name);
    }
    Ok(fnames)
}

/// The filters of `instrument` and their zero points, as
/// `colors_setup_tables` loads them (`colors/public/colors_lib.f90:167-190`):
/// each curve from `trim(filter_dir)//'/'//trim(name)` with `filter_dir =
/// trim(resolve_path(instrument))` (both `character(len=256)`), and its Vega,
/// AB and ST zero points computed against the loaded Vega SED.
pub(super) fn load_instrument_filters(
    instrument: &str,
    vega: &VegaSpectrum,
    fs_ctx: ColorsFs<'_>,
) -> Result<Vec<LoadedFilter>, ColorsError> {
    let fnames = read_instrument_index_lines(instrument, fs_ctx)?;
    let filter_dir = truncate_chars(&fs_ctx.resolve(instrument), 256)
        .trim_end_matches(' ')
        .to_string();
    let mut out = Vec::with_capacity(fnames.len());
    for fname in &fnames {
        let fpath = truncate_chars(&format!("{filter_dir}/{fname}"), 256)
            .trim_end_matches(' ')
            .to_string();
        let (fw, ft) = parse_filter_text(&fs_ctx.read_text(&fpath)?, &fpath)?;
        let vega_zp =
            compute_vega_zero_point(&vega.wavelengths, &vega.fluxes, &fw, &ft)?;
        let ab_zp = compute_ab_zero_point(&fw, &ft)?;
        let st_zp = compute_st_zero_point(&fw, &ft)?;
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
    // Match MESA gfortran `-fno-sign-zero` + `ES14.6` (`synthetic.f90:101`).
    if val.is_nan() {
        out.push_str("           NaN");
        return;
    }
    if val.is_infinite() {
        if val.is_sign_negative() {
            out.push_str("     -Infinity");
        } else {
            out.push_str("      Infinity");
        }
        return;
    }
    let clean = if val == 0.0 { 0.0 } else { val };
    let raw = format!("{clean:.6E}");
    if let Some((mant, exp_str)) = raw.split_once('E') {
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        let abs_exp = exp.unsigned_abs();
        let formatted = if abs_exp < 100 {
            format!("{mant}E{sign}{abs_exp:02}")
        } else {
            // Fixed `ES14.6` 2-digit exponent width omits 'E' for |exp| >= 100.
            format!("{mant}{sign}{abs_exp}")
        };
        let _ = write!(out, "{formatted:>14}");
    } else {
        let _ = write!(out, "{raw:>14}");
    }
}
