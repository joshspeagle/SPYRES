// SPDX-License-Identifier: GPL-3.0-or-later
//! Stellar atmosphere SED cube and Vega reference spectrum loaders
//! (`colors_utils.f90`, `synthetic.f90`).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::mesa_data::KURUCZ_FLUX_CUBE;
use crate::sed_cube::{builtin_sed_cube_arc, SedCube};
use crate::types::ColorsError;
use crate::utils::interp_linear_internal;

use super::list_read::{read_one_real, read_pairs, truncate_chars};
use super::source::{ColorsFs, Located};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CubeCacheKey {
    path: PathBuf,
    byte_len: u64,
}

static FLUX_CUBE_CACHE: OnceLock<Mutex<HashMap<CubeCacheKey, Arc<SedCube>>>> =
    OnceLock::new();

pub(super) struct LoadedAtmosphere {
    pub(super) cube: Arc<SedCube>,
    pub(super) lu_teff: Vec<f64>,
    pub(super) lu_logg: Vec<f64>,
    pub(super) lu_meta: Vec<f64>,
    pub(super) lu_meta_min: f64,
    pub(super) lu_meta_max: f64,
}

/// The atmosphere grid named by `stellar_atm`, as `colors_setup_tables`
/// loads it (`colors/public/colors_lib.f90:145-158, 192-196`): the lookup
/// table at `trim(resolve_path(stellar_atm))//'/lookup_table.csv'`
/// (`character(len=256)`) and the binary cube at
/// `trim(resolve_path(stellar_atm))//'/flux_cube.bin'`
/// (`character(len=512)`, `colors_utils.f90:580`), or the grid's SED files
/// when the cube is not usable.
pub(super) fn load_stellar_atmosphere(
    stellar_atm: &str,
    fs_ctx: ColorsFs<'_>,
) -> Result<LoadedAtmosphere, ColorsError> {
    let dir = fs_ctx.resolve(stellar_atm);
    let lookup_file = truncate_chars(&format!("{dir}/lookup_table.csv"), 256)
        .trim_end_matches(' ')
        .to_string();
    let lookup_text = fs_ctx.read_text(&lookup_file)?;
    let entries = parse_lookup_table_text(&lookup_text, &lookup_file)?;
    let lu_teff: Vec<f64> = entries.iter().map(|r| r.teff).collect();
    let lu_logg: Vec<f64> = entries.iter().map(|r| r.logg).collect();
    let lu_meta: Vec<f64> = entries.iter().map(|r| r.meta).collect();
    let (lu_meta_min, lu_meta_max) = iter_min_max(lu_meta.iter().copied());
    let bin_filename = truncate_chars(&format!("{dir}/flux_cube.bin"), 512)
        .trim_end_matches(' ')
        .to_string();
    let cube = match fs_ctx.locate(&bin_filename) {
        Located::Disk(path) if flux_cube_usable(&path) => {
            load_or_cached_flux_cube(&path)?
        }
        // The packaged copy of MESA's cube, parsed once and shared.
        Located::Embedded(file) if file.rel_path == KURUCZ_FLUX_CUBE => {
            builtin_sed_cube_arc()
        }
        _ => Arc::new(load_atmosphere_from_sed_files(&dir, &entries, fs_ctx)?),
    };
    Ok(LoadedAtmosphere {
        cube,
        lu_teff,
        lu_logg,
        lu_meta,
        lu_meta_min,
        lu_meta_max,
    })
}

/// Whether `load_flux_cube` (`colors/private/colors_utils.f90:568-681`)
/// keeps the binary cube: the file opens, its four `int32` dimensions are
/// read and positive, and its size is the header plus the four grids and
/// the flux payload in `float64` (`:582-618`). Otherwise upstream sets
/// `cube_loaded = .false.` and the SEDs are read file by file. An
/// allocation failure, upstream's other fallback (`:622-631`), has no
/// counterpart here.
fn flux_cube_usable(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut header = [0u8; 16];
    if std::io::Read::read_exact(&mut f, &mut header).is_err() {
        return false;
    }
    let dims: Vec<i128> = header
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i128::from(i32::from_le_bytes(c)))
        .collect();
    if dims.iter().any(|&d| d <= 0) {
        return false;
    }
    let Ok(meta) = f.metadata() else {
        // `inquire` failed: upstream skips the size check (`:604`).
        return true;
    };
    let cells = dims[0] * dims[1] * dims[2] * dims[3];
    let expected = 16 + 8 * (dims[0] + dims[1] + dims[2] + dims[3] + cells);
    i128::from(meta.len()) == expected
}

fn load_or_cached_flux_cube(path: &Path) -> Result<Arc<SedCube>, ColorsError> {
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let byte_len = fs::metadata(&canon)
        .map_err(|e| ColorsError::IoError {
            path: canon.display().to_string(),
            detail: e.to_string(),
        })?
        .len();
    let cache_key = CubeCacheKey {
        path: canon.clone(),
        byte_len,
    };
    let cache = FLUX_CUBE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(existing) = guard.get(&cache_key) {
            return Ok(Arc::clone(existing));
        }
    }
    let loaded = Arc::new(SedCube::from_mesa_flux_cube(&canon)?);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(cache_key, Arc::clone(&loaded));
    }
    Ok(loaded)
}

/// One row of an atmosphere grid's `lookup_table.csv` (`load_lookup_table`
/// outputs `out_file_names`, `out_teff`, `out_logg`, `out_meta`).
#[derive(Debug, Clone)]
pub struct LookupRow {
    /// SED file name, the row's first token trimmed of trailing blanks.
    pub file_name: String,
    /// Effective temperature (K).
    pub teff: f64,
    /// $\log_{10} g$ (cgs).
    pub logg: f64,
    /// Metallicity.
    pub meta: f64,
}

/// `load_lookup_table` (`colors/private/colors_utils.f90:220-401`): the
/// atmosphere grid's `lookup_table.csv`, one row per data record.
///
/// Records are read into `character(len=512)` and split at commas into
/// `character(len=100)` tokens (`split_line`, `:357-378`). Record 1 holds the
/// column names, matched exactly after trimming blanks (`get_column_index`,
/// `:339-355`) against upstream's name variants in order (`:251-273`). Every
/// later record is a row (`:275-281`): its first token is the SED file name
/// (`:295`), and each found column is read list-directed, with a blank or
/// `""` token or a failed read giving `-999` for `logg` and `0` for `meta` and
/// `teff`, the values also used when the column is absent (`:297-332`).
///
/// # Errors
/// [`ColorsError::IoError`] if the file cannot be read (`mesa_error`,
/// `:236-240`); [`ColorsError::InvalidData`] if it has no header record
/// (`mesa_error`, `:242-246`), if a row has fewer tokens than a found
/// column's index (an out-of-bounds read upstream), if a read leaves the
/// value unset (a null value or a slash; the array entry stays unset
/// upstream), both #1288, or if there are no rows.
pub fn load_lookup_table_entries(
    lookup_path: &Path,
) -> Result<Vec<LookupRow>, ColorsError> {
    let text =
        fs::read_to_string(lookup_path).map_err(|e| ColorsError::IoError {
            path: lookup_path.display().to_string(),
            detail: e.to_string(),
        })?;
    parse_lookup_table_text(&text, &lookup_path.display().to_string())
}

/// [`load_lookup_table_entries`] on the file's text; `label` names it in
/// errors.
fn parse_lookup_table_text(
    text: &str,
    label: &str,
) -> Result<Vec<LookupRow>, ColorsError> {
    let mut records = text.lines();
    let Some(header_rec) = records.next() else {
        return Err(ColorsError::InvalidData {
            context: "load_lookup_table_entries",
            detail: format!(
                "could not read the header line of '{label}' \
                 (colors/private/colors_utils.f90:242-246)"
            ),
        });
    };
    let headers = split_line(header_rec);
    let find_col = |names: &[&str]| -> Option<usize> {
        names
            .iter()
            .find_map(|name| headers.iter().position(|h| h.trim() == *name))
    };
    let logg_col = find_col(&["logg", "log_g", "log(g)", "log10g", "log10_g"]);
    let teff_col =
        find_col(&["teff", "t_eff", "t(eff)", "temperature", "temp"]);
    let meta_col = find_col(&[
        "meta",
        "feh",
        "fe_h",
        "[fe/h]",
        "mh",
        "[m/h]",
        "m_h",
        "z",
        "logz",
        "metallicity",
        "metals",
    ]);

    let mut rows = Vec::new();
    for (k, rec) in records.enumerate() {
        let columns = split_line(rec);
        let row = k + 1;
        let cell = |col: Option<usize>,
                    name: &str,
                    default: f64|
         -> Result<f64, ColorsError> {
            let Some(idx) = col else {
                return Ok(default);
            };
            let tok =
                columns.get(idx).ok_or_else(|| ColorsError::InvalidData {
                    context: "load_lookup_table_entries",
                    detail: format!(
                        "row {row} of '{label}' has {} columns but '{name}' is \
                     column {}: an out-of-bounds read upstream \
                     (colors/private/colors_utils.f90:297-332, #1288)",
                        columns.len(),
                        idx + 1
                    ),
                })?;
            let tok = tok.trim();
            if tok.is_empty() || tok == "\"\"" {
                return Ok(default);
            }
            match read_one_real(tok) {
                Ok(Some(v)) => Ok(v),
                Err(()) => Ok(default),
                Ok(None) => Err(ColorsError::InvalidData {
                    context: "load_lookup_table_entries",
                    detail: format!(
                        "'{name}' token '{tok}' on row {row} of '{label}' \
                         reads no value, so upstream leaves the entry unset \
                         (colors/private/colors_utils.f90:297-332, #1288)"
                    ),
                }),
            }
        };
        rows.push(LookupRow {
            file_name: columns[0].trim_end().to_string(),
            logg: cell(logg_col, "logg", -999.0)?,
            meta: cell(meta_col, "meta", 0.0)?,
            teff: cell(teff_col, "teff", 0.0)?,
        });
    }
    if rows.is_empty() {
        return Err(ColorsError::InvalidData {
            context: "load_lookup_table_entries",
            detail: format!("no rows in '{label}'"),
        });
    }
    Ok(rows)
}

/// `split_line` (`colors_utils.f90:357-378`) on a record read into
/// `character(len=512)`: the comma-separated tokens, each kept to its first
/// 100 characters as `character(len=100)` holds them. The last token runs
/// to the end of the 512-character buffer.
fn split_line(rec: &str) -> Vec<String> {
    let line = truncate_chars(rec, 512);
    line.split(',')
        .map(|t| truncate_chars(t, 100).to_string())
        .collect()
}

fn iter_min_max(vals: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for v in vals {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    (min_v, max_v)
}

pub(super) fn unique_sorted_axis(
    values: impl Iterator<Item = f64>,
) -> Vec<f64> {
    // Match `colors/private/colors_utils.f90:700-739` (`extract_unique_sorted`):
    // preserve first-seen representatives within `1e-10`, then insertion-sort
    // ascending.
    let mut out = Vec::<f64>::new();
    for v in values {
        if !out.iter().any(|&u| (v - u).abs() < 1.0e-10) {
            out.push(v);
        }
    }
    for i in 1..out.len() {
        let key = out[i];
        let mut j = i;
        while j > 0 && out[j - 1] > key {
            out[j] = out[j - 1];
            j -= 1;
        }
        out[j] = key;
    }
    out
}

/// `load_sed` (`colors/private/colors_utils.f90:406-458`): the stellar
/// atmosphere SED `(wavelength, flux)` at `path`.
///
/// The leading records whose first character is `#` are the header
/// (`:424-429`). Every record after them is counted as a data row, the first
/// non-header record included (`:431-437`), and the pairs are read
/// list-directed from the first non-header record (`read_pairs`). A file
/// of header records only counts one data row (`n_rows = 1`, `:432`).
///
/// # Errors
/// [`ColorsError::IoError`] if the file cannot be read (`mesa_error`,
/// `:417-421`); [`ColorsError::InvalidData`] if the pairs read are not the
/// counted rows (upstream leaves array entries unset, #1288) or fewer than 2
/// pairs are read.
pub fn load_sed_file(path: &Path) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
    let text = fs::read_to_string(path).map_err(|e| ColorsError::IoError {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    parse_sed_text(&text, &path.display().to_string())
}

fn parse_sed_text(
    text: &str,
    label: &str,
) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
    let records: Vec<&str> = text.lines().collect();
    let header_lines = records
        .iter()
        .take_while(|r| r.as_bytes().first() == Some(&b'#'))
        .count();
    let n_rows = (records.len() - header_lines).max(1);
    let (waves, fluxes) =
        read_pairs(records, header_lines, n_rows, "load_sed_file", label)?;
    if waves.len() < 2 {
        return Err(ColorsError::InvalidData {
            context: "load_sed_file",
            detail: format!("SED '{label}' has fewer than 2 data rows"),
        });
    }
    Ok((waves, fluxes))
}

fn load_atmosphere_from_sed_files(
    dir: &str,
    rows: &[LookupRow],
    fs_ctx: ColorsFs<'_>,
) -> Result<SedCube, ColorsError> {
    const MATCH_TOL: f64 = 1.0e-10;
    // `load_sed(directory, index, ...)` opens `trim(directory)//'/'//
    // trim(lu_file_names(index))` (`colors_utils.f90:406-416`).
    let load = |name: &str| -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
        let path = format!("{dir}/{}", name.trim_end_matches(' '));
        parse_sed_text(&fs_ctx.read_text(&path)?, &path)
    };
    let teff_grid = unique_sorted_axis(rows.iter().map(|r| r.teff));
    let logg_grid = unique_sorted_axis(rows.iter().map(|r| r.logg));
    let meta_grid = unique_sorted_axis(rows.iter().map(|r| r.meta));
    let (nt, ng, nm) = (teff_grid.len(), logg_grid.len(), meta_grid.len());

    // Build `(it, ig, im) -> lu_idx` via L1 nearest-row lookup so incomplete
    // atmosphere grids match `colors/private/colors_utils.f90:748-791`.
    let mut grid_to_lu = Vec::with_capacity(nt * ng * nm);
    for &tv in &teff_grid {
        for &gv in &logg_grid {
            for &mv in &meta_grid {
                let mut best_idx = 0usize;
                let mut best_dist = f64::MAX;
                for (idx, row) in rows.iter().enumerate() {
                    let dist = (row.teff - tv).abs()
                        + (row.logg - gv).abs()
                        + (row.meta - mv).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_idx = idx;
                    }
                    if best_dist < MATCH_TOL {
                        break;
                    }
                }
                grid_to_lu.push(best_idx);
            }
        }
    }

    // Load each referenced lookup row once, setting canonical wavelengths from
    // the first loaded SED (`colors/private/colors_utils.f90:999-1045`).
    let (first_wave, first_flux) = load(&rows[grid_to_lu[0]].file_name)?;
    let mut sed_table = Vec::new();
    let mut row_to_slot: Vec<Option<usize>> = vec![None; rows.len()];
    let mut slot_map = Vec::with_capacity(grid_to_lu.len());

    sed_table.extend_from_slice(&first_flux);
    row_to_slot[grid_to_lu[0]] = Some(0);
    let mut next_slot = 1usize;

    for &lu_idx in &grid_to_lu {
        let slot = if let Some(existing) = row_to_slot[lu_idx] {
            existing
        } else {
            let (w_row, f_row) = load(&rows[lu_idx].file_name)?;
            let resampled = if w_row == first_wave {
                f_row
            } else {
                interp_linear_internal(&first_wave, &w_row, &f_row)?
            };
            sed_table.extend_from_slice(&resampled);
            let assigned = next_slot;
            row_to_slot[lu_idx] = Some(assigned);
            next_slot += 1;
            assigned
        };
        slot_map.push(slot);
    }

    let lu_teff: Vec<f64> = rows.iter().map(|r| r.teff).collect();
    let lu_logg: Vec<f64> = rows.iter().map(|r| r.logg).collect();
    let lu_meta: Vec<f64> = rows.iter().map(|r| r.meta).collect();
    SedCube::from_indexed(
        teff_grid, logg_grid, meta_grid, first_wave, slot_map, sed_table,
    )?
    .with_lookup_table(lu_teff, lu_logg, lu_meta)
}

/// Reference Vega stellar spectrum $(\lambda, F_\lambda)$.
#[derive(Debug, Clone, PartialEq)]
pub struct VegaSpectrum {
    /// Wavelength grid in Angstroms ($\mathrm{\AA}$).
    pub wavelengths: Vec<f64>,
    /// Flux density $F_\lambda$ ($\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$).
    pub fluxes: Vec<f64>,
}

/// The Vega SED at `trim(resolve_path(vega_sed))` (`character(len=256)`,
/// `colors/public/colors_lib.f90:160-165`).
pub(super) fn load_vega(
    vega_sed: &str,
    fs_ctx: ColorsFs<'_>,
) -> Result<VegaSpectrum, ColorsError> {
    let path = truncate_chars(&fs_ctx.resolve(vega_sed), 256)
        .trim_end_matches(' ')
        .to_string();
    parse_vega_text(&fs_ctx.read_text(&path)?, &path)
}

/// `load_vega_sed` (`colors/private/colors_utils.f90:121-163`): the Vega
/// reference SED `(wavelength, flux)` at `path`.
///
/// Record 1 is a header and is always skipped (`:134-138, 148`). Every later
/// record is counted as a data row (`:140-145`) and the pairs are read
/// list-directed from record 2, extra columns ignored (`read_pairs`).
///
/// # Errors
/// [`ColorsError::IoError`] if the file cannot be read (`mesa_error`,
/// `:128-132`); [`ColorsError::InvalidData`] if it has no header record
/// (`mesa_error`, `:134-138`), if the pairs read are not the counted rows
/// (upstream leaves array entries unset, #1288), or if fewer than 2 pairs
/// are read.
pub fn load_vega_file(path: &Path) -> Result<VegaSpectrum, ColorsError> {
    let text = fs::read_to_string(path).map_err(|e| ColorsError::IoError {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    parse_vega_text(&text, &path.display().to_string())
}

/// [`load_vega_file`] on the file's text; `label` names it in errors.
pub(crate) fn parse_vega_text(
    text: &str,
    label: &str,
) -> Result<VegaSpectrum, ColorsError> {
    let records: Vec<&str> = text.lines().collect();
    if records.is_empty() {
        return Err(ColorsError::InvalidData {
            context: "load_vega_file",
            detail: format!(
                "could not read the header of Vega SED '{label}' \
                 (colors/private/colors_utils.f90:134-138)"
            ),
        });
    }
    let n_rows = records.len() - 1;
    let (wavelengths, fluxes) =
        read_pairs(records, 1, n_rows, "load_vega_file", label)?;
    if wavelengths.len() < 2 {
        return Err(ColorsError::InvalidData {
            context: "load_vega_file",
            detail: format!("Vega SED '{label}' contains fewer than 2 rows"),
        });
    }
    Ok(VegaSpectrum {
        wavelengths,
        fluxes,
    })
}
