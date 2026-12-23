// SPDX-License-Identifier: GPL-3.0-or-later
//! Disk resolution for ASCII 1D special nuclear reaction rate
//! tables (`rates/private/raw_rates.f90:948-960`).

use std::path::{Path, PathBuf};

use spyres_utils::resolve_spyres_data_dir;

pub(crate) fn parse_fortran_f64(tok: &str) -> Option<f64> {
    if let Ok(v) = tok.parse::<f64>() {
        return Some(v);
    }
    if tok.contains(['D', 'd']) {
        let normalized = tok.replace(['D', 'd'], "E");
        return normalized.parse::<f64>().ok();
    }
    None
}

pub(crate) fn resolve_special_rate_disk_path(
    trimmed: &str,
    search_dir: Option<&Path>,
) -> Option<PathBuf> {
    let direct = Path::new(trimmed);
    if direct.is_absolute() {
        return direct.is_file().then(|| direct.to_path_buf());
    }
    if let Some(dir) = search_dir {
        let local = dir.join(trimmed);
        if local.is_file() {
            return Some(local);
        }
    }
    if direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let data_cand = resolve_spyres_data_dir()
        .join("rates_data")
        .join("rate_tables")
        .join(trimmed);
    if data_cand.is_file() {
        return Some(data_cand);
    }
    None
}
