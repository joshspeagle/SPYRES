// SPDX-License-Identifier: GPL-3.0-or-later
//! The rate-table cache files of `rates/private/rates_support.f90:318-514`:
//! `reaction_filename`, `read_reaction_from_cache` and
//! `write_reaction_to_cache`.
//!
//! One file holds the raw rate of one reaction on the `nrattab`-point
//! temperature grid: a header record `name, which, cache_version, nrattab,
//! rattab_thi, rattab_tlo, rattab_tstp`, then one record per temperature.
//! Whether a run reads a table from here or creates it decides whether the
//! creation path fills the lazily set global caches of `raw_rates.f90`, and
//! through them the reaction order of nets defined later (#1656).

use std::path::{Path, PathBuf};

use crate::fortran_unformatted::{SeqUnformattedReader, SeqUnformattedWriter};

/// `cache_version` (`rates/private/rates_support.f90:28`).
pub const CACHE_VERSION: i32 = 4;

/// `maxlen_reaction_Name` (`rates/public/rates_def.f90:121`).
pub const MAXLEN_REACTION_NAME: usize = 32;

/// Tolerance on the grid bounds in the header (`rates_support.f90:361`).
const TINY: f64 = 1e-6;

/// The temperature grid a table is stored on (`rattab_thi`, `rattab_tlo`,
/// `rattab_tstp`, `nrattab` of `rates/public/rates_def.f90:295-304`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RattabGrid {
    /// `rattab_thi`, log10 of the highest temperature.
    pub thi: f64,
    /// `rattab_tlo`, log10 of the lowest temperature.
    pub tlo: f64,
    /// `rattab_tstp`, the log10 step.
    pub tstp: f64,
    /// `nrattab`, the number of temperatures.
    pub nrattab: usize,
}

/// `reaction_filename` (`rates_support.f90:318-346`): the cache file of
/// `name` for table kind `which` (`1` for a computed rate, `0` for a rate
/// that is or reverses a user rate table).
///
/// # Errors
/// `which < 0`, where upstream sets `ierr = -1`.
pub fn reaction_filename(
    cache_dir: &Path,
    name: &str,
    cache_suffix: &str,
    which: i32,
) -> Result<PathBuf, String> {
    let suffix = if which == 0 && !cache_suffix.trim().is_empty() {
        cache_suffix.trim().to_string()
    } else if which < 0 {
        return Err(format!("reaction_filename: which = {which} for {name}"));
    } else {
        which.to_string()
    };
    Ok(cache_dir.join(format!("{}_{suffix}.bin", name.trim())))
}

/// The bytes `write_reaction_to_cache` writes (`rates_support.f90:500-507`).
///
/// # Errors
/// A record too long for one gfortran subrecord (not reachable for a table).
pub fn encode_reaction_cache(
    name: &str,
    which: i32,
    grid: &RattabGrid,
    rattab: &[f64],
) -> Result<Vec<u8>, String> {
    let nrattab = i32::try_from(grid.nrattab).map_err(|e| e.to_string())?;
    let mut w = SeqUnformattedWriter::new();
    w.chars(name.as_bytes(), MAXLEN_REACTION_NAME);
    w.i32(which);
    w.i32(CACHE_VERSION);
    w.i32(nrattab);
    w.f64(grid.thi);
    w.f64(grid.tlo);
    w.f64(grid.tstp);
    w.end_record().map_err(|e| e.to_string())?;
    for &v in &rattab[..grid.nrattab] {
        w.f64(v);
        w.end_record().map_err(|e| e.to_string())?;
    }
    Ok(w.into_bytes())
}

/// `read_reaction_from_cache` (`rates_support.f90:350-458`) given the file
/// bytes: the table when the header matches `name`, `which`, the cache
/// version and the grid, else `None` (upstream returns `.false.` and the
/// table is created).
#[must_use]
pub fn decode_reaction_cache(
    bytes: Vec<u8>,
    name: &str,
    which: i32,
    grid: &RattabGrid,
) -> Option<Vec<f64>> {
    let mut r = SeqUnformattedReader::new(bytes);
    let (file_name, file_which, file_version, thi, tlo, tstp) = {
        let mut rec = r.next_record().ok()?;
        let file_name = rec.chars(MAXLEN_REACTION_NAME).ok()?;
        let file_which = rec.i32().ok()?;
        let file_version = rec.i32().ok()?;
        let _file_nrattab = rec.i32().ok()?;
        let thi = rec.f64().ok()?;
        let tlo = rec.f64().ok()?;
        let tstp = rec.f64().ok()?;
        (file_name, file_which, file_version, thi, tlo, tstp)
    };
    // `name /= reaction_Name(ir)`: Fortran compares blank-padded strings.
    let mut want = name.as_bytes().to_vec();
    want.resize(MAXLEN_REACTION_NAME, b' ');
    if file_name != want
        || file_which != which
        || file_version != CACHE_VERSION
        || (grid.thi - thi).abs() > TINY
        || (grid.tlo - tlo).abs() > TINY
        || (grid.tstp - tstp).abs() > TINY
    {
        return None;
    }
    let mut out = Vec::with_capacity(grid.nrattab);
    for _ in 0..grid.nrattab {
        let mut rec = r.next_record().ok()?;
        out.push(rec.f64().ok()?);
    }
    Some(out)
}

/// Reads the cache file of `name`, `None` when it is missing or does not
/// match (`read_reaction_from_cache`, `rates_support.f90:384-389` returns
/// `.false.` when the open fails).
#[must_use]
pub fn read_reaction_from_cache(
    cache_dir: &Path,
    name: &str,
    cache_suffix: &str,
    which: i32,
    grid: &RattabGrid,
) -> Option<Vec<f64>> {
    let path = reaction_filename(cache_dir, name, cache_suffix, which).ok()?;
    let bytes = std::fs::read(path).ok()?;
    decode_reaction_cache(bytes, name, which, grid)
}

/// Writes the cache file of `name` (`write_reaction_to_cache`,
/// `rates_support.f90:462-514`): to a file local to the writer, then moved
/// into place, as upstream does with `use_mesa_temp_cache`. A failure to
/// write is not an error upstream (`rates_support.f90:493-496`); it is
/// returned here so the caller can report it the same way.
///
/// # Errors
/// The file cannot be written or moved.
pub fn write_reaction_to_cache(
    cache_dir: &Path,
    name: &str,
    cache_suffix: &str,
    which: i32,
    grid: &RattabGrid,
    rattab: &[f64],
) -> Result<PathBuf, String> {
    let path = reaction_filename(cache_dir, name, cache_suffix, which)?;
    let bytes = encode_reaction_cache(name, which, grid, rattab)?;
    let tmp = path.with_extension(format!("bin.tmp{}", std::process::id()));
    std::fs::write(&tmp, &bytes).map_err(|e| {
        format!("write_cache failed to open {}: {e}", tmp.display())
    })?;
    std::fs::rename(&tmp, &path).map_err(|e| {
        format!("write_cache failed to move {}: {e}", path.display())
    })?;
    Ok(path)
}
