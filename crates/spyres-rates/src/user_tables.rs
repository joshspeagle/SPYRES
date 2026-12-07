// SPDX-License-Identifier: GPL-3.0-or-later
//! User rate tables named by the `rate_tables_dir` lists: `rate_list.txt`
//! (`init_raw_rates_records`, `rates/private/rates_initialize.f90:519-630`)
//! and `weak_rate_list.txt` (`load_user_weak_tables`,
//! `rates/private/load_weak.f90:467-707`).
//!
//! Upstream looks for each list in `rates_table_dir` (the `&star_job` control
//! `rate_tables_dir`, a path relative to the run directory) and falls back to
//! `<rates_dir>/rate_tables` when the local list cannot be opened
//! (`rates_initialize.f90:536-549`, `load_weak.f90:491-503`). The functions
//! here read a local list; the fallback default lists are not read here.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_utils::{Token, Tokenizer};

use crate::hdf5_min::H5File;
use crate::loader::{RatesCatalog, WeakTable};
use crate::types::RatesError;

/// Built-in weak tables from `weakreactions.tables` (`462` entries); entry
/// `463` (`be7 -> li7`) in [`RatesCatalog`] comes only from the default
/// `weak_rate_list.txt` (`load_weak.f90:491-503`, `#897`).
const DEFAULT_WEAKLIB_BASE_COUNT: usize = 462;

#[derive(Clone)]
struct WeakTableMeta {
    id: usize,
    lhs_id: u16,
    rhs_id: u16,
    lhs_name: String,
    rhs_name: String,
    q_tot: f64,
}

fn list_err(path: &Path, what: &str) -> RatesError {
    RatesError::InvalidTableData(format!(
        "rate list file '{}': {what}",
        path.display()
    ))
}

/// Reads `(rate name, file name)` pairs from a rate list file, tokenized as
/// upstream's `rate_loop` (`rates_initialize.f90:557-575`): a name token
/// followed by a quoted string token, repeated to end of file; any other
/// token sequence is an error.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the file cannot be read or a
/// pair is malformed.
pub fn read_rate_list(
    path: &Path,
) -> Result<Vec<(String, String)>, RatesError> {
    read_list_pairs(path, false)
}

/// Reads a rate list as [`read_rate_list`] does; with
/// `skip_rest_after_pair`, the rest of the record holding each file name is
/// discarded. In `rates/private/load_weak.f90:555,568-572` (#1344, #169),
/// `load_user_weak_tables` rebuilds its dictionary with
/// `do i = 1, num_weak_reactions` after each pair, reusing `token`'s
/// position argument `i` and exiting at `num_weak_reactions + 1` past any
/// 256-character record, skipping extra pairs on the same line so the next
/// `token` call reads a new record (`utils/public/utils_lib.f90:581-590`).
fn read_list_pairs(
    path: &Path,
    skip_rest_after_pair: bool,
) -> Result<Vec<(String, String)>, RatesError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| list_err(path, &format!("cannot open: {e}")))?;
    let mut tok = Tokenizer::new(&text);
    let mut out = Vec::new();
    loop {
        let name = match tok.next_token() {
            Token::Eof => break,
            Token::Name(n) => n,
            other => {
                return Err(list_err(
                    path,
                    &format!("expected a rate name, found {other:?}"),
                ))
            }
        };
        let Token::String(fname) = tok.next_token() else {
            return Err(list_err(
                path,
                &format!("expected a quoted file name after '{name}'"),
            ));
        };
        out.push((name, fname));
        if skip_rest_after_pair {
            tok.skip_rest_of_record();
        }
    }
    Ok(out)
}

/// Resolves a raw rate table file as `get_interp_table` does
/// (`rates/private/raw_rates.f90:944-958`): `f_name` relative to the run
/// directory `run_dir` first, then `<rates_table_dir>/<f_name>`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if neither file exists (upstream
/// stops with `cannot open rate info file`).
pub fn resolve_rate_table_file(
    f_name: &str,
    run_dir: &Path,
    rates_table_dir: &Path,
) -> Result<PathBuf, RatesError> {
    let direct = run_dir.join(f_name);
    if direct.is_file() {
        return Ok(direct);
    }
    let in_dir = rates_table_dir.join(f_name);
    if in_dir.is_file() {
        return Ok(in_dir);
    }
    Err(RatesError::InvalidTableData(format!(
        "cannot open rate info file '{}'",
        in_dir.display()
    )))
}

/// Parses a weak rate name `r_<lhs>_wk_<rhs>` or `r_<lhs>_wk-minus_<rhs>`
/// (`parse_weak_rate_name`, `rates/private/weak_support.f90:26-82`).
fn parse_weak_rate_name(name: &str) -> Option<(String, String)> {
    let trimmed = name.trim_end_matches(' ');
    let rest = trimmed.strip_prefix("r_")?;
    let mut parts = rest.split('_');
    let lhs = parts.next()?;
    let mid = parts.next()?;
    let rhs = parts.next()?;
    if parts.next().is_some() || !(mid == "wk" || mid == "wk-minus") {
        return None;
    }
    let nuclides = NuclideCatalog::builtin_ref();
    nuclides.get_by_name(lhs)?;
    nuclides.get_by_name(rhs)?;
    Some((lhs.to_string(), rhs.to_string()))
}

/// Reads one user weak table as `read_hd5_file` does
/// (`rates/private/load_weak.f90:585-622`).
///
/// Upstream reads each `(N, M)` dataset into the Fortran array
/// `data(1, 1:num_T9, 1:num_lYeRho, :)`. The HDF5 Fortran interface reverses
/// the dimension order, so the file stores these datasets with C-order shape
/// `(num_lYeRho, num_T9)` (`lYeRho` slowest). The returned [`WeakTable`]
/// holds them as SPYRES's row-major `(nt9, nlye)` layout.
fn read_user_weak_table(
    path: &Path,
    meta: WeakTableMeta,
) -> Result<WeakTable, RatesError> {
    let h5 = H5File::open(path)?;
    let axis = |name: &str| -> Result<Vec<f64>, RatesError> {
        let (dims, v) = h5.read_f64_dataset(name)?;
        if dims.len() != 1 {
            return Err(RatesError::InvalidTableData(format!(
                "'{}': dataset '{name}' must be one-dimensional, has shape {dims:?}",
                path.display()
            )));
        }
        Ok(v)
    };
    let t9s = axis("T9s")?;
    let lyerhos = axis("lYeRhos")?;
    let (nt, nr) = (t9s.len(), lyerhos.len());
    if nt < 2 || nr < 2 || t9s.windows(2).any(|w| w[1] <= w[0]) {
        // `t% setup` builds `interp_pm` splines in T9 (`weaklib_tables.f90:72-110`).
        return Err(RatesError::InvalidTableData(format!(
            "'{}': T9s must hold at least two strictly increasing values and lYeRhos at least two",
            path.display()
        )));
    }
    let grid = |name: &str| -> Result<Vec<f64>, RatesError> {
        let (dims, v) = h5.read_f64_dataset(name)?;
        if dims != [nr, nt] {
            return Err(RatesError::InvalidTableData(format!(
                "'{}': dataset '{name}' has stored shape {dims:?}, expected [{nr}, {nt}] (lYeRhos, T9s)",
                path.display()
            )));
        }
        let mut out = vec![0.0_f64; nt * nr];
        for ir in 0..nr {
            for it in 0..nt {
                out[it * nr + ir] = v[ir * nt + it];
            }
        }
        Ok(out)
    };
    // Read order of `load_weak.f90:612-614`.
    let ldecay = grid("ldecay")?;
    let lcapture = grid("lcapture")?;
    let lneutrino = grid("lneutrino")?;
    Ok(WeakTable {
        id: meta.id,
        lhs_id: meta.lhs_id,
        rhs_id: meta.rhs_id,
        lhs_name: meta.lhs_name,
        rhs_name: meta.rhs_name,
        q_tot: meta.q_tot,
        t9s,
        lyerhos,
        ldecay,
        lcapture,
        lneutrino,
    })
}

/// Active weak reaction table catalog (`weak_reactions_tables`) after
/// resolving `weak_rate_list.txt` (`load_user_weak_tables`,
/// `rates/private/load_weak.f90:491-575`).
///
/// [`ActiveWeakTables::default_builtin`] mirrors upstream when no local
/// `weak_rate_list.txt` is present in `rate_tables_dir` (463 tables,
/// including `be7 -> li7`). [`ActiveWeakTables::from_local_list`] starts from
/// the 462 `weakreactions.tables` entries and applies only the local
/// `weak_rate_list.txt`, omitting `be7 -> li7` unless locally listed (`#897`)
/// and appending new `(lhs, rhs)` pairs (`#895`).
#[derive(Debug, Clone)]
pub struct ActiveWeakTables {
    tables: Vec<WeakTable>,
    pair_map: HashMap<(String, String), usize>,
}

impl ActiveWeakTables {
    /// Returns the default built-in 463-table weak reaction catalog.
    #[must_use]
    pub fn default_builtin() -> Self {
        let tables = RatesCatalog::builtin().weak_tables.clone();
        let pair_map = Self::build_pair_map(&tables);
        Self { tables, pair_map }
    }

    /// Loads a local `weak_rate_list.txt` over the 462 `weakreactions.tables`
    /// base tables (`load_weak.f90:491-575`, `#895`, `#897`).
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if the list or any HDF5 file
    /// cannot be parsed or names an unknown nuclide (`#895`).
    pub fn from_local_list(
        list_path: &Path,
        dir: &Path,
    ) -> Result<Self, RatesError> {
        let (active, _) = load_weak_tables_with_base(list_path, dir)?;
        Ok(active)
    }

    /// Returns all active [`WeakTable`] entries in 1-based `id` order.
    #[must_use]
    pub fn tables(&self) -> &[WeakTable] {
        &self.tables
    }

    /// Returns the number of active weak tables (`num_weak_reactions`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.tables.len()
    }

    /// Returns `true` if no weak tables are active.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    /// Returns the 1-based active `weak_rate_id` (`get_weak_rate_id`,
    /// `rates_lib.f90`) for `(lhs, rhs)`, or `None` (`0` in MESA) if absent.
    #[must_use]
    pub fn weak_id_by_pair(&self, lhs: &str, rhs: &str) -> Option<usize> {
        self.try_weak_by_pair(lhs, rhs).map(|t| t.id)
    }

    /// Looks up an active [`WeakTable`] by `(lhs, rhs)` without raising.
    #[must_use]
    pub fn try_weak_by_pair(&self, lhs: &str, rhs: &str) -> Option<&WeakTable> {
        let key = (lhs.trim().to_string(), rhs.trim().to_string());
        self.pair_map.get(&key).map(|&idx| &self.tables[idx])
    }

    /// Looks up an active [`WeakTable`] by `(lhs, rhs)`.
    ///
    /// # Errors
    /// Returns [`RatesError::UnknownWeakPair`] if absent from the active list.
    pub fn weak_by_pair(
        &self,
        lhs: &str,
        rhs: &str,
    ) -> Result<&WeakTable, RatesError> {
        let key = (lhs.trim().to_string(), rhs.trim().to_string());
        let &idx = self
            .pair_map
            .get(&key)
            .ok_or(RatesError::UnknownWeakPair(key.0, key.1))?;
        Ok(&self.tables[idx])
    }

    fn build_pair_map(
        tables: &[WeakTable],
    ) -> HashMap<(String, String), usize> {
        tables
            .iter()
            .enumerate()
            .map(|(idx, t)| ((t.lhs_name.clone(), t.rhs_name.clone()), idx))
            .collect()
    }
}

fn load_weak_tables_with_base(
    list_path: &Path,
    dir: &Path,
) -> Result<(ActiveWeakTables, Vec<WeakTable>), RatesError> {
    let cat = RatesCatalog::builtin();
    let nuclides = NuclideCatalog::builtin_ref();
    let mut tables: Vec<WeakTable> = cat
        .weak_tables
        .iter()
        .take(DEFAULT_WEAKLIB_BASE_COUNT)
        .cloned()
        .collect();
    let mut pair_map = ActiveWeakTables::build_pair_map(&tables);
    let mut loaded_slots: Vec<usize> = Vec::new();

    for (rate_name, fname) in read_list_pairs(list_path, true)? {
        // `rates/private/load_weak.f90:520-524` (#1343, #169) ignores `ierr`
        // from `parse_weak_rate_name`, leaving `lhs`/`rhs` unset.
        let (lhs, rhs) = parse_weak_rate_name(&rate_name).ok_or_else(|| {
            list_err(
                list_path,
                &format!(
                    "cannot parse weak rate name '{rate_name}' (#1343, #169)"
                ),
            )
        })?;
        let key = (lhs.clone(), rhs.clone());
        let (slot_idx, meta) = if let Some(&idx) = pair_map.get(&key) {
            let base = &tables[idx];
            (
                idx,
                WeakTableMeta {
                    id: base.id,
                    lhs_id: base.lhs_id,
                    rhs_id: base.rhs_id,
                    lhs_name: base.lhs_name.clone(),
                    rhs_name: base.rhs_name.clone(),
                    q_tot: base.q_tot,
                },
            )
        } else {
            // Append new weak reaction (`load_weak.f90:531-553`, `#895`),
            // computing `Q = mass_excess(lhs) - mass_excess(rhs)` as in
            // `eval_weak.f90:243`.
            let lhs_iso = nuclides.get_by_name(&lhs).ok_or_else(|| {
                list_err(list_path, &format!("unknown nuclide '{lhs}'"))
            })?;
            let rhs_iso = nuclides.get_by_name(&rhs).ok_or_else(|| {
                list_err(list_path, &format!("unknown nuclide '{rhs}'"))
            })?;
            let lhs_id = u16::try_from(lhs_iso.chem_id).map_err(|_| {
                list_err(list_path, &format!("nuclide id overflow for '{lhs}'"))
            })?;
            let rhs_id = u16::try_from(rhs_iso.chem_id).map_err(|_| {
                list_err(list_path, &format!("nuclide id overflow for '{rhs}'"))
            })?;
            let next_idx = tables.len();
            let meta = WeakTableMeta {
                id: next_idx + 1,
                lhs_id,
                rhs_id,
                lhs_name: lhs,
                rhs_name: rhs,
                q_tot: lhs_iso.mass_excess - rhs_iso.mass_excess,
            };
            (next_idx, meta)
        };
        let table = read_user_weak_table(&dir.join(&fname), meta)?;
        if slot_idx < tables.len() {
            tables[slot_idx] = table;
        } else {
            pair_map.insert(key, slot_idx);
            tables.push(table);
        }
        if !loaded_slots.contains(&slot_idx) {
            loaded_slots.push(slot_idx);
        }
    }

    let loaded = loaded_slots
        .into_iter()
        .map(|i| tables[i].clone())
        .collect();
    Ok((ActiveWeakTables { tables, pair_map }, loaded))
}

/// Loads the user weak tables named in the list file `list_path`, whose
/// table files live in `dir` (`load_user_weak_tables`,
/// `rates/private/load_weak.f90:505-575`).
///
/// Starting from the 462 `weakreactions.tables` entries, pairs already present
/// replace that table in place keeping its index (`load_weak.f90:526-529`),
/// while new `(lhs, rhs)` pairs (`#895`, including `be7 -> li7` when present)
/// are assigned sequential 1-based IDs with `q_tot` derived from nuclear mass
/// excesses (`eval_weak.f90:243`). Returns one table per unique `(lhs, rhs)`
/// entry loaded from `list_path`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the list or a table cannot be
/// read, a rate name cannot be parsed, or a rate names an unknown nuclide.
pub fn load_user_weak_tables(
    list_path: &Path,
    dir: &Path,
) -> Result<Vec<WeakTable>, RatesError> {
    let (_, loaded) = load_weak_tables_with_base(list_path, dir)?;
    Ok(loaded)
}

#[cfg(test)]
#[path = "unit_tests/inline/user_tables.rs"]
mod tests;
