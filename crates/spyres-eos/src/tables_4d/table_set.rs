// SPDX-License-Identifier: GPL-3.0-or-later
//! Composition grid metadata (`DtXzInfo`) and lazy-loaded 4D table collection (`EosDtTableSet`).

use crate::eos_ctrls_io::EosControlsState;
use crate::eos_def_init::{EosDefState, FREEEOS_NUM_ZS};
use crate::helm::table_io::resolve_mesa_data_dir;
use crate::tables_4d::load_unwired::load_single_eosdt_do_read;
use crate::tables_4d::slice_cache::{
    load_or_build_dt_slice_with_cache_path_with_buf,
    reload_verified_dt_slice_streaming_with_buf,
};
use crate::tables_4d::spline::{EosDtTableKind, EosDtVertex, EosDtXzTable};
use crate::types::EosError;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Maximum number of 4D EOS `(kind, ix, iz)` slices (`OPAL/SCVH` and `FreeEOS`
/// combined) retained simultaneously in RAM.
///
/// Each full `(logQ, logT)` slice occupies `~78.75 MiB` (`80,631 KiB` RSS):
/// capping the unified Clock-LRU pool at `43` slices limits resident 4D table
/// memory to `~3.31 GiB` (`3.47 GB` in `10^6` KiB harness units), keeping pure-
/// Rust worker RSS at `~4.11-4.13 GB` with `> 1.35 GB` headroom under `5.5 GB`
/// while accommodating the active core/shell composition working set.
const MAX_CACHED_4D_TABLES: usize = 43;

/// Thread-local fast-path capacity (`16` weak handles covering stacked
/// `FreeEOS` and `OPAL/SCVH` `(2 Z x 4 X)` cubic stencils).
const TL_SLICE_CACHE_CAP: usize = 16;

static NEXT_SET_ID: AtomicU64 = AtomicU64::new(1);

type SliceKey = (EosDtTableKind, usize, usize);
type TlSliceKey = (u64, EosDtTableKind, usize, usize);

#[derive(Debug)]
struct CachedDtEntry {
    table: Arc<EosDtXzTable>,
    referenced: AtomicBool,
}

impl CachedDtEntry {
    fn new(table: Arc<EosDtXzTable>) -> Arc<Self> {
        Arc::new(Self {
            table,
            referenced: AtomicBool::new(true),
        })
    }
}

thread_local! {
    static TL_SLICE_CACHE: RefCell<VecDeque<(TlSliceKey, Weak<CachedDtEntry>)>> =
        RefCell::new(VecDeque::with_capacity(TL_SLICE_CACHE_CAP));
}

fn evict_clock_lru(
    queue: &mut VecDeque<(SliceKey, Arc<CachedDtEntry>)>,
    target_len: usize,
) -> Option<Vec<EosDtVertex>> {
    let mut reclaimed_dense: Option<Vec<EosDtVertex>> = None;
    while queue.len() > target_len {
        let Some((k, entry)) = queue.pop_back() else {
            break;
        };
        if entry.referenced.swap(false, Ordering::Relaxed) {
            queue.push_front((k, entry));
        } else if reclaimed_dense.is_none() {
            if let Some(tbl) = Arc::into_inner(entry)
                .and_then(|cached| Arc::into_inner(cached.table))
            {
                reclaimed_dense = tbl.dense;
            }
        }
    }
    reclaimed_dense
}

fn evict_cold_slice_before_load(
    slices: &Mutex<VecDeque<(SliceKey, Arc<CachedDtEntry>)>>,
    max_cached: usize,
) -> Option<Vec<EosDtVertex>> {
    let mut guard = slices
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= max_cached {
        evict_clock_lru(&mut guard, max_cached.saturating_sub(1))
    } else {
        None
    }
}

/// Composition $(X, Z)$ grid layout for a 4D tabulated EOS (`DT_xz_Info`).
#[derive(Debug, Clone)]
pub struct DtXzInfo {
    /// Metallicities $Z$ (`nZs`).
    pub zs: Vec<f64>,
    /// Hydrogen mass fractions $X$ available for each $Z$ index (`Xs_for_Z`).
    pub xs_for_z: Vec<Vec<f64>>,
}

impl DtXzInfo {
    /// Standard `OPAL/SCVH` composition grid (`nZs = 3`, `nXs = [6, 5, 5]`).
    #[must_use]
    pub fn opal_scvh() -> Self {
        let zs = vec![0.00, 0.02, 0.04];
        let xs_z0 = vec![0.00, 0.20, 0.40, 0.60, 0.80, 1.00];
        let xs_zpos = vec![0.00, 0.20, 0.40, 0.60, 0.80];
        let xs_for_z = vec![xs_z0, xs_zpos.clone(), xs_zpos];
        Self { zs, xs_for_z }
    }

    /// Standard `FreeEOS` composition grid (`nZs = 15`).
    #[must_use]
    pub fn free_eos() -> Self {
        let zs = vec![
            0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60,
            0.70, 0.80, 0.90, 1.00,
        ];
        let mut xs_for_z = Vec::with_capacity(zs.len());
        for (i, &z) in zs.iter().enumerate() {
            if i < 5 {
                xs_for_z.push(vec![
                    0.0,
                    0.1,
                    0.2,
                    0.3,
                    0.4,
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    1.0 - z,
                ]);
            } else if i == 5 {
                xs_for_z.push(vec![0.0, 0.1, 0.4, 0.9]);
            } else if i < 13 {
                xs_for_z.push(vec![0.0, 0.1, 1.0 - z]);
            } else if i == 13 {
                xs_for_z.push(vec![0.0, 0.1]);
            } else {
                xs_for_z.push(vec![0.0]);
            }
        }
        Self { zs, xs_for_z }
    }
}

/// Formats a mass fraction $v \in [0, 1]$ into a two- or three-digit string (`setstr`).
///
/// Mirrors `Get_eosDT_Table_Filenames::setstr` (`eosdt_load_tables.f90:194-204`),
/// including Fortran fixed-width field overflows (`"0*"` on `[0.095, 0.09999]`
/// and `< -0.005`, `"**"` on `[0.995, 0.99999]`).
#[must_use]
pub fn format_xz_str(v: f64) -> String {
    if v > 0.99999 {
        "100".to_string()
    } else if v > 0.09999 {
        let iv = (100.0 * v + 0.5).floor();
        if (0.0..=99.0).contains(&iv) {
            format!("{:02}", iv as i32)
        } else {
            "**".to_string()
        }
    } else {
        let iv = (100.0 * v + 0.5).floor();
        if (0.0..=9.0).contains(&iv) {
            format!("0{}", iv as i32)
        } else {
            "0*".to_string()
        }
    }
}

/// Rejects non-bundled `eosDT_file_prefix` or `suffix_for_FreeEOS_Z` overrides
/// (`eos/defaults/eos.defaults:121-124, 299`, `eosdt_load_tables.f90:176-190`):
/// SPYRES bundles only `'mesa'` prefix tables with `''` suffixes for indices
/// `1..=12` and `'_CO'` for indices `13..=15`.
///
/// # Errors
/// Returns [`EosError::InvalidState`] when any prefix or suffix differs from
/// the bundled table layout.
pub fn validate_bundled_eosdt_table_controls(
    eosdt_file_prefix: &str,
    suffix_for_free_eos_z: &[String],
) -> Result<(), EosError> {
    let prefix = eosdt_file_prefix.trim();
    if prefix != "mesa" {
        return Err(EosError::InvalidState {
            context: "validate_bundled_eosdt_table_controls",
            detail: format!(
                "unsupported 'eosDT_file_prefix' = '{prefix}': \
                 only bundled 'mesa' tables are supported"
            ),
        });
    }
    for (idx, suffix) in suffix_for_free_eos_z.iter().take(FREEEOS_NUM_ZS).enumerate() {
        let expected = if idx >= 12 { "_CO" } else { "" };
        let got = suffix.trim();
        if got != expected {
            return Err(EosError::InvalidState {
                context: "validate_bundled_eosdt_table_controls",
                detail: format!(
                    "unsupported 'suffix_for_FreeEOS_Z({})' = '{got}': \
                     only bundled FreeEOS tables ('{expected}') are supported",
                    idx + 1
                ),
            });
        }
    }
    Ok(())
}

/// Returns the table filename stem (e.g. `mesa-eosDT_02z60x`) parameterized by
/// `eosdt_file_prefix` and `suffix_for_free_eos_z` (`Get_eosDT_Table_Filenames`,
/// `eos/private/eosdt_load_tables.f90:156-206`).
#[must_use]
pub fn eosdt_table_stem_with_controls(
    kind: EosDtTableKind,
    xz: &DtXzInfo,
    ix_1based: usize,
    iz_1based: usize,
    eosdt_file_prefix: &str,
    suffix_for_free_eos_z: &[String],
) -> String {
    let z = xz.zs[iz_1based - 1];
    let x = xz.xs_for_z[iz_1based - 1][ix_1based - 1];
    let z_str = format_xz_str(z);
    let x_str = format_xz_str(x);
    let prefix = eosdt_file_prefix.trim();
    match kind {
        EosDtTableKind::OpalScvh => format!("{prefix}-eosDT_{z_str}z{x_str}x"),
        EosDtTableKind::FreeEos => {
            let default_suffix = if iz_1based >= 13 { "_CO" } else { "" };
            let suffix = suffix_for_free_eos_z
                .get(iz_1based - 1)
                .map_or(default_suffix, |s| s.trim());
            format!("{prefix}-FreeEOS_{z_str}z{x_str}x{suffix}")
        }
    }
}

/// Returns the table filename stem (e.g. `mesa-eosDT_02z60x`) for `(kind, ix_1based, iz_1based)`
/// with default `'mesa'` prefix and `'_CO'` FreeEOS high-$Z$ suffix.
#[must_use]
pub fn eosdt_table_stem(
    kind: EosDtTableKind,
    xz: &DtXzInfo,
    ix_1based: usize,
    iz_1based: usize,
) -> String {
    eosdt_table_stem_with_controls(kind, xz, ix_1based, iz_1based, "mesa", &[])
}

/// Returns `(fname, cache_filename, temp_cache_filename)` matching upstream
/// `Get_eosDT_Table_Filenames` (`eos/private/eosdt_load_tables.f90:156-206`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn get_eosdt_table_filenames(
    kind: EosDtTableKind,
    xz: &DtXzInfo,
    ix_1based: usize,
    iz_1based: usize,
    eosdt_file_prefix: &str,
    suffix_for_free_eos_z: &[String],
    data_dir: &str,
    eosdt_cache_dir: &str,
    eosdt_temp_cache_dir: &str,
) -> (String, String, String) {
    let stem = eosdt_table_stem_with_controls(
        kind,
        xz,
        ix_1based,
        iz_1based,
        eosdt_file_prefix,
        suffix_for_free_eos_z,
    );
    let data_subdir = match kind {
        EosDtTableKind::OpalScvh => "eosDT_data",
        EosDtTableKind::FreeEos => "eosFreeEOS_data",
    };
    let join_slash = |dir: &str, leaf: &str| {
        let trimmed = dir.trim_end_matches('/');
        if trimmed.is_empty() {
            format!("/{leaf}")
        } else {
            format!("{trimmed}/{leaf}")
        }
    };
    let fname = join_slash(data_dir, &format!("{data_subdir}/{stem}.data"));
    let cache_filename = join_slash(eosdt_cache_dir, &format!("{stem}.bin"));
    let temp_cache_filename =
        join_slash(eosdt_temp_cache_dir, &format!("{stem}.bin"));
    (fname, cache_filename, temp_cache_filename)
}

/// Returns the relative `.data` file path under a MESA `data` directory
/// (`Get_eosDT_Table_Filenames`, `eos/private/eosdt_load_tables.f90:156-206`).
#[must_use]
pub fn eosdt_relative_data_path(
    kind: EosDtTableKind,
    xz: &DtXzInfo,
    ix_1based: usize,
    iz_1based: usize,
) -> String {
    let stem = eosdt_table_stem(kind, xz, ix_1based, iz_1based);
    match kind {
        EosDtTableKind::OpalScvh => format!("eosDT_data/{stem}.data"),
        EosDtTableKind::FreeEos => format!("eosFreeEOS_data/{stem}.data"),
    }
}

/// Collection of `OPAL/SCVH` and `FreeEOS` 4D tables backed by a unified
/// Clock-LRU slice cache and weak thread-local fast-path handles.
#[derive(Debug)]
pub struct EosDtTableSet {
    set_id: u64,
    /// Composition grid for `OPAL/SCVH`.
    pub opal_xz: DtXzInfo,
    /// Composition grid for `FreeEOS`.
    pub free_xz: DtXzInfo,
    /// Optional root MESA `data` directory for raw ASCII `.data` loading.
    pub data_dir: Option<PathBuf>,
    /// Unified Clock-LRU cache of `(kind, ix_1based, iz_1based)` slices
    /// capped at `MAX_CACHED_4D_TABLES`.
    slices: Mutex<VecDeque<(SliceKey, Arc<CachedDtEntry>)>>,
    /// Derived cache paths already SHA-256-verified in this table set for
    /// low-overhead streaming reload after Clock-LRU eviction.
    verified_cache_paths: Mutex<HashMap<SliceKey, PathBuf>>,
    /// Serializes slice cache misses across Rayon workers so duplicate slices
    /// are never decoded simultaneously in RAM.
    load_lock: Mutex<()>,
}

static BUILTIN_DT_TABLES: OnceLock<EosDtTableSet> = OnceLock::new();

/// `num_FreeEOS_Xs` by `num_FreeEOS_Zs` (`eos/public/eos_def.f90:203-204`),
/// the larger of the two table grids.
const XZ_FLAG_IX: usize = 12;
const XZ_FLAG_IZ: usize = 15;
const XZ_FLAGS_PER_KIND: usize = XZ_FLAG_IX * XZ_FLAG_IZ;

/// `eosDT_XZ_loaded` and `FreeEOS_XZ_loaded` (`eos/public/eos_def.f90:
/// 374-375`): the `(X, Z)` tables the EOS has read since `eos_init`
/// cleared them (`:468-470`). Upstream sets a flag when
/// `load_single_eosDT_table_by_id` reads the table
/// (`eos/private/eosdt_load_tables.f90:96-110`) and frees the data when
/// `eos_shutdown` clears it. SPYRES keeps the data it has read, so the
/// flags are kept apart from the cache and record what upstream would hold.
/// They are process-wide, as upstream's module variables are.
static XZ_LOADED: [AtomicBool; 2 * XZ_FLAGS_PER_KIND] =
    [const { AtomicBool::new(false) }; 2 * XZ_FLAGS_PER_KIND];

fn xz_flag(
    kind: EosDtTableKind,
    ix_1based: usize,
    iz_1based: usize,
) -> Option<&'static AtomicBool> {
    if ix_1based == 0 || ix_1based > XZ_FLAG_IX {
        return None;
    }
    if iz_1based == 0 || iz_1based > XZ_FLAG_IZ {
        return None;
    }
    let base = match kind {
        EosDtTableKind::OpalScvh => 0,
        EosDtTableKind::FreeEos => XZ_FLAGS_PER_KIND,
    };
    XZ_LOADED
        .get(base + (ix_1based - 1) * XZ_FLAG_IZ + (iz_1based - 1))
}

/// `num_eos_files_loaded` (`eos/public/eos_lib.f90:872-879`): the number
/// of eosDT (OPAL/SCVH) and FreeEOS `(X, Z)` tables read since the last
/// `eos_init`, as `(num_DT, num_FreeEOS)`.
#[must_use]
pub fn num_eos_files_loaded() -> (usize, usize) {
    let count = |r: std::ops::Range<usize>| {
        XZ_LOADED[r].iter().filter(|f| f.load(Ordering::Relaxed)).count()
    };
    (
        count(0..XZ_FLAGS_PER_KIND),
        count(XZ_FLAGS_PER_KIND..2 * XZ_FLAGS_PER_KIND),
    )
}

/// What `eos_shutdown` followed by `eos_init` does to the loaded flags
/// (`star/private/init.f90:1218-1230`, `eos/public/eos_def.f90:468-470,
/// 568-640`): every `(X, Z)` table counts as not loaded again. The table
/// data stay cached, since a reread gives the same values.
pub fn clear_eos_files_loaded() {
    for f in &XZ_LOADED {
        f.store(false, Ordering::Relaxed);
    }
}

impl EosDtTableSet {
    /// Returns a reference to the lazily initialized `EosDtTableSet`.
    #[must_use]
    pub fn builtin() -> &'static Self {
        BUILTIN_DT_TABLES.get_or_init(Self::load_builtin)
    }

    /// Creates a new `EosDtTableSet` backed by an explicit MESA `data_dir`.
    #[must_use]
    pub fn with_data_dir(data_dir: impl Into<PathBuf>) -> Self {
        let mut set = Self::load_builtin();
        set.data_dir = Some(data_dir.into());
        set
    }

    fn load_builtin() -> Self {
        Self {
            set_id: NEXT_SET_ID.fetch_add(1, Ordering::Relaxed),
            opal_xz: DtXzInfo::opal_scvh(),
            free_xz: DtXzInfo::free_eos(),
            data_dir: resolve_mesa_data_dir(),
            slices: Mutex::new(VecDeque::with_capacity(MAX_CACHED_4D_TABLES)),
            verified_cache_paths: Mutex::new(HashMap::new()),
            load_lock: Mutex::new(()),
        }
    }

    /// Retrieves or lazily loads the `(ix_1based, iz_1based)` table for `kind`.
    pub fn get_table(
        &self,
        kind: EosDtTableKind,
        ix_1based: usize,
        iz_1based: usize,
    ) -> Result<Arc<EosDtXzTable>, EosError> {
        let xz = match kind {
            EosDtTableKind::OpalScvh => &self.opal_xz,
            EosDtTableKind::FreeEos => &self.free_xz,
        };
        let valid_idx = ix_1based >= 1
            && iz_1based >= 1
            && xz
                .xs_for_z
                .get(iz_1based - 1)
                .is_some_and(|row| ix_1based <= row.len());
        if !valid_idx {
            return Err(EosError::InvalidState {
                context: "EosDtTableSet::get_table",
                detail: format!(
                    "invalid {kind:?} indices (ix={ix_1based}, iz={iz_1based})"
                ),
            });
        }

        // `eos/private/eosdt_load_tables.f90:96-110`: the table counts as
        // loaded from its first use.
        if let Some(f) = xz_flag(kind, ix_1based, iz_1based) {
            if !f.load(Ordering::Relaxed) {
                f.store(true, Ordering::Relaxed);
            }
        }
        let tl_key = (self.set_id, kind, ix_1based, iz_1based);
        if let Some(hit) = Self::lookup_tl_slice(tl_key) {
            return Ok(Arc::clone(&hit.table));
        }

        let key = (kind, ix_1based, iz_1based);
        if let Some(hit) = self.lookup_slice_cache(key) {
            Self::record_tl_slice(tl_key, &hit);
            return Ok(Arc::clone(&hit.table));
        }

        let load_guard = self
            .load_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hit) = self.lookup_slice_cache(key) {
            drop(load_guard);
            Self::record_tl_slice(tl_key, &hit);
            return Ok(Arc::clone(&hit.table));
        }

        // Evict one cold slice before reading/decoding the incoming ~78.75 MiB
        // slice so resident 4D slices never transiently peak at cap + 1, and
        // reuse its backing Vec<EosDtVertex> to avoid page-fault overhead.
        let mut reused_dense =
            evict_cold_slice_before_load(&self.slices, MAX_CACHED_4D_TABLES);

        let verified_path = self
            .verified_cache_paths
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned();
        let reloaded = if let Some(ref cache_file) = verified_path {
            if let Ok(tbl) = reload_verified_dt_slice_streaming_with_buf(
                cache_file,
                reused_dense.take(),
            ) {
                Some(tbl)
            } else {
                let _ = self
                    .verified_cache_paths
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(&key);
                None
            }
        } else {
            None
        };

        let loaded = if let Some(tbl) = reloaded {
            tbl
        } else {
            let stem = eosdt_table_stem(kind, xz, ix_1based, iz_1based);
            let (tbl, new_cache_path) =
                load_or_build_dt_slice_with_cache_path_with_buf(
                    self.data_dir.as_deref(),
                    kind,
                    &stem,
                    reused_dense.take(),
                )?;
            if let Some(cache_file) = new_cache_path {
                let _ = self
                    .verified_cache_paths
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(key, cache_file);
            }
            tbl
        };

        let entry = CachedDtEntry::new(Arc::new(loaded));
        {
            let mut guard = self
                .slices
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                if let Some((k, existing)) = guard.remove(pos) {
                    existing.referenced.store(true, Ordering::Relaxed);
                    guard.push_front((k, Arc::clone(&existing)));
                    drop(guard);
                    drop(load_guard);
                    Self::record_tl_slice(tl_key, &existing);
                    return Ok(Arc::clone(&existing.table));
                }
            }
            evict_clock_lru(&mut guard, MAX_CACHED_4D_TABLES.saturating_sub(1));
            guard.push_front((key, Arc::clone(&entry)));
        }
        drop(load_guard);
        Self::record_tl_slice(tl_key, &entry);
        Ok(Arc::clone(&entry.table))
    }

    /// Retrieves or lazily loads the `(ix_1based, iz_1based)` table for `kind`
    /// after verifying that `controls` uses the bundled table naming.
    ///
    /// # Errors
    /// Returns [`EosError::InvalidState`] on custom `eosDT_file_prefix` or
    /// `suffix_for_FreeEOS_Z` overrides, or propagates [`Self::get_table`].
    pub fn get_table_with_controls(
        &self,
        kind: EosDtTableKind,
        ix_1based: usize,
        iz_1based: usize,
        controls: &EosControlsState,
    ) -> Result<Arc<EosDtXzTable>, EosError> {
        validate_bundled_eosdt_table_controls(
            &controls.eosdt_file_prefix,
            &controls.suffix_for_free_eos_z,
        )?;
        self.get_table(kind, ix_1based, iz_1based)
    }

    /// Loads one 4D `(X, Z)` slice under `state` tracking flags after
    /// verifying that `controls` uses the bundled table naming.
    ///
    /// # Errors
    /// Returns [`EosError::InvalidState`] on custom `eosDT_file_prefix` or
    /// `suffix_for_FreeEOS_Z` overrides, or propagates
    /// [`Self::load_single_eosdt_table_by_id`].
    pub fn load_single_eosdt_table_by_id_with_controls(
        &self,
        state: &mut EosDefState,
        controls: &EosControlsState,
        kind: EosDtTableKind,
        ix_1based: usize,
        iz_1based: usize,
    ) -> Result<Arc<EosDtXzTable>, EosError> {
        validate_bundled_eosdt_table_controls(
            &controls.eosdt_file_prefix,
            &controls.suffix_for_free_eos_z,
        )?;
        self.load_single_eosdt_table_by_id(state, kind, ix_1based, iz_1based)
    }

    /// Loads one 4D `(X, Z)` slice under `state` tracking flags
    /// (`load_single_eosDT_table_by_id`, `eos/private/eosdt_load_tables.f90:86-153`).
    pub fn load_single_eosdt_table_by_id(
        &self,
        state: &mut EosDefState,
        kind: EosDtTableKind,
        ix_1based: usize,
        iz_1based: usize,
    ) -> Result<Arc<EosDtXzTable>, EosError> {
        let _ = match kind {
            EosDtTableKind::FreeEos => state
                .free_eos_xz_loaded
                .get(ix_1based.wrapping_sub(1))
                .and_then(|row| row.get(iz_1based.wrapping_sub(1)))
                .copied(),
            EosDtTableKind::OpalScvh => state
                .eosdt_xz_loaded
                .get(ix_1based.wrapping_sub(1))
                .and_then(|row| row.get(iz_1based.wrapping_sub(1)))
                .copied(),
        };
        load_single_eosdt_do_read(state, self, kind, ix_1based, iz_1based)
    }

    fn lookup_tl_slice(tl_key: TlSliceKey) -> Option<Arc<CachedDtEntry>> {
        TL_SLICE_CACHE.with(|tl| {
            let mut cache = tl.borrow_mut();
            let pos = cache.iter().position(|(k, _)| *k == tl_key)?;
            let (_, weak) = cache.remove(pos)?;
            let entry = weak.upgrade()?;
            if !entry.referenced.load(Ordering::Relaxed) {
                entry.referenced.store(true, Ordering::Relaxed);
            }
            cache.push_front((tl_key, weak));
            Some(entry)
        })
    }

    fn lookup_slice_cache(&self, key: SliceKey) -> Option<Arc<CachedDtEntry>> {
        let mut guard = self
            .slices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let pos = guard.iter().position(|(k, _)| *k == key)?;
        let (k, entry) = guard.remove(pos)?;
        if !entry.referenced.load(Ordering::Relaxed) {
            entry.referenced.store(true, Ordering::Relaxed);
        }
        let cloned = Arc::clone(&entry);
        guard.push_front((k, entry));
        Some(cloned)
    }

    fn record_tl_slice(tl_key: TlSliceKey, entry: &Arc<CachedDtEntry>) {
        TL_SLICE_CACHE.with(|tl| {
            let mut cache = tl.borrow_mut();
            if let Some(pos) = cache.iter().position(|(k, _)| *k == tl_key) {
                let _ = cache.remove(pos);
            }
            cache.push_front((tl_key, Arc::downgrade(entry)));
            while cache.len() > TL_SLICE_CACHE_CAP {
                let _ = cache.pop_back();
            }
        });
    }
}

#[cfg(test)]
#[path = "../unit_tests/inline/table_set.rs"]
mod tests;
