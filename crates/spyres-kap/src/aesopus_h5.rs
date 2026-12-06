// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure Safe Rust HDF5 loader and cache for MESA `AESOPUS` low-temperature
//! opacity tables (`kap/private/kap_aesopus.f90:41-325` and
//! `kap/private/load_kap.f90:121`).
//!
//! Reads standard MESA/HDF5 `AESOPUS_*.h5` files via the crate's internal
//! `h5::Hdf5File` reader without external C libraries or `unsafe`.

use std::collections::HashMap;
use std::fs;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use spyres_math::safe_log10;
use spyres_utils::{
    is_bad, resolve_mesa_test_inputs_dir, resolve_spyres_data_dir,
};

use crate::h5::{GroupChild, Hdf5File};
use crate::loader::{kap_tables, AesopusData, AesopusSlice, AesopusZSet};
use crate::types::KapError;

const BUNDLED_AESOPUS_NAME: &str = "AESOPUS_AGSS09.h5";
const MAX_CACHED_CUSTOM_AESOPUS: usize = 16;

fn io_err(msg: impl Into<String>) -> KapError {
    KapError::TableIo(msg.into())
}

/// Borrowed or shared handle to a loaded [`AesopusData`] table.
pub enum AesopusRef {
    /// Reference to the bundled `AESOPUS_AGSS09.h5` table in [`crate::loader::KapTables`].
    Bundled(&'static AesopusData),
    /// Shared reference to a dynamically loaded custom HDF5 `AESOPUS` table.
    Custom(Arc<AesopusData>),
}

impl Deref for AesopusRef {
    type Target = AesopusData;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Bundled(r) => r,
            Self::Custom(a) => a.as_ref(),
        }
    }
}

static CUSTOM_AESOPUS_CACHE: OnceLock<
    Mutex<HashMap<PathBuf, Arc<AesopusData>>>,
> = OnceLock::new();

fn resolve_aesopus_disk_path(trimmed: &str) -> Option<PathBuf> {
    let direct = Path::new(trimmed);
    if direct.is_file() {
        return Some(direct.to_path_buf());
    }
    if direct.is_absolute() {
        return None;
    }
    let mesa_cand = resolve_mesa_test_inputs_dir()
        .join("data")
        .join("kap_data")
        .join(trimmed);
    if mesa_cand.is_file() {
        return Some(mesa_cand);
    }
    let data_cand = resolve_spyres_data_dir().join("kap_data").join(trimmed);
    if data_cand.is_file() {
        return Some(data_cand);
    }
    None
}

/// Returns `true` when `filename` resolves either to the bundled
/// `AESOPUS_AGSS09.h5` table (bare filename) or to an existing file on disk.
#[must_use]
pub fn aesopus_source_exists(filename: &str) -> bool {
    let trimmed = filename.trim();
    if trimmed.is_empty() {
        return false;
    }
    if resolve_aesopus_disk_path(trimmed).is_some() {
        return true;
    }
    !trimmed.contains(['/', '\\']) && trimmed == BUNDLED_AESOPUS_NAME
}

/// Resolves and returns the [`AesopusData`] table for `&kap::AESOPUS_filename`
/// (`kap/private/kap_aesopus.f90:91-110`).
///
/// Precedence:
/// 1. Direct file path (case-relative resolved path or absolute path) if it
///    exists on disk.
/// 2. Bundled `AESOPUS_AGSS09.h5` fast path when `filename` is the bare
///    filename `"AESOPUS_AGSS09.h5"`.
/// 3. `$MESA_DIR/data/kap_data/<filename>` or
///    `SPYRES_DATA_DIR/kap_data/<filename>`.
///
/// # Errors
/// Returns [`KapError::InvalidOption`] if `filename` is empty, or
/// [`KapError::TableIo`] if the HDF5 file is missing, unreadable, or malformed.
pub fn resolve_aesopus_data(filename: &str) -> Result<AesopusRef, KapError> {
    let trimmed = filename.trim();
    if trimmed.is_empty() {
        return Ok(AesopusRef::Bundled(&kap_tables()?.aesopus));
    }
    let Some(disk_path) = resolve_aesopus_disk_path(trimmed) else {
        if !trimmed.contains(['/', '\\']) && trimmed == BUNDLED_AESOPUS_NAME {
            return Ok(AesopusRef::Bundled(&kap_tables()?.aesopus));
        }
        return Err(io_err(format!(
            "cannot open AESOPUS_filename '{trimmed}'"
        )));
    };
    let key = fs::canonicalize(&disk_path).unwrap_or(disk_path.clone());
    let cache = CUSTOM_AESOPUS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(AesopusRef::Custom(Arc::clone(hit)));
        }
    }
    let parsed = Arc::new(load_aesopus_hdf5_file(&disk_path)?);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= MAX_CACHED_CUSTOM_AESOPUS {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&parsed));
    }
    Ok(AesopusRef::Custom(parsed))
}

/// Loads an `AESOPUS` low-temperature opacity HDF5 file from disk.
///
/// # Errors
/// Returns [`KapError::TableIo`] if reading or decoding the HDF5 file fails.
pub fn load_aesopus_hdf5_file(path: &Path) -> Result<AesopusData, KapError> {
    let bytes = fs::read(path).map_err(|e| {
        io_err(format!(
            "failed to read AESOPUS HDF5 '{}': {e}",
            path.display()
        ))
    })?;
    load_aesopus_hdf5_bytes(&bytes).map_err(|e| {
        io_err(format!(
            "failed to parse AESOPUS HDF5 '{}': {e}",
            path.display()
        ))
    })
}

/// Parses an `AESOPUS` low-temperature opacity HDF5 payload from raw bytes
/// (`kap/private/kap_aesopus.f90:100-325`).
///
/// # Errors
/// Returns [`KapError::TableIo`] if the HDF5 structure, datasets, dimensions,
/// or floating-point values are invalid.
pub fn load_aesopus_hdf5_bytes(bytes: &[u8]) -> Result<AesopusData, KapError> {
    let h5 = Hdf5File::parse(bytes)?;
    let root = h5.list_group_children(h5.root_oh_addr, h5.root_symtab)?;

    let read_root_scalar = |name: &str| -> Result<f64, KapError> {
        let child = root
            .get(name)
            .ok_or_else(|| io_err(format!("missing root dataset '{name}'")))?;
        let ds = h5.read_dataset_f64(child.oh_addr)?;
        if ds.vals.len() != 1 || is_bad(ds.vals[0]) {
            return Err(io_err(format!(
                "expected finite scalar dataset '{name}', got len={}",
                ds.vals.len()
            )));
        }
        Ok(ds.vals[0])
    };
    let read_1d = |children: &HashMap<String, GroupChild>,
                   name: &str,
                   context: &str|
     -> Result<Vec<f64>, KapError> {
        let child = children.get(name).ok_or_else(|| {
            io_err(format!("missing dataset '{context}/{name}'"))
        })?;
        let ds = h5.read_dataset_f64(child.oh_addr)?;
        if ds.dims.len() != 1 || ds.vals.is_empty() {
            return Err(io_err(format!(
                "expected non-empty 1D dataset '{context}/{name}', got dims={:?}",
                ds.dims
            )));
        }
        for (idx, &v) in ds.vals.iter().enumerate() {
            if is_bad(v) {
                return Err(io_err(format!(
                    "non-finite value in '{context}/{name}'[{idx}]"
                )));
            }
        }
        Ok(ds.vals)
    };

    let zsun = read_root_scalar("Zsun")?;
    let fco_ref = read_root_scalar("fCO_ref")?;
    let fc_ref = read_root_scalar("fC_ref")?;
    let fn_ref = read_root_scalar("fN_ref")?;

    let zs = read_1d(&root, "Zs", "")?;
    let log_rs = read_1d(&root, "logRs", "")?;
    let log_ts = read_1d(&root, "logTs", "")?;
    for (label, grid) in [("Zs", &zs), ("logRs", &log_rs), ("logTs", &log_ts)] {
        if grid.windows(2).any(|w| w[1] <= w[0]) {
            return Err(io_err(format!(
                "AESOPUS grid '{label}' must be strictly increasing"
            )));
        }
    }
    let log_zs: Vec<f64> = zs.iter().map(|&z| safe_log10(z)).collect();

    let n_lt = log_ts.len();
    let n_lr = log_rs.len();
    let mut ts = Vec::with_capacity(zs.len());

    for &z in &zs {
        // `kap/private/kap_aesopus.f90:157`: `write(Zname, '(f8.6)') ka% Zs(iZ)`
        let z_name = format!("{z:.6}");
        let z_child = root.get(&z_name).ok_or_else(|| {
            io_err(format!("missing AESOPUS metallicity group '{z_name}'"))
        })?;
        let sub = h5.list_group_children(z_child.oh_addr, z_child.symtab)?;
        let xs = read_1d(&sub, "Xs", &z_name)?;
        let fcos = read_1d(&sub, "fCOs", &z_name)?;
        let fcs = read_1d(&sub, "fCs", &z_name)?;
        let fns = read_1d(&sub, "fNs", &z_name)?;

        let kap_child = sub
            .get("kap")
            .ok_or_else(|| io_err(format!("missing dataset '{z_name}/kap'")))?;
        let kap_ds = h5.read_dataset_f32(kap_child.oh_addr)?;
        let expected_dims =
            [n_lt, n_lr, xs.len(), fcos.len(), fcs.len(), fns.len()];
        if kap_ds.dims.as_slice() != expected_dims {
            return Err(io_err(format!(
                "unexpected '{z_name}/kap' shape {:?}, expected {:?}",
                kap_ds.dims, expected_dims
            )));
        }
        // Raw AESOPUS `f32` opacities may hold IEEE `NaN`/`Inf` without erroring
        // (`kap/private/kap_aesopus.f90:244-292`); grids/scalars above remain checked.

        // Reorder C-order `(n_lt, n_lr, n_x, n_fco, n_fc, n_fn)` into per-composition
        // slices `(n_lt, n_lr)` matching `scripts/data/build_physics_bundles.py:451`
        // (`np.moveaxis(kap, (0, 1), (-2, -1))`) and `low_t.rs:187`.
        let n_x = xs.len();
        let n_fco = fcos.len();
        let n_fc = fcs.len();
        let n_fn = fns.len();
        let num_slices = n_x * n_fco * n_fc * n_fn;
        let slice_len = n_lt * n_lr;
        let mut slices = Vec::with_capacity(num_slices);
        for ix in 0..n_x {
            for ico in 0..n_fco {
                for ic in 0..n_fc {
                    for in_ in 0..n_fn {
                        let comp_off =
                            ((ix * n_fco + ico) * n_fc + ic) * n_fn + in_;
                        let mut raw = Vec::with_capacity(slice_len);
                        for i_lt in 0..n_lt {
                            for i_lr in 0..n_lr {
                                let src = (i_lt * n_lr + i_lr) * num_slices
                                    + comp_off;
                                raw.push(kap_ds.vals[src]);
                            }
                        }
                        slices.push(AesopusSlice {
                            raw_f32: Some(raw),
                            spline: OnceLock::new(),
                        });
                    }
                }
            }
        }

        ts.push(AesopusZSet {
            xs,
            fcos,
            fcs,
            fns,
            slices,
        });
    }

    Ok(AesopusData {
        zsun,
        fco_ref,
        fc_ref,
        fn_ref,
        log_rs,
        log_ts,
        zs,
        log_zs,
        ts,
    })
}
