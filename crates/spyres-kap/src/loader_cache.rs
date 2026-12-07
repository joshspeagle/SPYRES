// SPDX-License-Identifier: GPL-3.0-or-later
//! Opacity data directory resolution, `FMKAP001` source fingerprinting, and
//! `FMCENV01` verified runtime cache management (`loader_ascii` support).

use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use spyres_utils::cache_envelope::{
    read_verified_cache, write_verified_cache_atomic,
};
use spyres_utils::sha256::{compute_sha256_file, Sha256Hasher};
use spyres_utils::{resolve_spyres_cache_dir, resolve_spyres_data_dir};

use crate::loader::KapTables;
use crate::loader_ascii::{
    build_full_kap_tables_bytes, fixed_field, parse_kapcn_fixed_f,
};
use crate::loader_parse::parse_kap_tables;
use crate::spline::get_output_string;
use crate::types::KapError;

/// Magic header for `FMKAP001` opacity binary payload.
pub const KAP_FULL_BIN_MAGIC: &[u8; 8] = b"FMKAP001";

/// Builder version stamped into `FMCENV01` runtime caches for `kap`.
const KAP_CACHE_BUILDER_VERSION: u32 = 1;

pub(crate) const FIXED_PREFIXES: &[&str] = &[
    "gs98",
    "gn93",
    "a09",
    "OP_gs98",
    "OP_a09_nans_removed_by_hand",
    "lowT_fa05_gs98",
    "lowT_fa05_gn93",
    "lowT_fa05_a09p",
];

pub(crate) const FIXED_ZS: [f64; 13] = [
    0.0, 0.0001, 0.0003, 0.001, 0.002, 0.004, 0.01, 0.02, 0.03, 0.04, 0.06,
    0.08, 0.100,
];
pub(crate) const FIXED_XS: [f64; 10] =
    [0.00, 0.10, 0.20, 0.35, 0.50, 0.70, 0.80, 0.90, 0.95, 1.0];
pub(crate) const FIXED_NUM_XS: [usize; 13] =
    [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 8];

// Matches `kap_lowT_Freedman11_Zs` in `kap/public/kap_def.f90:616-622` at tag 26.4.1.
pub(crate) const FREEDMAN_ZS: [f64; 7] =
    [0.01, 0.02, 0.04, 0.10, 0.20, 0.63, 1.00];

pub(crate) const CO_PREFIXES: &[&str] = &["gn93_co", "gs98_co", "a09_co"];
pub(crate) const CO_ZS: [f64; 8] =
    [0.000, 0.001, 0.004, 0.010, 0.020, 0.030, 0.050, 0.100];
pub(crate) const CO_XS: [f64; 5] = [0.00, 0.03, 0.10, 0.35, 0.70];

/// Resolve an optional upstream MESA `kap_data` directory when raw ASCII tables are present.
#[must_use]
pub fn find_kap_data_dir() -> Option<PathBuf> {
    if let Ok(val) = std::env::var("SPYRES_DATA_DIR") {
        let p = PathBuf::from(&val);
        if p.join("kap_data").is_dir() {
            return Some(p.join("kap_data"));
        }
        if p.join("gs98_z0.0_x0.0.data").is_file() {
            return Some(p);
        }
    }
    if let Ok(val) = std::env::var("MESA_DIR") {
        let p = PathBuf::from(val).join("data").join("kap_data");
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

/// Resolve the immutable `kap_full` bundle path under `$SPYRES_DATA_DIR`.
#[must_use]
pub fn find_kap_bundle_dir() -> PathBuf {
    resolve_spyres_data_dir().join("kap_full")
}

pub(crate) fn kapcn_filename(z: f64) -> &'static str {
    match (z * 1.0e5).round() as i64 {
        1 => "kR_Z1E-5.data",
        3 => "kR_Z3E-5.data",
        10 => "kR_Z1E-4.data",
        30 => "kR_Z3E-4.data",
        100 => "kR_Z1E-3.data",
        200 => "kR_Z2E-3.data",
        300 => "kR_Z3E-3.data",
        400 => "kR_Z4E-3.data",
        500 => "kR_Z5E-3.data",
        600 => "kR_Z6E-3.data",
        800 => "kR_Z8E-3.data",
        1000 => "kR_Z1E-2.data",
        2000 => "kR_Z2E-2.data",
        4000 => "kR_Z4E-2.data",
        _ => "",
    }
}

/// Enumerate every relative `.data` file under `kap_dir` consumed by
/// [`build_full_kap_tables_bytes`] in deterministic order (`1,150` files in
/// MESA `26.4.1`: `1,008` fixed/low-T, `7` `Freedman11`, `120` Type-2 CO,
/// `kR_Z_fCN.data`, and `14` `kapCN` `kR_Z*.data` files).
#[doc(hidden)]
pub fn kap_source_relpaths(kap_dir: &Path) -> Result<Vec<String>, KapError> {
    let mut rels = Vec::with_capacity(1152);
    for &prefix in FIXED_PREFIXES {
        for (iz, &z) in FIXED_ZS.iter().enumerate() {
            for &x_raw in &FIXED_XS[..FIXED_NUM_XS[iz]] {
                let x = if x_raw + z > 1.0 { 1.0 - z } else { x_raw };
                rels.push(format!(
                    "{prefix}_z{}_x{}.data",
                    get_output_string(z)?,
                    get_output_string(x)?
                ));
            }
        }
    }
    for &z in &FREEDMAN_ZS {
        rels.push(format!("lowT_Freedman11_z{}.data", get_output_string(z)?));
    }
    for &prefix in CO_PREFIXES {
        for &z in &CO_ZS {
            for &x in &CO_XS {
                rels.push(format!(
                    "{prefix}_z{}_x{}.data",
                    get_output_string(z)?,
                    get_output_string(x)?
                ));
            }
        }
    }
    rels.push("kR_Z_fCN.data".to_string());
    let fcn_path = kap_dir.join("kR_Z_fCN.data");
    let fcn_text = fs::read_to_string(&fcn_path).map_err(|e| {
        KapError::TableIo(format!("failed to read {}: {e}", fcn_path.display()))
    })?;
    let mut cn_fnames = Vec::new();
    for line in fcn_text.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let z = parse_kapcn_fixed_f(
            fixed_field(line, 0, 7, &fcn_path, "kapCN Z")?,
            5,
            &fcn_path,
            "kapCN Z",
        )?;
        let fname = kapcn_filename(z);
        if fname.is_empty() {
            return Err(KapError::TableIo(format!(
                "unsupported kapCN metallicity Z={z}"
            )));
        }
        if !cn_fnames.contains(&fname) {
            cn_fnames.push(fname);
        }
    }
    cn_fnames.reverse();
    for fname in cn_fnames {
        rels.push(fname.to_string());
    }
    Ok(rels)
}

/// Compute a combined `SHA-256` fingerprint over every raw `kap_data` `.data`
/// input consumed by [`build_full_kap_tables_bytes`] plus `aesopus_section.bin`.
fn compute_kap_source_sha256(
    kap_dir: &Path,
    aesopus_section_path: &Path,
) -> Result<String, KapError> {
    let aes_len = fs::metadata(aesopus_section_path)
        .map_err(|e| {
            KapError::TableIo(format!(
                "failed to stat {}: {e}",
                aesopus_section_path.display()
            ))
        })?
        .len();
    let aes_sha = compute_sha256_file(aesopus_section_path).map_err(|e| {
        KapError::TableIo(format!(
            "failed to read {}: {e}",
            aesopus_section_path.display()
        ))
    })?;

    let relpaths = kap_source_relpaths(kap_dir)?;
    let file_digests: Vec<(String, u64, String)> = relpaths
        .into_par_iter()
        .map(|rel| {
            let p = kap_dir.join(&rel);
            let len = fs::metadata(&p)
                .map_err(|e| {
                    KapError::TableIo(format!(
                        "failed to stat {}: {e}",
                        p.display()
                    ))
                })?
                .len();
            let digest = compute_sha256_file(&p).map_err(|e| {
                KapError::TableIo(format!(
                    "failed to read {}: {e}",
                    p.display()
                ))
            })?;
            Ok((rel, len, digest))
        })
        .collect::<Result<Vec<_>, KapError>>()?;

    let mut hasher = Sha256Hasher::new();
    hasher.update(b"aesopus_section.bin\0");
    hasher.update(&aes_len.to_le_bytes());
    hasher.update(aes_sha.as_bytes());
    for (rel, len, digest) in file_digests {
        hasher.update(rel.as_bytes());
        hasher.update(&[0_u8]);
        hasher.update(&len.to_le_bytes());
        hasher.update(digest.as_bytes());
    }
    Ok(hasher.finalize_hex())
}

/// Load [`KapTables`] from `$SPYRES_DATA_DIR/kap_full/kap_tables_full.bin`, or
/// build from upstream `MESA_DIR/data/kap_data` + `aesopus_section.bin` with
/// verified runtime caching under [`resolve_spyres_cache_dir`].
///
/// # Errors
/// Returns [`KapError::TableIo`] if neither the verified bundle nor upstream
/// tables + `aesopus_section.bin` can be found, read, or parsed, or if a
/// runtime cache file fails verification.
pub(crate) fn load_or_build_kap_tables() -> Result<KapTables, KapError> {
    let bundle_dir = find_kap_bundle_dir();
    let kap_dir = find_kap_data_dir();
    let cache_root = resolve_spyres_cache_dir();
    load_or_build_kap_tables_in(
        &bundle_dir,
        kap_dir.as_deref(),
        cache_root.as_deref(),
    )
}

#[doc(hidden)]
pub fn load_or_build_kap_tables_in(
    bundle_dir: &Path,
    kap_dir: Option<&Path>,
    cache_root: Option<&Path>,
) -> Result<KapTables, KapError> {
    let full_bin_path = bundle_dir.join("kap_tables_full.bin");
    if full_bin_path.is_file() {
        let bytes = fs::read(&full_bin_path).map_err(|e| {
            KapError::TableIo(format!(
                "failed to read {}: {e}",
                full_bin_path.display()
            ))
        })?;
        return parse_kap_tables(&bytes);
    }

    if let Some(kap_dir) = kap_dir {
        let aes_path = kap_dir.join("aesopus_section.bin");
        if !aes_path.is_file() {
            return Err(KapError::TableIo(format!(
                "SPYRES opacity bundle not found at {}, and raw source directory {} \
                 lacks pre-converted aesopus_section.bin. Run 'spyres data fetch' or \
                 'make data-physics' to build the verified FMKAP001 bundle offline.",
                full_bin_path.display(),
                kap_dir.display()
            )));
        }
        let source_sha = compute_kap_source_sha256(kap_dir, &aes_path)?;
        if let Some(cache_root) = cache_root {
            let cache_path = cache_root
                .join("kap")
                .join(format!("kap_tables_full.{}.bin", &source_sha[..16]));
            if cache_path.is_file() {
                let payload = read_verified_cache(
                    &cache_path,
                    KAP_CACHE_BUILDER_VERSION,
                    KAP_FULL_BIN_MAGIC,
                    &source_sha,
                )
                .map_err(KapError::TableIo)?;
                return parse_kap_tables(&payload);
            }
            let bytes = build_full_kap_tables_bytes(kap_dir, &aes_path)?;
            let tables = parse_kap_tables(&bytes)?;
            write_verified_cache_atomic(
                &cache_path,
                KAP_CACHE_BUILDER_VERSION,
                KAP_FULL_BIN_MAGIC,
                &source_sha,
                &bytes,
            )
            .map_err(KapError::TableIo)?;
            return Ok(tables);
        }
        let bytes = build_full_kap_tables_bytes(kap_dir, &aes_path)?;
        return parse_kap_tables(&bytes);
    }

    Err(KapError::TableIo(format!(
        "SPYRES opacity tables not found at {}. \
         Run 'spyres data fetch' (or set SPYRES_DATA_DIR) to download \
         the verified data-v1 physics table bundle.",
        full_bin_path.display()
    )))
}

/// Build and atomically write a validated `FMKAP001` file at `out_path`.
///
/// # Errors
/// Returns [`KapError::TableIo`] if building, validating, or writing fails.
pub fn build_full_kap_tables_file(
    kap_dir: &Path,
    aesopus_section_path: &Path,
    out_path: &Path,
) -> Result<(), KapError> {
    let bytes = build_full_kap_tables_bytes(kap_dir, aesopus_section_path)?;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            KapError::TableIo(format!(
                "failed to create output dir {}: {e}",
                parent.display()
            ))
        })?;
    }
    let tmp =
        out_path.with_extension(format!("bin.tmp.{}", std::process::id()));
    fs::write(&tmp, &bytes).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        KapError::TableIo(format!("failed to write {}: {e}", tmp.display()))
    })?;
    fs::rename(&tmp, out_path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        KapError::TableIo(format!(
            "failed to move {} into place: {e}",
            out_path.display()
        ))
    })?;
    Ok(())
}

#[cfg(test)]
#[path = "unit_tests/inline/loader_cache.rs"]
mod tests;
