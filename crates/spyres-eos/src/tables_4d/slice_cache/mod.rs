// SPDX-License-Identifier: GPL-3.0-or-later
//! Verified runtime spline cache reader/writer (`FMCENV01` wrapping
//! `FMDT4D01` / `FMCMS001`) and upstream MESA Fortran `.bin` cache reader for
//! `OPAL/SCVH`, `FreeEOS`, and `CMS` tables .
//!
//! Runtime caches live strictly under [`spyres_utils::resolve_spyres_cache_dir`]
//! (`~/.cache/spyres/derived/v1/` or `$SPYRES_CACHE_DIR/v1/`), never inside
//! the verified `SPYRES_DATA_DIR`, and carry both the source file `SHA-256`
//! and payload `SHA-256`. Corrupted cache files fail loudly rather than falling
//! back silently.

mod codec;

pub(crate) use codec::reload_verified_dt_slice_streaming_with_buf;
pub use codec::{
    encode_cms_slice_bytes, encode_dt_slice_bytes, CMS_SLICE_BIN_MAGIC,
    DT_SLICE_BIN_MAGIC, SLICE_CACHE_BUILDER_VERSION,
};

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use spyres_math::{numerics_mode, NumericsMode};
use spyres_utils::cache_envelope::{
    open_verified_cache_streaming, write_verified_cache_atomic,
};
use spyres_utils::resolve_spyres_cache_dir;
use spyres_utils::sha256::compute_sha256_file;

use crate::cms::table::CmsXTable;
use crate::helm::table_io::resolve_spyres_data_dir;
use crate::tables_4d::spline::{EosDtTableKind, EosDtVertex, EosDtXzTable};
use crate::types::EosError;

use codec::{
    decode_cms_slice_bytes, decode_dt_slice_from_reader, map_cache_err,
    read_mesa_eosdt_cache_bin,
};

/// Cache file for one slice, one source file, one builder version, and one numerics mode.
///
/// The fitted coefficients depend on both the spline builder (`SLICE_CACHE_BUILDER_VERSION`)
/// and the numerics mode (`CMS` takes `safe_log` of `Cp` and `Cv` in `cms/table.rs`, where
/// `spyres_math::log` is correctly rounded in strict mode and the platform routine in fast mode).
/// Including both in the filename ensures stale older caches rebuild cleanly without colliding.
fn slice_cache_path(
    cache_root: &Path,
    stem: &str,
    source_sha256: &str,
    mode: NumericsMode,
) -> PathBuf {
    cache_root.join("eos_4d_slices").join(format!(
        "{stem}.{}.v{SLICE_CACHE_BUILDER_VERSION}.{}.bin",
        &source_sha256[..16],
        mode.as_str()
    ))
}

#[allow(clippy::too_many_arguments)]
fn load_or_populate_slice_cache_in<T>(
    context: &'static str,
    stem: &str,
    source_path: &Path,
    payload_tag: [u8; 8],
    cache_root: Option<&Path>,
    build_from_source: impl FnOnce() -> Result<T, EosError>,
    encode_payload: impl FnOnce(&T) -> Result<Vec<u8>, String>,
    decode_payload: impl FnOnce(&[u8], &str) -> Result<T, EosError>,
) -> Result<T, EosError> {
    let (loaded, _cache_path) = load_or_populate_slice_cache_reader_with_path(
        context,
        stem,
        source_path,
        payload_tag,
        cache_root,
        build_from_source,
        encode_payload,
        |mut reader, payload_len, label| {
            let len = usize::try_from(payload_len).map_err(|_| {
                map_cache_err(
                    context,
                    format!("{label}: runtime cache payload length overflow"),
                )
            })?;
            let mut payload = vec![0_u8; len];
            reader.read_exact(&mut payload).map_err(|e| {
                map_cache_err(
                    context,
                    format!(
                        "{label}: failed to read verified cache payload: {e}"
                    ),
                )
            })?;
            decode_payload(&payload, label)
        },
    )?;
    Ok(loaded)
}

#[allow(clippy::too_many_arguments)]
fn load_or_populate_slice_cache_reader_with_path<T>(
    context: &'static str,
    stem: &str,
    source_path: &Path,
    payload_tag: [u8; 8],
    cache_root: Option<&Path>,
    build_from_source: impl FnOnce() -> Result<T, EosError>,
    encode_payload: impl FnOnce(&T) -> Result<Vec<u8>, String>,
    decode_reader: impl FnOnce(BufReader<File>, u64, &str) -> Result<T, EosError>,
) -> Result<(T, Option<PathBuf>), EosError> {
    let source_sha = compute_sha256_file(source_path).map_err(|e| {
        map_cache_err(
            context,
            format!("failed to hash source {}: {e}", source_path.display()),
        )
    })?;

    if let Some(cache_root) = cache_root {
        let cache_file =
            slice_cache_path(cache_root, stem, &source_sha, numerics_mode());
        if cache_file.is_file() {
            let label = cache_file.display().to_string();
            let (reader, payload_len) = open_verified_cache_streaming(
                &cache_file,
                SLICE_CACHE_BUILDER_VERSION,
                &payload_tag,
                &source_sha,
            )
            .map_err(|detail| map_cache_err(context, detail))?;
            let decoded = decode_reader(reader, payload_len, &label)?;
            return Ok((decoded, Some(cache_file)));
        }

        let built = build_from_source()?;
        let payload = encode_payload(&built).map_err(|detail| {
            map_cache_err(context, format!("{stem}: {detail}"))
        })?;
        write_verified_cache_atomic(
            &cache_file,
            SLICE_CACHE_BUILDER_VERSION,
            &payload_tag,
            &source_sha,
            &payload,
        )
        .map_err(|detail| map_cache_err(context, detail))?;
        return Ok((built, Some(cache_file)));
    }

    Ok((build_from_source()?, None))
}

pub(crate) fn load_or_build_dt_slice_with_cache_path_with_buf(
    mesa_data_dir: Option<&Path>,
    kind: EosDtTableKind,
    stem: &str,
    reuse_dense: Option<Vec<EosDtVertex>>,
) -> Result<(EosDtXzTable, Option<PathBuf>), EosError> {
    let flex_dir = resolve_spyres_data_dir();
    let cache_root = resolve_spyres_cache_dir();
    load_or_build_dt_slice_with_cache_path_in_with_buf(
        &flex_dir,
        mesa_data_dir,
        cache_root.as_deref(),
        kind,
        stem,
        reuse_dense,
    )
}

#[doc(hidden)]
pub fn load_or_build_dt_slice_in(
    flex_dir: &Path,
    mesa_data_dir: Option<&Path>,
    cache_root: Option<&Path>,
    kind: EosDtTableKind,
    stem: &str,
) -> Result<EosDtXzTable, EosError> {
    let (tbl, _cache_path) = load_or_build_dt_slice_with_cache_path_in(
        flex_dir,
        mesa_data_dir,
        cache_root,
        kind,
        stem,
    )?;
    Ok(tbl)
}

pub(crate) fn load_or_build_dt_slice_with_cache_path_in(
    flex_dir: &Path,
    mesa_data_dir: Option<&Path>,
    cache_root: Option<&Path>,
    kind: EosDtTableKind,
    stem: &str,
) -> Result<(EosDtXzTable, Option<PathBuf>), EosError> {
    load_or_build_dt_slice_with_cache_path_in_with_buf(
        flex_dir,
        mesa_data_dir,
        cache_root,
        kind,
        stem,
        None,
    )
}

fn load_or_build_dt_slice_with_cache_path_in_with_buf(
    flex_dir: &Path,
    mesa_data_dir: Option<&Path>,
    cache_root: Option<&Path>,
    kind: EosDtTableKind,
    stem: &str,
    reuse_dense: Option<Vec<EosDtVertex>>,
) -> Result<(EosDtXzTable, Option<PathBuf>), EosError> {
    let raw_bin = flex_dir.join("eos_4d_raw").join(format!("{stem}.raw"));
    if raw_bin.is_file() {
        return load_or_populate_slice_cache_reader_with_path(
            "load_or_build_dt_slice",
            stem,
            &raw_bin,
            *DT_SLICE_BIN_MAGIC,
            cache_root,
            || EosDtXzTable::from_raw_bin(&raw_bin),
            encode_dt_slice_bytes,
            |reader, payload_len, label| {
                decode_dt_slice_from_reader(
                    "load_or_build_dt_slice",
                    reader,
                    payload_len,
                    label,
                    reuse_dense,
                    true,
                )
            },
        );
    }

    if let Some(data_dir) = mesa_data_dir {
        let subdir = match kind {
            EosDtTableKind::OpalScvh => "eosDT_data",
            EosDtTableKind::FreeEos => "eosFreeEOS_data",
        };
        let mesa_cache_1 = data_dir
            .join("eosDT_data")
            .join("cache")
            .join(format!("{stem}.bin"));
        let mesa_cache_2 = data_dir
            .join(subdir)
            .join("cache")
            .join(format!("{stem}.bin"));
        let ascii_path = data_dir.join(subdir).join(format!("{stem}.data"));

        let source_path = if mesa_cache_1.is_file() {
            mesa_cache_1
        } else if mesa_cache_2.is_file() {
            mesa_cache_2
        } else if ascii_path.is_file() {
            ascii_path
        } else {
            return Err(map_cache_err(
                "load_or_build_dt_slice",
                format!(
                    "SPYRES 4D EOS slice '{stem}' not found in {} or {}. \
                     Run 'spyres data fetch' (or set SPYRES_DATA_DIR).",
                    flex_dir.display(),
                    data_dir.display()
                ),
            ));
        };

        return load_or_populate_slice_cache_reader_with_path(
            "load_or_build_dt_slice",
            stem,
            &source_path,
            *DT_SLICE_BIN_MAGIC,
            cache_root,
            || {
                if source_path.extension().and_then(|s| s.to_str())
                    == Some("bin")
                {
                    read_mesa_eosdt_cache_bin(&source_path)
                } else {
                    EosDtXzTable::from_data_file(&source_path)
                }
            },
            encode_dt_slice_bytes,
            |reader, payload_len, label| {
                decode_dt_slice_from_reader(
                    "load_or_build_dt_slice",
                    reader,
                    payload_len,
                    label,
                    reuse_dense,
                    true,
                )
            },
        );
    }

    Err(EosError::TableIo {
        context: "load_or_build_dt_slice",
        detail: format!(
            "SPYRES 4D EOS slice '{stem}' not found in {}. \
             Run 'spyres data fetch' (or set SPYRES_DATA_DIR) to download \
             the verified data-v1 physics table bundle.",
            flex_dir.display()
        ),
    })
}

/// Loads or builds a full `CMS` `CmsXTable` slice, caching in
/// [`resolve_spyres_cache_dir`] keyed by source `SHA-256` and numerics mode.
pub fn load_or_build_cms_slice(
    mesa_data_dir: Option<&Path>,
    stem: &str,
) -> Result<CmsXTable, EosError> {
    let flex_dir = resolve_spyres_data_dir();
    let cache_root = resolve_spyres_cache_dir();
    load_or_build_cms_slice_in(
        &flex_dir,
        mesa_data_dir,
        cache_root.as_deref(),
        stem,
    )
}

/// Cache key suffix distinguishing rebuilt CMS `(logT, logRho)` slices
/// whose axis grids match upstream sequential step addition (`cms/table.rs`)
/// from earlier cached `v1` files on disk.
const CMS_CACHE_STEM_SUFFIX: &str = ".cms2";

#[doc(hidden)]
pub fn load_or_build_cms_slice_in(
    flex_dir: &Path,
    mesa_data_dir: Option<&Path>,
    cache_root: Option<&Path>,
    stem: &str,
) -> Result<CmsXTable, EosError> {
    let cache_stem = format!("{stem}{CMS_CACHE_STEM_SUFFIX}");
    let raw_bin = flex_dir.join("eos_4d_raw").join(format!("{stem}.raw"));
    if raw_bin.is_file() {
        return load_or_populate_slice_cache_in(
            "load_or_build_cms_slice",
            &cache_stem,
            &raw_bin,
            *CMS_SLICE_BIN_MAGIC,
            cache_root,
            || CmsXTable::from_raw_bin(&raw_bin),
            encode_cms_slice_bytes,
            decode_cms_slice_bytes,
        );
    }

    if let Some(data_dir) = mesa_data_dir {
        let ascii_path =
            data_dir.join("eosCMS_data").join(format!("{stem}.data"));
        return load_or_populate_slice_cache_in(
            "load_or_build_cms_slice",
            &cache_stem,
            &ascii_path,
            *CMS_SLICE_BIN_MAGIC,
            cache_root,
            || CmsXTable::from_data_file(&ascii_path),
            encode_cms_slice_bytes,
            decode_cms_slice_bytes,
        );
    }

    Err(EosError::TableIo {
        context: "load_or_build_cms_slice",
        detail: format!(
            "SPYRES CMS EOS slice '{stem}' not found in {}. \
             Run 'spyres data fetch' (or set SPYRES_DATA_DIR) to download \
             the verified data-v1 physics table bundle.",
            flex_dir.display()
        ),
    })
}

#[cfg(test)]
#[path = "../../unit_tests/inline/slice_cache.rs"]
mod tests;
