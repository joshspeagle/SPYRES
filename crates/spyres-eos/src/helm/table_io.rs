// SPDX-License-Identifier: GPL-3.0-or-later
//! Full `HELM` table parsers, binary cache I/O, and shared MESA data-directory
//! resolution (`eos/private/helm_alloc.f90`).

use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::helm::table::{HelmTable, HelmVertex, HELM_IMAX, HELM_JMAX};
use spyres_math::str_to_double;
use spyres_utils::cache_envelope::{
    read_verified_cache, write_verified_cache_atomic,
};
use spyres_utils::resolve_spyres_cache_dir;
use spyres_utils::sha256::compute_sha256_file;

/// Magic header for the full dense `HELM` binary cache (`2701 x 1001 x 21` `f64`).
pub(crate) const HELM_FULL_BIN_MAGIC: &[u8; 8] = b"FMHELM01";

/// Builder version stamped into `FMCENV01` runtime caches for `HELM`.
const HELM_CACHE_BUILDER_VERSION: u32 = 1;

/// Number of `f64` values stored per [`HelmVertex`] (`9 + 4 + 4 + 4 = 21`).
const FLOATS_PER_VERTEX: usize = 21;

/// Byte size of one serialized [`HelmVertex`] (`21 * 8 = 168` bytes).
const BYTES_PER_VERTEX: usize = FLOATS_PER_VERTEX * 8;

pub use spyres_utils::resolve_spyres_data_dir;

/// Resolves an optional upstream MESA `data` directory containing raw ASCII `eosDT_data/`.
#[must_use]
pub(crate) fn resolve_mesa_data_dir() -> Option<PathBuf> {
    for var in ["SPYRES_EOS_DATA_DIR", "SPYRES_DATA_DIR", "MESA_DIR"] {
        if let Some(val) = std::env::var_os(var) {
            if val.is_empty() {
                continue;
            }
            let p = PathBuf::from(val);
            if p.join("eosDT_data").is_dir() {
                return Some(p);
            }
            let sub = p.join("data");
            if sub.join("eosDT_data").is_dir() {
                return Some(sub);
            }
        }
    }
    None
}

/// Loads or builds the full dense `2701 x 1001` `HELM` vertex grid (`FMHELM01`).
///
/// Reads immutable `helm_table_full.bin` from [`resolve_spyres_data_dir`]
/// when present. Otherwise parses upstream `MESA_DIR/data/eosDT_data` and
/// optionally caches the verified `FMCENV01` binary under
/// [`resolve_spyres_cache_dir`], never mutating `SPYRES_DATA_DIR`.
///
/// # Errors
/// Returns an actionable error when neither `helm_table_full.bin` in the
/// SPYRES data directory nor upstream `MESA_DIR/data/eosDT_data` is present,
/// or if any table/cache file is corrupt or truncated.
pub(crate) fn load_or_build_full_helm_vertices(
) -> Result<Vec<HelmVertex>, String> {
    let data_root = resolve_spyres_data_dir();
    let mesa_data = resolve_mesa_data_dir();
    let cache_root = resolve_spyres_cache_dir();
    load_or_build_helm_vertices_in(
        &data_root,
        mesa_data.as_deref(),
        cache_root.as_deref(),
    )
}

#[doc(hidden)]
pub fn load_or_build_helm_vertices_in(
    data_root: &Path,
    mesa_data: Option<&Path>,
    cache_root: Option<&Path>,
) -> Result<Vec<HelmVertex>, String> {
    let full_bin = data_root.join("helm_table_full.bin");
    if full_bin.is_file() {
        return read_helm_full_bin(&full_bin);
    }

    if let Some(mesa_data) = mesa_data {
        let eosdt_dir = mesa_data.join("eosDT_data");
        let mesa_cache = eosdt_dir.join("cache").join("helm_table.bin");
        let ascii_dat = eosdt_dir.join("helm_table.dat");
        let (src_path, use_fortran_cache) = if mesa_cache.is_file() {
            (mesa_cache, true)
        } else if ascii_dat.is_file() {
            (ascii_dat, false)
        } else {
            return Err(format!("missing {}", ascii_dat.display()));
        };
        let src_sha = compute_sha256_file(&src_path).map_err(|e| {
            format!("failed to hash HELM source {}: {e}", src_path.display())
        })?;
        if let Some(cache_root) = cache_root {
            let helm_cache = cache_root
                .join("helm")
                .join(format!("helm_table_full.{}.bin", &src_sha[..16]));
            if helm_cache.is_file() {
                let label = helm_cache.display().to_string();
                let payload = read_verified_cache(
                    &helm_cache,
                    HELM_CACHE_BUILDER_VERSION,
                    HELM_FULL_BIN_MAGIC,
                    &src_sha,
                )?;
                return decode_helm_full_bytes(&payload, &label);
            }
            let vertices =
                parse_helm_source(&src_path, &eosdt_dir, use_fortran_cache)?;
            let payload = encode_helm_full_bytes(&vertices)?;
            write_verified_cache_atomic(
                &helm_cache,
                HELM_CACHE_BUILDER_VERSION,
                HELM_FULL_BIN_MAGIC,
                &src_sha,
                &payload,
            )?;
            return Ok(vertices);
        }
        return parse_helm_source(&src_path, &eosdt_dir, use_fortran_cache);
    }

    Err(format!(
        "SPYRES Helmholtz EOS table not found at {}. \
         Run 'spyres data fetch' (or set SPYRES_DATA_DIR) to download \
         the verified data-v1 physics table bundle.",
        full_bin.display()
    ))
}

fn parse_helm_source(
    src_path: &Path,
    eosdt_dir: &Path,
    use_fortran_cache: bool,
) -> Result<Vec<HelmVertex>, String> {
    let vertices = if use_fortran_cache {
        read_mesa_helm_cache_bin(src_path).map_err(|e| {
            format!("failed to load HELM data from {}: {e}", src_path.display())
        })?
    } else {
        let file = std::fs::File::open(src_path).map_err(|e| {
            format!("failed to open {}: {e}", src_path.display())
        })?;
        parse_helm_ascii_reader(BufReader::with_capacity(1024 * 1024, file))
            .map_err(|e| {
                format!(
                    "failed to load HELM data from {}: {e}",
                    eosdt_dir.display()
                )
            })?
    };
    validate_helm_vertices(&vertices, &src_path.display().to_string())?;
    Ok(vertices)
}

fn validate_helm_vertices(
    vertices: &[HelmVertex],
    label: &str,
) -> Result<(), String> {
    let expected = HELM_IMAX * HELM_JMAX;
    if vertices.len() != expected {
        return Err(format!(
            "{label}: expected {expected} HELM vertices, got {}",
            vertices.len()
        ));
    }
    Ok(())
}

#[inline]
fn decode_vertex(bytes: &[u8]) -> HelmVertex {
    let f64_at = |k: usize| -> f64 {
        let s = k * 8;
        f64::from_le_bytes(bytes[s..s + 8].try_into().unwrap_or([0; 8]))
    };
    HelmVertex {
        f: std::array::from_fn(f64_at),
        dpdf: std::array::from_fn(|k| f64_at(9 + k)),
        ef: std::array::from_fn(|k| f64_at(13 + k)),
        xf: std::array::from_fn(|k| f64_at(17 + k)),
    }
}

#[inline]
fn encode_vertex(v: &HelmVertex, out: &mut [u8; BYTES_PER_VERTEX]) {
    for (k, &val) in v.f.iter().enumerate() {
        out[k * 8..(k + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }
    for (k, &val) in v.dpdf.iter().enumerate() {
        let idx = 9 + k;
        out[idx * 8..(idx + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }
    for (k, &val) in v.ef.iter().enumerate() {
        let idx = 13 + k;
        out[idx * 8..(idx + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }
    for (k, &val) in v.xf.iter().enumerate() {
        let idx = 17 + k;
        out[idx * 8..(idx + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }
}

/// Decodes a full `FMHELM01` payload buffer with exact length and finiteness checks.
pub fn decode_helm_full_bytes(
    bytes: &[u8],
    label: &str,
) -> Result<Vec<HelmVertex>, String> {
    if bytes.len() < 16 || &bytes[0..8] != HELM_FULL_BIN_MAGIC {
        return Err(format!("{label}: invalid FMHELM01 magic header"));
    }
    let imax_bytes: [u8; 4] = bytes[8..12]
        .try_into()
        .map_err(|_| format!("{label}: short HELM imax slice"))?;
    let jmax_bytes: [u8; 4] = bytes[12..16]
        .try_into()
        .map_err(|_| format!("{label}: short HELM jmax slice"))?;
    let imax = u32::from_le_bytes(imax_bytes) as usize;
    let jmax = u32::from_le_bytes(jmax_bytes) as usize;
    if imax != HELM_IMAX || jmax != HELM_JMAX {
        return Err(format!(
            "{label}: unexpected HELM dimensions ({imax}, {jmax})"
        ));
    }
    let n_total = imax * jmax;
    let expected_len = 16 + n_total * BYTES_PER_VERTEX;
    if bytes.len() != expected_len {
        return Err(format!(
            "{label}: FMHELM01 size mismatch: expected {expected_len} bytes, got {}",
            bytes.len()
        ));
    }
    let vertices: Vec<HelmVertex> = bytes[16..]
        .as_chunks::<BYTES_PER_VERTEX>()
        .0
        .iter()
        .map(|chunk| decode_vertex(chunk))
        .collect();
    validate_helm_vertices(&vertices, label)?;
    Ok(vertices)
}

/// Encodes a full `HELM` vertex grid into `FMHELM01` payload bytes.
pub fn encode_helm_full_bytes(
    vertices: &[HelmVertex],
) -> Result<Vec<u8>, String> {
    validate_helm_vertices(vertices, "encode_helm_full_bytes")?;
    let mut out = Vec::with_capacity(16 + vertices.len() * BYTES_PER_VERTEX);
    out.extend_from_slice(HELM_FULL_BIN_MAGIC);
    out.extend_from_slice(&(HELM_IMAX as u32).to_le_bytes());
    out.extend_from_slice(&(HELM_JMAX as u32).to_le_bytes());
    let mut v_bytes = [0u8; BYTES_PER_VERTEX];
    for v in vertices {
        encode_vertex(v, &mut v_bytes);
        out.extend_from_slice(&v_bytes);
    }
    Ok(out)
}

/// Reads the raw binary cache `helm_table_full.bin` (`FMHELM01` format).
pub fn read_helm_full_bin(path: &Path) -> Result<Vec<HelmVertex>, String> {
    let label = path.display().to_string();
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read {label}: {e}"))?;
    decode_helm_full_bytes(&bytes, &label)
}

/// Atomically promotes a temporary cache file to its final location, falling
/// back to copy-and-remove across filesystems while propagating any error.
pub(crate) fn move_cache_file(src: &Path, dst: &Path) -> Result<(), String> {
    if src == dst {
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            format!("failed creating cache dir {}: {e}", parent.display())
        })?;
    }
    if let Err(rename_err) = std::fs::rename(src, dst) {
        std::fs::copy(src, dst).map_err(|copy_err| {
            format!(
                "failed moving cache {} -> {}: rename ({rename_err}); copy ({copy_err})",
                src.display(),
                dst.display()
            )
        })?;
        std::fs::remove_file(src).map_err(|rm_err| {
            format!("failed removing temp cache {}: {rm_err}", src.display())
        })?;
    }
    Ok(())
}

enum HelmCacheOutcome {
    Vertices(Vec<HelmVertex>),
    NotFound,
    DimMismatch(usize, usize),
}

fn read_mesa_helm_cache_bin_inner(
    path: &Path,
) -> Result<HelmCacheOutcome, String> {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(HelmCacheOutcome::NotFound);
        }
        Err(e) => return Err(e.to_string()),
    };
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hdr = [0u8; 24];
    reader.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    let imax =
        i32::from_le_bytes(hdr[4..8].try_into().unwrap_or([0; 4])) as usize;
    let jmax =
        i32::from_le_bytes(hdr[16..20].try_into().unwrap_or([0; 4])) as usize;
    if imax != HELM_IMAX || jmax != HELM_JMAX {
        return Ok(HelmCacheOutcome::DimMismatch(imax, jmax));
    }
    let n_total = imax * jmax;
    let expected_rec_bytes = (n_total * 8) as u32;
    let mut vertices = vec![HelmVertex::default(); n_total];
    let mut marker = [0u8; 4];
    let mut f_buf = [0u8; 8];

    for col in 0..FLOATS_PER_VERTEX {
        reader.read_exact(&mut marker).map_err(|e| e.to_string())?;
        let rec_len = u32::from_le_bytes(marker);
        if rec_len != expected_rec_bytes {
            return Err(format!("bad Fortran record length {rec_len}"));
        }
        for v in &mut vertices {
            reader.read_exact(&mut f_buf).map_err(|e| e.to_string())?;
            let val = f64::from_le_bytes(f_buf);
            if col < 9 {
                v.f[col] = val;
            } else if col < 13 {
                v.dpdf[col - 9] = val;
            } else if col < 17 {
                v.ef[col - 13] = val;
            } else {
                v.xf[col - 17] = val;
            }
        }
        reader.read_exact(&mut marker).map_err(|e| e.to_string())?;
    }
    Ok(HelmCacheOutcome::Vertices(vertices))
}

/// Reads upstream MESA's unformatted Fortran binary cache (`eosDT_data/cache/helm_table.bin`).
pub fn read_mesa_helm_cache_bin(
    path: &Path,
) -> Result<Vec<HelmVertex>, String> {
    match read_mesa_helm_cache_bin_inner(path)? {
        HelmCacheOutcome::Vertices(v) => Ok(v),
        HelmCacheOutcome::NotFound => {
            Err(format!("{}: file not found", path.display()))
        }
        HelmCacheOutcome::DimMismatch(imax, jmax) => Err(format!(
            "unexpected MESA helm_table.bin dims ({imax}, {jmax})"
        )),
    }
}

#[inline]
fn vertex_col(v: &HelmVertex, col: usize) -> f64 {
    if col < 9 {
        v.f[col]
    } else if col < 13 {
        v.dpdf[col - 9]
    } else if col < 17 {
        v.ef[col - 13]
    } else {
        v.xf[col - 17]
    }
}

/// Writes MESA's unformatted Fortran sequential binary cache
/// (`eos/private/helm_alloc.f90:358-394`) to `path`.
pub fn write_mesa_helm_cache_bin(
    path: &Path,
    vertices: &[HelmVertex],
) -> Result<(), String> {
    validate_helm_vertices(vertices, "write_mesa_helm_cache_bin")?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, file);
    let rec_i32 =
        |w: &mut BufWriter<std::fs::File>, val: i32| -> Result<(), String> {
            let len = 4_u32.to_le_bytes();
            w.write_all(&len).map_err(|e| e.to_string())?;
            w.write_all(&val.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&len).map_err(|e| e.to_string())?;
            Ok(())
        };
    rec_i32(&mut writer, HELM_IMAX as i32)?;
    rec_i32(&mut writer, HELM_JMAX as i32)?;

    let rec_len = ((HELM_IMAX * HELM_JMAX * 8) as u32).to_le_bytes();
    for col in 0..FLOATS_PER_VERTEX {
        writer.write_all(&rec_len).map_err(|e| e.to_string())?;
        for v in vertices {
            writer
                .write_all(&vertex_col(v, col).to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        writer.write_all(&rec_len).map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())
}

/// Loads `helm_table` matching `read_helm_table`
/// (`eos/private/helm_alloc.f90:145-400`): checks `cache_dir/helm_table.bin`
/// first when `use_cache` is true, falls back to `data_dir/helm_table.dat`,
/// optionally writes the Fortran binary cache atomically through
/// `temp_cache_dir/helm_table.bin`, and runs [`HelmTable::setup_td_deltas`].
pub fn read_helm_table(
    data_dir: &Path,
    cache_dir: Option<&Path>,
    temp_cache_dir: Option<&Path>,
    use_cache: bool,
) -> Result<HelmTable, String> {
    if use_cache {
        if let Some(cdir) = cache_dir {
            let cache_path = cdir.join("helm_table.bin");
            match read_mesa_helm_cache_bin_inner(&cache_path) {
                Ok(HelmCacheOutcome::Vertices(vertices)) => {
                    return Ok(HelmTable::with_dense_vertices(vertices));
                }
                Ok(
                    HelmCacheOutcome::NotFound
                    | HelmCacheOutcome::DimMismatch(..),
                ) => {}
                Err(e) => {
                    return Err(format!(
                        "failed to read HELM cache {}: {e}",
                        cache_path.display()
                    ));
                }
            }
        }
    }

    let dat_path = data_dir.join("helm_table.dat");
    let file = std::fs::File::open(&dat_path)
        .map_err(|e| format!("failed to open {}: {e}", dat_path.display()))?;
    let vertices =
        parse_helm_ascii_reader(BufReader::with_capacity(1024 * 1024, file))?;
    validate_helm_vertices(&vertices, &dat_path.display().to_string())?;

    if use_cache {
        if let Some(cdir) = cache_dir {
            let final_cache = cdir.join("helm_table.bin");
            let write_target = temp_cache_dir.map_or_else(
                || final_cache.clone(),
                |tdir| tdir.join("helm_table.bin"),
            );
            write_mesa_helm_cache_bin(&write_target, &vertices)?;
            move_cache_file(&write_target, &final_cache)?;
        }
    }

    Ok(HelmTable::with_dense_vertices(vertices))
}

/// Parses `helm_table.dat` (`10,814,804` lines) into the full `2701 x 1001` vertex grid.
pub fn parse_helm_ascii_reader<R: BufRead>(
    mut reader: R,
) -> Result<Vec<HelmVertex>, String> {
    let n_total = HELM_IMAX * HELM_JMAX;
    let mut dense = vec![HelmVertex::default(); n_total];
    let mut line = String::with_capacity(256);

    let mut read_row = |expected_cols: usize,
                        out: &mut [f64]|
     -> Result<(), String> {
        loop {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("unexpected EOF in helm_table.dat".to_string());
            }
            if !line.trim().is_empty() {
                break;
            }
        }
        let mut iter = line.split_whitespace();
        for slot in out.iter_mut().take(expected_cols) {
            let tok = iter.next().ok_or_else(|| {
                format!("expected {expected_cols} columns in helm_table.dat")
            })?;
            *slot = str_to_double(tok)
                .map_err(|e| format!("invalid float '{tok}': {e}"))?;
        }
        Ok(())
    };

    for v in &mut dense {
        read_row(9, &mut v.f)?;
    }
    for v in &mut dense {
        read_row(4, &mut v.dpdf)?;
    }
    for v in &mut dense {
        read_row(4, &mut v.ef)?;
    }
    for v in &mut dense {
        read_row(4, &mut v.xf)?;
    }
    Ok(dense)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_helm_vertex_preserves_non_finite_ieee_and_checks_length() {
        let mut v = HelmVertex::default();
        v.f[0] = f64::NAN;
        v.dpdf[2] = f64::INFINITY;
        v.ef[1] = f64::NEG_INFINITY;
        let mut buf = [0_u8; BYTES_PER_VERTEX];
        encode_vertex(&v, &mut buf);
        let round = decode_vertex(&buf);
        assert!(round.f[0].is_nan());
        assert_eq!(round.dpdf[2], f64::INFINITY);
        assert_eq!(round.ef[1], f64::NEG_INFINITY);

        let wrong_len = vec![v; 4];
        let err = validate_helm_vertices(&wrong_len, "test_helm")
            .expect_err("wrong vertex count must error");
        assert!(err.contains("expected"), "got: {err}");
    }

    #[test]
    fn test_write_and_read_mesa_helm_cache_bin_roundtrip() {
        let n_total = HELM_IMAX * HELM_JMAX;
        let mut verts = vec![HelmVertex::default(); n_total];
        verts[0].f = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        verts[0].dpdf = [10.0, 11.0, 12.0, 13.0];
        verts[0].ef = [14.0, 15.0, 16.0, 17.0];
        verts[0].xf = [18.0, 19.0, 20.0, 21.0];
        verts[n_total - 1].f[8] = -42.5;

        let dir = std::env::temp_dir()
            .join(format!("spyres_helm_cache_rt_{}", std::process::id()));
        let path = dir.join("helm_table.bin");
        write_mesa_helm_cache_bin(&path, &verts).expect("write cache bin");
        let loaded = read_mesa_helm_cache_bin(&path).expect("read cache bin");
        assert_eq!(loaded[0], verts[0]);
        assert_eq!(loaded[n_total - 1].f[8], -42.5);
        let tbl = HelmTable::with_dense_vertices(loaded);
        assert!(tbl.is_full_table());
        assert!(tbl.with_coulomb_corrections);

        // Corrupt existing helm_table.bin must error instead of falling back.
        std::fs::write(&path, b"corrupt_cache_payload").unwrap();
        let err = read_helm_table(&dir, Some(&dir), None, true)
            .expect_err("corrupt HELM cache must return Err");
        assert!(err.contains("failed to read HELM cache"), "got: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
