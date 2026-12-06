// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary slice encoders/decoders for `FMDT4D01` (`OPAL/SCVH`, `FreeEOS`),
//! `FMCMS001` (`CMS`), and upstream MESA `Read_EoS_Cache` Fortran `.bin`
//! caches (`eosdt_load_tables.f90`, infrastructure `FM*`).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use spyres_utils::cache_envelope::open_preverified_cache_streaming;
use spyres_utils::is_bad;

use crate::cms::table::CmsXTable;
use crate::tables_4d::spline::{
    validate_4d_grid_header, validate_dense_vertices, EosDtVertex,
    EosDtXzTable, NUM_EOS_TABLE_VALS,
};
use crate::types::EosError;

/// Magic header for cached `(logQ, logT)` slices (`OPAL/SCVH` and `FreeEOS`).
pub const DT_SLICE_BIN_MAGIC: &[u8; 8] = b"FMDT4D01";

/// Magic header for cached `(logT, logRho)` `CMS` slices.
pub const CMS_SLICE_BIN_MAGIC: &[u8; 8] = b"FMCMS001";

/// Builder version stamped into `FMCENV01` headers for 4D EOS slice caches.
pub const SLICE_CACHE_BUILDER_VERSION: u32 = 2;

const VERTEX_BYTES: usize = NUM_EOS_TABLE_VALS * 4 * 8;
const DT_SLICE_HEADER_BYTES: usize = 84;
const STREAMING_CHUNK_VERTICES: usize = 1024;

pub(super) fn map_cache_err(context: &'static str, detail: String) -> EosError {
    EosError::TableIo { context, detail }
}

fn header_f64(bytes: &[u8], off: usize, label: &str) -> Result<f64, String> {
    let slice: [u8; 8] = bytes
        .get(off..off + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("{label}: truncated f64 at byte {off}"))?;
    Ok(f64::from_le_bytes(slice))
}

fn header_i32(bytes: &[u8], off: usize, label: &str) -> Result<i32, String> {
    let slice: [u8; 4] = bytes
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("{label}: truncated i32 at byte {off}"))?;
    Ok(i32::from_le_bytes(slice))
}

fn header_u32(bytes: &[u8], off: usize, label: &str) -> Result<usize, String> {
    let slice: [u8; 4] = bytes
        .get(off..off + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("{label}: truncated u32 at byte {off}"))?;
    Ok(u32::from_le_bytes(slice) as usize)
}

#[inline]
fn decode_dt_vertex(bytes: &[u8; VERTEX_BYTES]) -> EosDtVertex {
    let coeffs = std::array::from_fn(|k| {
        let s = k * 8;
        let mut buf = [0_u8; 8];
        buf.copy_from_slice(&bytes[s..s + 8]);
        f64::from_le_bytes(buf)
    });
    EosDtVertex { coeffs }
}

#[inline]
fn encode_dt_vertex(v: &EosDtVertex, out: &mut [u8; VERTEX_BYTES]) {
    for (k, &val) in v.coeffs.iter().enumerate() {
        out[k * 8..(k + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }
}

fn parse_dt_slice_header(
    context: &'static str,
    header: &[u8],
    table_label: &str,
) -> Result<(EosDtXzTable, usize, usize), EosError> {
    let err = |msg: String| EosError::TableIo {
        context,
        detail: format!("{table_label}: {msg}"),
    };
    if header.len() < DT_SLICE_HEADER_BYTES
        || &header[0..8] != DT_SLICE_BIN_MAGIC
    {
        return Err(err(
            "invalid FMDT4D01 magic or truncated header".to_string()
        ));
    }
    let version = header_i32(header, 8, table_label).map_err(&err)?;
    let x = header_f64(header, 12, table_label).map_err(&err)?;
    let z = header_f64(header, 20, table_label).map_err(&err)?;
    let num_log_ts = header_u32(header, 28, table_label).map_err(&err)?;
    let log_t_min = header_f64(header, 32, table_label).map_err(&err)?;
    let log_t_max = header_f64(header, 40, table_label).map_err(&err)?;
    let del_log_t = header_f64(header, 48, table_label).map_err(&err)?;
    let num_log_qs = header_u32(header, 56, table_label).map_err(&err)?;
    let log_q_min = header_f64(header, 60, table_label).map_err(&err)?;
    let log_q_max = header_f64(header, 68, table_label).map_err(&err)?;
    let del_log_q = header_f64(header, 76, table_label).map_err(&err)?;

    for (label, val) in [
        ("x", x),
        ("z", z),
        ("log_t_min", log_t_min),
        ("log_t_max", log_t_max),
        ("del_log_t", del_log_t),
        ("log_q_min", log_q_min),
        ("log_q_max", log_q_max),
        ("del_log_q", del_log_q),
    ] {
        if is_bad(val) {
            return Err(err(format!(
                "non-finite FMDT4D01 header {label} ({val})"
            )));
        }
    }
    let ngrid = validate_4d_grid_header(
        context,
        table_label,
        x,
        z,
        num_log_qs,
        log_q_min,
        log_q_max,
        del_log_q,
        num_log_ts,
        log_t_min,
        log_t_max,
        del_log_t,
    )?;
    let expected_body = ngrid
        .checked_mul(VERTEX_BYTES)
        .ok_or_else(|| err("FMDT4D01 body byte size overflow".to_string()))?;

    let stub = EosDtXzTable {
        version,
        x,
        z,
        num_log_ts,
        log_t_min,
        log_t_max,
        del_log_t,
        num_log_qs,
        log_q_min,
        log_q_max,
        del_log_q,
        dense: None,
    };
    Ok((stub, ngrid, expected_body))
}

/// Streams a `FMDT4D01` payload from an opened, envelope-checked `BufReader`
/// directly into a single `Vec<EosDtVertex>` without buffering raw payload
/// bytes in RAM, optionally reusing an evicted slice buffer to avoid kernel
/// `mmap`/`munmap` page faults.
pub(super) fn decode_dt_slice_from_reader(
    context: &'static str,
    mut reader: BufReader<File>,
    payload_len: u64,
    label: &str,
    reuse_dense: Option<Vec<EosDtVertex>>,
    verify_dense: bool,
) -> Result<EosDtXzTable, EosError> {
    let err = |msg: String| EosError::TableIo {
        context,
        detail: format!("{label}: {msg}"),
    };
    let mut dt_hdr = [0_u8; DT_SLICE_HEADER_BYTES];
    reader
        .read_exact(&mut dt_hdr)
        .map_err(|e| err(format!("truncated FMDT4D01 header: {e}")))?;
    let (mut tbl, ngrid, expected_body) =
        parse_dt_slice_header(context, &dt_hdr, label)?;
    let expected_payload = u64::try_from(DT_SLICE_HEADER_BYTES + expected_body)
        .map_err(|_| err("FMDT4D01 payload byte size overflow".to_string()))?;
    if payload_len != expected_payload {
        return Err(err(format!(
            "FMDT4D01 payload length mismatch: expected {expected_payload} bytes, got {payload_len}"
        )));
    }

    let mut dense = match reuse_dense {
        Some(mut buf) => {
            buf.clear();
            if buf.capacity() < ngrid {
                buf.reserve(ngrid - buf.capacity());
            }
            buf
        }
        None => Vec::with_capacity(ngrid),
    };
    let mut chunk_buf = vec![0_u8; STREAMING_CHUNK_VERTICES * VERTEX_BYTES];
    let mut remaining = ngrid;
    while remaining > 0 {
        let count = remaining.min(STREAMING_CHUNK_VERTICES);
        let chunk = &mut chunk_buf[..count * VERTEX_BYTES];
        reader
            .read_exact(chunk)
            .map_err(|e| err(format!("truncated FMDT4D01 body: {e}")))?;
        let (verts, _) = chunk.as_chunks::<VERTEX_BYTES>();
        for raw_v in verts {
            dense.push(decode_dt_vertex(raw_v));
        }
        remaining -= count;
    }

    let mut trailing = [0_u8; 1];
    if reader
        .read(&mut trailing)
        .map_err(|e| err(format!("trailing byte check failed: {e}")))?
        != 0
    {
        return Err(err("unexpected trailing bytes in cache file".to_string()));
    }

    if verify_dense {
        validate_dense_vertices(
            context,
            label,
            tbl.num_log_qs,
            tbl.num_log_ts,
            &dense,
        )?;
    }
    tbl.dense = Some(dense);
    Ok(tbl)
}

/// Reloads a previously SHA-256-verified `FMCENV01`/`FMDT4D01` cache file
/// directly into a single `Vec<EosDtVertex>` without buffering the raw bytes
/// or re-hashing the `.raw` source on eviction reload.
pub(crate) fn reload_verified_dt_slice_streaming_with_buf(
    cache_file: &Path,
    reuse_dense: Option<Vec<EosDtVertex>>,
) -> Result<EosDtXzTable, EosError> {
    let label = cache_file.display().to_string();
    let (reader, payload_len) = open_preverified_cache_streaming(
        cache_file,
        SLICE_CACHE_BUILDER_VERSION,
        DT_SLICE_BIN_MAGIC,
    )
    .map_err(|detail| {
        map_cache_err("reload_verified_dt_slice_streaming", detail)
    })?;
    decode_dt_slice_from_reader(
        "reload_verified_dt_slice_streaming",
        reader,
        payload_len,
        &label,
        reuse_dense,
        false,
    )
}

/// Encodes an [`EosDtXzTable`] as a `FMDT4D01` payload buffer.
pub fn encode_dt_slice_bytes(tbl: &EosDtXzTable) -> Result<Vec<u8>, String> {
    let dense = tbl.dense.as_ref().ok_or("missing dense vertices")?;
    let mut out = Vec::with_capacity(84 + dense.len() * VERTEX_BYTES);
    out.extend_from_slice(DT_SLICE_BIN_MAGIC);
    out.extend_from_slice(&tbl.version.to_le_bytes());
    out.extend_from_slice(&tbl.x.to_le_bytes());
    out.extend_from_slice(&tbl.z.to_le_bytes());
    out.extend_from_slice(&(tbl.num_log_ts as u32).to_le_bytes());
    out.extend_from_slice(&tbl.log_t_min.to_le_bytes());
    out.extend_from_slice(&tbl.log_t_max.to_le_bytes());
    out.extend_from_slice(&tbl.del_log_t.to_le_bytes());
    out.extend_from_slice(&(tbl.num_log_qs as u32).to_le_bytes());
    out.extend_from_slice(&tbl.log_q_min.to_le_bytes());
    out.extend_from_slice(&tbl.log_q_max.to_le_bytes());
    out.extend_from_slice(&tbl.del_log_q.to_le_bytes());
    let mut vbuf = [0u8; VERTEX_BYTES];
    for v in dense {
        encode_dt_vertex(v, &mut vbuf);
        out.extend_from_slice(&vbuf);
    }
    Ok(out)
}

/// Reads upstream MESA's unformatted Fortran cache (`Read_EoS_Cache` in `eosdt_load_tables.f90`).
pub(crate) fn read_mesa_eosdt_cache_bin(
    path: &Path,
) -> Result<EosDtXzTable, EosError> {
    let table_label = path.display().to_string();
    let err = |msg: String| EosError::TableIo {
        context: "read_mesa_eosdt_cache_bin",
        detail: format!("{table_label}: {msg}"),
    };
    let file = std::fs::File::open(path).map_err(|e| err(e.to_string()))?;
    let mut reader = BufReader::with_capacity(512 * 1024, file);
    let mut r1_hdr = [0u8; 84];
    reader
        .read_exact(&mut r1_hdr)
        .map_err(|e| err(e.to_string()))?;
    let r1_len = header_i32(&r1_hdr, 0, &table_label).map_err(&err)? as u32;
    let r1_tail = header_i32(&r1_hdr, 80, &table_label).map_err(&err)? as u32;
    if r1_len != 76 || r1_tail != 76 {
        return Err(err(format!("unexpected MESA header record len {r1_len}")));
    }
    let x = header_f64(&r1_hdr, 4, &table_label).map_err(&err)?;
    let z = header_f64(&r1_hdr, 12, &table_label).map_err(&err)?;
    let num_log_ts_i = header_i32(&r1_hdr, 20, &table_label).map_err(&err)?;
    let log_t_min = header_f64(&r1_hdr, 24, &table_label).map_err(&err)?;
    let log_t_max = header_f64(&r1_hdr, 32, &table_label).map_err(&err)?;
    let del_log_t = header_f64(&r1_hdr, 40, &table_label).map_err(&err)?;
    let num_log_qs_i = header_i32(&r1_hdr, 48, &table_label).map_err(&err)?;
    let log_q_min = header_f64(&r1_hdr, 52, &table_label).map_err(&err)?;
    let log_q_max = header_f64(&r1_hdr, 60, &table_label).map_err(&err)?;
    let del_log_q = header_f64(&r1_hdr, 68, &table_label).map_err(&err)?;
    let version = header_i32(&r1_hdr, 76, &table_label).map_err(&err)?;

    let num_log_ts = usize::try_from(num_log_ts_i)
        .map_err(|_| err(format!("negative num_log_ts={num_log_ts_i}")))?;
    let num_log_qs = usize::try_from(num_log_qs_i)
        .map_err(|_| err(format!("negative num_log_qs={num_log_qs_i}")))?;
    for (label, val) in [
        ("x", x),
        ("z", z),
        ("log_t_min", log_t_min),
        ("log_t_max", log_t_max),
        ("del_log_t", del_log_t),
        ("log_q_min", log_q_min),
        ("log_q_max", log_q_max),
        ("del_log_q", del_log_q),
    ] {
        if is_bad(val) {
            return Err(err(format!(
                "non-finite FMDT4D01 header {label} ({val})"
            )));
        }
    }
    let ngrid = validate_4d_grid_header(
        "read_mesa_eosdt_cache_bin",
        &table_label,
        x,
        z,
        num_log_qs,
        log_q_min,
        log_q_max,
        del_log_q,
        num_log_ts,
        log_t_min,
        log_t_max,
        del_log_t,
    )?;

    let mut r2_marker = [0u8; 4];
    reader
        .read_exact(&mut r2_marker)
        .map_err(|e| err(e.to_string()))?;
    let r2_len = u32::from_le_bytes(r2_marker) as usize;
    let nv_mesa = 26usize;
    let expected_r2 = 4usize
        .checked_mul(nv_mesa)
        .and_then(|v| v.checked_mul(ngrid))
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| err("MESA cache record size overflow".to_string()))?;
    if r2_len != expected_r2 {
        return Err(err(format!("unexpected MESA tbl1 record len {r2_len}")));
    }

    let mut dense = vec![EosDtVertex::default(); ngrid];
    let mut cell_buf = [0u8; 4 * 26 * 8];
    for jt in 0..num_log_ts {
        for iq in 0..num_log_qs {
            reader
                .read_exact(&mut cell_buf)
                .map_err(|e| err(e.to_string()))?;
            let dst = &mut dense[iq * num_log_ts + jt].coeffs;
            for (k, slot) in dst.iter_mut().enumerate() {
                let s = k * 8;
                let mut fb = [0_u8; 8];
                fb.copy_from_slice(&cell_buf[s..s + 8]);
                let val = f64::from_le_bytes(fb);
                if is_bad(val) {
                    return Err(err(format!(
                        "non-finite spline entry ({val}) at cell=({iq}, {jt}) slot={k}"
                    )));
                }
                *slot = val;
            }
        }
    }
    Ok(EosDtXzTable {
        version,
        x,
        z,
        num_log_ts,
        log_t_min,
        log_t_max,
        del_log_t,
        num_log_qs,
        log_q_min,
        log_q_max,
        del_log_q,
        dense: Some(dense),
    })
}

/// Decodes a validated `FMCMS001` payload buffer into a [`CmsXTable`].
pub(crate) fn decode_cms_slice_bytes(
    bytes: &[u8],
    table_label: &str,
) -> Result<CmsXTable, EosError> {
    let err = |msg: String| EosError::TableIo {
        context: "decode_cms_slice_bytes",
        detail: format!("{table_label}: {msg}"),
    };
    if bytes.len() < 76 || &bytes[0..8] != CMS_SLICE_BIN_MAGIC {
        return Err(err(
            "invalid FMCMS001 magic or truncated header".to_string()
        ));
    }
    let version = header_i32(bytes, 8, table_label).map_err(&err)?;
    let x = header_f64(bytes, 12, table_label).map_err(&err)?;
    let num_log_ts = header_u32(bytes, 20, table_label).map_err(&err)?;
    let log_t_min = header_f64(bytes, 24, table_label).map_err(&err)?;
    let log_t_max = header_f64(bytes, 32, table_label).map_err(&err)?;
    let delta_log_t = header_f64(bytes, 40, table_label).map_err(&err)?;
    let num_log_rhos = header_u32(bytes, 48, table_label).map_err(&err)?;
    let log_rho_min = header_f64(bytes, 52, table_label).map_err(&err)?;
    let log_rho_max = header_f64(bytes, 60, table_label).map_err(&err)?;
    let delta_log_rho = header_f64(bytes, 68, table_label).map_err(&err)?;

    let ngrid = validate_4d_grid_header(
        "decode_cms_slice_bytes",
        table_label,
        x,
        0.0,
        num_log_ts,
        log_t_min,
        log_t_max,
        delta_log_t,
        num_log_rhos,
        log_rho_min,
        log_rho_max,
        delta_log_rho,
    )?;
    let expected_body = ngrid
        .checked_mul(VERTEX_BYTES)
        .ok_or_else(|| err("FMCMS001 body byte size overflow".to_string()))?;
    let body = &bytes[76..];
    if body.len() != expected_body {
        return Err(err(format!(
            "FMCMS001 body size mismatch: expected {expected_body} bytes, got {}",
            body.len()
        )));
    }
    let dense: Vec<EosDtVertex> = body
        .as_chunks::<VERTEX_BYTES>()
        .0
        .iter()
        .map(decode_dt_vertex)
        .collect();
    // Upstream `eoscms_eval.f90:685-697` does not apply `Check_XEoS_Interpolation_Data`
    // to CMS splines, so `FMCMS001` caches preserve non-finite payload entries (`#1195`).
    Ok(CmsXTable {
        version,
        x,
        num_log_ts,
        log_t_min,
        log_t_max,
        delta_log_t,
        num_log_rhos,
        log_rho_min,
        log_rho_max,
        delta_log_rho,
        dense: Some(dense),
    })
}

/// Encodes a [`CmsXTable`] as a `FMCMS001` payload buffer.
pub fn encode_cms_slice_bytes(tbl: &CmsXTable) -> Result<Vec<u8>, String> {
    let dense = tbl.dense.as_ref().ok_or("missing dense CMS vertices")?;
    let mut out = Vec::with_capacity(76 + dense.len() * VERTEX_BYTES);
    out.extend_from_slice(CMS_SLICE_BIN_MAGIC);
    out.extend_from_slice(&tbl.version.to_le_bytes());
    out.extend_from_slice(&tbl.x.to_le_bytes());
    out.extend_from_slice(&(tbl.num_log_ts as u32).to_le_bytes());
    out.extend_from_slice(&tbl.log_t_min.to_le_bytes());
    out.extend_from_slice(&tbl.log_t_max.to_le_bytes());
    out.extend_from_slice(&tbl.delta_log_t.to_le_bytes());
    out.extend_from_slice(&(tbl.num_log_rhos as u32).to_le_bytes());
    out.extend_from_slice(&tbl.log_rho_min.to_le_bytes());
    out.extend_from_slice(&tbl.log_rho_max.to_le_bytes());
    out.extend_from_slice(&tbl.delta_log_rho.to_le_bytes());
    let mut vbuf = [0u8; VERTEX_BYTES];
    for v in dense {
        encode_dt_vertex(v, &mut vbuf);
        out.extend_from_slice(&vbuf);
    }
    Ok(out)
}
