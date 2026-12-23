// SPDX-License-Identifier: GPL-3.0-or-later
//! Verbatim ports of the `eos/private/eosdt_load_tables.f90` loader/cache
//! helpers (`request_user_to_reinstall`, `check_for_error_in_eosDT_data`,
//! `load_single_eosDT_table_by_id::{do_read,read_one}`,
//! `Load1_eosDT_Table::failed`, and `Read_EoS_Cache`).

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use crate::eos_def_init::EosDefState;
use crate::tables_4d::spline::{
    EosDtTableKind, EosDtVertex, EosDtXzTable, NUM_EOS_TABLE_VALS,
};
use crate::tables_4d::table_set::EosDtTableSet;
use crate::types::EosError;

/// Emits upstream's install-data error when an eosDT table version mismatches
/// (`eos/private/eosdt_load_tables.f90:51-64`).
///
/// # Errors
/// Always returns [`EosError::TableIo`].
#[must_use]
pub fn request_user_to_reinstall() -> EosError {
    EosError::TableIo {
        context: "request_user_to_reinstall",
        detail: String::from(
            "NOTICE: you need to install a new version of the eos data. \
             Please update by removing the directory mesa/data/eosDT_data, \
             and rerunning the mesa ./install script.",
        ),
    }
}

/// Checks `ierr == 0`, returning upstream's missing/bad data error otherwise
/// (`eos/private/eosdt_load_tables.f90:67-83`).
///
/// # Errors
/// Returns [`EosError::TableIo`] when `ierr != 0`.
pub fn check_for_error_in_eosdt_data(
    ierr: i32,
    fname: &str,
) -> Result<(), EosError> {
    if ierr == 0 {
        return Ok(());
    }
    Err(EosError::TableIo {
        context: "check_for_error_in_eosDT_data",
        detail: format!(
            "load eos tables {fname}: FATAL ERROR: missing or bad eos data. \
             Please update by removing the directories mesa/data/eos*_data \
             and rerunning the mesa ./install script."
        ),
    })
}

/// Upstream `Load1_eosDT_Table::failed` guard helper
/// (`eos/private/eosdt_load_tables.f90:428-432`).
///
/// # Errors
/// Returns [`EosError::TableIo`] formatted as `'Load1_eosDT_Table failed: ...'`
/// when `info != 0`.
pub fn load1_eosdt_table_failed(info: i32, msg: &str) -> Result<(), EosError> {
    if info == 0 {
        return Ok(());
    }
    Err(EosError::TableIo {
        context: "Load1_eosDT_Table::failed",
        detail: format!(
            "Load1_eosDT_Table failed: {} (info={info})",
            msg.trim()
        ),
    })
}

/// Loads one 4D `(X, Z)` slice via [`EosDtTableSet::get_table`], mirroring
/// `load_single_eosDT_table_by_id::read_one`
/// (`eos/private/eosdt_load_tables.f90:126-151`).
///
/// # Errors
/// Propagates [`EosError`] from table resolution or decoding.
pub fn load_single_eosdt_read_one(
    tables: &EosDtTableSet,
    kind: EosDtTableKind,
    ix_1based: usize,
    iz_1based: usize,
) -> Result<Arc<EosDtXzTable>, EosError> {
    tables.get_table(kind, ix_1based, iz_1based)
}

/// Dispatches `do_read` for `load_single_eosDT_table_by_id` and sets the
/// corresponding loaded flag in `state` only on success
/// (`eos/private/eosdt_load_tables.f90:116-124`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if `(ix_1based, iz_1based)` is out of
/// bounds for `kind`, or propagates [`load_single_eosdt_read_one`] errors.
pub fn load_single_eosdt_do_read(
    state: &mut EosDefState,
    tables: &EosDtTableSet,
    kind: EosDtTableKind,
    ix_1based: usize,
    iz_1based: usize,
) -> Result<Arc<EosDtXzTable>, EosError> {
    let table = load_single_eosdt_read_one(tables, kind, ix_1based, iz_1based)?;
    let (nx, nz) = match kind {
        EosDtTableKind::FreeEos => (
            state.free_eos_xz_loaded.len(),
            state.free_eos_xz_loaded[0].len(),
        ),
        EosDtTableKind::OpalScvh => {
            (state.eosdt_xz_loaded.len(), state.eosdt_xz_loaded[0].len())
        }
    };
    if ix_1based == 0 || ix_1based > nx || iz_1based == 0 || iz_1based > nz {
        return Err(EosError::InvalidState {
            context: "load_single_eosDT_table_by_id::do_read",
            detail: format!(
                "index (ix={ix_1based}, iz={iz_1based}) out of range ({nx}, {nz})"
            ),
        });
    }
    match kind {
        EosDtTableKind::FreeEos => {
            state.free_eos_xz_loaded[ix_1based - 1][iz_1based - 1] = true;
        }
        EosDtTableKind::OpalScvh => {
            state.eosdt_xz_loaded[ix_1based - 1][iz_1based - 1] = true;
        }
    }
    Ok(table)
}

fn read_fortran_record<R: Read>(
    reader: &mut R,
    context: &'static str,
) -> Result<Vec<u8>, EosError> {
    let mut marker = [0u8; 4];
    reader
        .read_exact(&mut marker)
        .map_err(|e| EosError::TableIo {
            context,
            detail: e.to_string(),
        })?;
    let len = u32::from_le_bytes(marker) as usize;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(|e| EosError::TableIo {
        context,
        detail: e.to_string(),
    })?;
    let mut trail = [0u8; 4];
    reader
        .read_exact(&mut trail)
        .map_err(|e| EosError::TableIo {
            context,
            detail: e.to_string(),
        })?;
    if trail != marker {
        return Err(EosError::TableIo {
            context,
            detail: String::from("Fortran record length marker mismatch"),
        });
    }
    Ok(buf)
}

fn write_fortran_record<W: Write>(
    writer: &mut W,
    data: &[u8],
    context: &'static str,
) -> Result<(), EosError> {
    let len = u32::try_from(data.len()).map_err(|_| EosError::TableIo {
        context,
        detail: String::from("Fortran cache record exceeds 4 GiB"),
    })?;
    let marker = len.to_le_bytes();
    writer.write_all(&marker).map_err(|e| EosError::TableIo {
        context,
        detail: e.to_string(),
    })?;
    writer.write_all(data).map_err(|e| EosError::TableIo {
        context,
        detail: e.to_string(),
    })?;
    writer.write_all(&marker).map_err(|e| EosError::TableIo {
        context,
        detail: e.to_string(),
    })?;
    Ok(())
}

/// Writes an unformatted Fortran `.bin` `eosDT` cache file matching
/// [`read_eos_cache`] (`eos/private/eosdt_load_tables.f90:390-404`).
///
/// # Errors
/// Returns [`EosError::TableIo`] on file creation or write failure.
pub fn write_eos_cache(
    x_in: f64,
    z_in: f64,
    ep: &EosDtXzTable,
    vertices: &[EosDtVertex],
    cache_filename: &Path,
) -> Result<(), EosError> {
    const CTX: &str = "Write_EoS_Cache";
    let ngrid = ep.num_log_qs * ep.num_log_ts;
    if vertices.len() != ngrid {
        return Err(EosError::TableIo {
            context: CTX,
            detail: format!(
                "vertex count mismatch: expected {ngrid}, got {}",
                vertices.len()
            ),
        });
    }
    let mut hdr = Vec::with_capacity(76);
    hdr.extend_from_slice(&x_in.to_le_bytes());
    hdr.extend_from_slice(&z_in.to_le_bytes());
    hdr.extend_from_slice(&(ep.num_log_ts as i32).to_le_bytes());
    hdr.extend_from_slice(&ep.log_t_min.to_le_bytes());
    hdr.extend_from_slice(&ep.log_t_max.to_le_bytes());
    hdr.extend_from_slice(&ep.del_log_t.to_le_bytes());
    hdr.extend_from_slice(&(ep.num_log_qs as i32).to_le_bytes());
    hdr.extend_from_slice(&ep.log_q_min.to_le_bytes());
    hdr.extend_from_slice(&ep.log_q_max.to_le_bytes());
    hdr.extend_from_slice(&ep.del_log_q.to_le_bytes());
    hdr.extend_from_slice(&ep.version.to_le_bytes());

    let floats_per_cell = 4 * NUM_EOS_TABLE_VALS;
    let mut payload = vec![0_u8; ngrid * floats_per_cell * 8];
    for jt in 0..ep.num_log_ts {
        for iq in 0..ep.num_log_qs {
            let cell = iq * ep.num_log_ts + jt;
            let base = (jt * ep.num_log_qs + iq) * floats_per_cell;
            for v in 0..NUM_EOS_TABLE_VALS {
                for m in 0..4 {
                    let off = (base + v * 4 + m) * 8;
                    payload[off..off + 8].copy_from_slice(
                        &vertices[cell].coeffs[v * 4 + m].to_le_bytes(),
                    );
                }
            }
        }
    }

    let file = std::fs::File::create(cache_filename).map_err(|e| {
        EosError::TableIo {
            context: CTX,
            detail: format!("{}: {e}", cache_filename.display()),
        }
    })?;
    let mut writer = BufWriter::new(file);
    write_fortran_record(&mut writer, &hdr, CTX)?;
    write_fortran_record(&mut writer, &payload, CTX)?;
    writer.flush().map_err(|e| EosError::TableIo {
        context: CTX,
        detail: e.to_string(),
    })?;
    Ok(())
}

/// Reads an unformatted Fortran `.bin` `eosDT` cache file and verifies its
/// header metadata against `ep` within `tiny = 1e-10`
/// (`eos/private/eosdt_load_tables.f90:559-641`).
///
/// # Errors
/// Returns [`EosError::TableIo`] on open/read failure, header validation
/// mismatch, or truncated payload.
pub(crate) enum EosCacheRead {
    Hit(Vec<EosDtVertex>),
    Fallback(String),
}

pub(crate) fn try_read_eos_cache(
    x: f64,
    z: f64,
    ep: &EosDtXzTable,
    cache_filename: &Path,
) -> Result<EosCacheRead, EosError> {
    const TINY: f64 = 1.0e-10;
    const CTX: &str = "Read_EoS_Cache";

    let file = match std::fs::File::open(cache_filename) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(EosCacheRead::Fallback(format!(
                "{}: {e}",
                cache_filename.display()
            )));
        }
        Err(e) => {
            return Err(EosError::TableIo {
                context: CTX,
                detail: format!("{}: {e}", cache_filename.display()),
            });
        }
    };
    let mut reader = BufReader::with_capacity(512 * 1024, file);
    let hdr = read_fortran_record(&mut reader, CTX)?;
    if hdr.len() < 76 {
        return Err(EosError::TableIo {
            context: CTX,
            detail: format!("short cache header: {} bytes", hdr.len()),
        });
    }
    let f64_at = |off: usize| -> Result<f64, EosError> {
        let bytes: [u8; 8] =
            hdr[off..off + 8]
                .try_into()
                .map_err(|_| EosError::TableIo {
                    context: CTX,
                    detail: String::from("short cache header f64 slice"),
                })?;
        Ok(f64::from_le_bytes(bytes))
    };
    let i32_at = |off: usize| -> Result<i32, EosError> {
        let bytes: [u8; 4] =
            hdr[off..off + 4]
                .try_into()
                .map_err(|_| EosError::TableIo {
                    context: CTX,
                    detail: String::from("short cache header i32 slice"),
                })?;
        Ok(i32::from_le_bytes(bytes))
    };

    let x_in = f64_at(0)?;
    let z_in = f64_at(8)?;
    let num_log_ts_in = i32_at(16)? as usize;
    let log_t_min_in = f64_at(20)?;
    let log_t_max_in = f64_at(28)?;
    let del_log_t_in = f64_at(36)?;
    let num_log_qs_in = i32_at(44)? as usize;
    let log_q_min_in = f64_at(48)?;
    let log_q_max_in = f64_at(56)?;
    let del_log_q_in = f64_at(64)?;
    let version_in = i32_at(72)?;

    if ep.version != version_in {
        return Ok(EosCacheRead::Fallback(String::from(
            "read cache failed for version_in",
        )));
    }
    if ep.num_log_qs != num_log_qs_in {
        return Ok(EosCacheRead::Fallback(String::from(
            "read cache failed for ep% num_logQs",
        )));
    }
    if ep.num_log_ts != num_log_ts_in {
        return Ok(EosCacheRead::Fallback(String::from(
            "read cache failed for ep% num_logTs",
        )));
    }
    let mut bad_fields = Vec::new();
    if (x - x_in).abs() > TINY {
        bad_fields.push("X_in");
    }
    if (z - z_in).abs() > TINY {
        bad_fields.push("Z_in");
    }
    if (ep.log_t_min - log_t_min_in).abs() > TINY {
        bad_fields.push("eos_logT_min");
    }
    if (ep.log_t_max - log_t_max_in).abs() > TINY {
        bad_fields.push("eos_logT_max");
    }
    if (ep.del_log_t - del_log_t_in).abs() > TINY {
        bad_fields.push("eos_del_logT");
    }
    if (ep.log_q_min - log_q_min_in).abs() > TINY {
        bad_fields.push("eos_logQ_min");
    }
    if (ep.log_q_max - log_q_max_in).abs() > TINY {
        bad_fields.push("eos_logQ_max");
    }
    if (ep.del_log_q - del_log_q_in).abs() > TINY {
        bad_fields.push("eos_del_logQ");
    }
    if !bad_fields.is_empty() {
        return Ok(EosCacheRead::Fallback(format!(
            "read cache failed for {}",
            bad_fields.join(", ")
        )));
    }

    let payload = read_fortran_record(&mut reader, CTX)?;
    let ngrid = ep.num_log_qs * ep.num_log_ts;
    let floats_per_cell = 4 * NUM_EOS_TABLE_VALS;
    let expected_bytes = ngrid * floats_per_cell * 8;
    if payload.len() != expected_bytes {
        return Err(EosError::TableIo {
            context: CTX,
            detail: format!(
                "cache payload size mismatch: expected {expected_bytes}, got {}",
                payload.len()
            ),
        });
    }

    // Fortran layout: (4, nv, num_logQs, num_logTs).
    let mut vertices = vec![EosDtVertex::default(); ngrid];
    for jt in 0..ep.num_log_ts {
        for iq in 0..ep.num_log_qs {
            let cell = iq * ep.num_log_ts + jt;
            let base = (jt * ep.num_log_qs + iq) * floats_per_cell;
            for v in 0..NUM_EOS_TABLE_VALS {
                for m in 0..4 {
                    let fidx = base + v * 4 + m;
                    let off = fidx * 8;
                    let bytes: [u8; 8] = payload[off..off + 8]
                        .try_into()
                        .map_err(|_| EosError::TableIo {
                            context: CTX,
                            detail: String::from("short cache payload slice"),
                        })?;
                    vertices[cell].coeffs[v * 4 + m] =
                        f64::from_le_bytes(bytes);
                }
            }
        }
    }
    Ok(EosCacheRead::Hit(vertices))
}

/// Reads an unformatted Fortran `.bin` `eosDT` cache file (`eos/private/eosdt_load_tables.f90:559-641`)
/// matching `version`, `num_log_qs`, `num_log_ts`, `X`, `Z`, and axes within `tiny = 1e-10`.
pub fn read_eos_cache(
    x: f64,
    z: f64,
    ep: &EosDtXzTable,
    cache_filename: &Path,
) -> Result<Vec<EosDtVertex>, EosError> {
    match try_read_eos_cache(x, z, ep, cache_filename)? {
        EosCacheRead::Hit(vertices) => Ok(vertices),
        EosCacheRead::Fallback(detail) => Err(EosError::TableIo {
            context: "Read_EoS_Cache",
            detail,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        check_for_error_in_eosdt_data, load1_eosdt_table_failed,
        read_eos_cache, request_user_to_reinstall,
    };
    use crate::tables_4d::spline::EosDtXzTable;
    use std::io::Write as _;

    fn write_rec(buf: &mut Vec<u8>, data: &[u8]) {
        let len = (data.len() as u32).to_le_bytes();
        buf.extend_from_slice(&len);
        buf.extend_from_slice(data);
        buf.extend_from_slice(&len);
    }

    #[test]
    fn smoke_eosdt_load_helpers_and_cache() {
        let reinstall = request_user_to_reinstall();
        assert!(matches!(
            &reinstall,
            crate::EosError::TableIo { context, detail }
                if *context == "request_user_to_reinstall"
                    && detail.contains("install a new version of the eos data")
                    && detail.contains("mesa/data/eosDT_data")
        ));
        assert!(check_for_error_in_eosdt_data(0, "ok").is_ok());
        assert!(check_for_error_in_eosdt_data(-1, "missing.data").is_err());
        assert!(load1_eosdt_table_failed(0, "ok").is_ok());
        assert!(load1_eosdt_table_failed(3, "bad").is_err());

        let ep = EosDtXzTable {
            version: 51,
            x: 0.7,
            z: 0.02,
            num_log_ts: 1,
            log_t_min: 3.0,
            log_t_max: 3.0,
            del_log_t: 0.1,
            num_log_qs: 1,
            log_q_min: -5.0,
            log_q_max: -5.0,
            del_log_q: 0.1,
            dense: None,
        };
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&0.7_f64.to_le_bytes());
        hdr.extend_from_slice(&0.02_f64.to_le_bytes());
        hdr.extend_from_slice(&1_i32.to_le_bytes());
        hdr.extend_from_slice(&3.0_f64.to_le_bytes());
        hdr.extend_from_slice(&3.0_f64.to_le_bytes());
        hdr.extend_from_slice(&0.1_f64.to_le_bytes());
        hdr.extend_from_slice(&1_i32.to_le_bytes());
        hdr.extend_from_slice(&(-5.0_f64).to_le_bytes());
        hdr.extend_from_slice(&(-5.0_f64).to_le_bytes());
        hdr.extend_from_slice(&0.1_f64.to_le_bytes());
        hdr.extend_from_slice(&51_i32.to_le_bytes());

        let mut payload = vec![0u8; 4 * 16 * 8];
        payload[0..8].copy_from_slice(&1.25_f64.to_le_bytes());
        let mut raw = Vec::new();
        write_rec(&mut raw, &hdr);
        write_rec(&mut raw, &payload);

        let tmp = std::env::temp_dir().join("spyres_eos_cache_smoke.bin");
        let mut f = std::fs::File::create(&tmp).unwrap();
        f.write_all(&raw).unwrap();
        drop(f);
        let verts = read_eos_cache(0.7, 0.02, &ep, &tmp).unwrap();
        assert_eq!(verts.len(), 1);
        assert_eq!(verts[0].coeffs[0], 1.25);
        let _ = std::fs::remove_file(&tmp);
    }
}
