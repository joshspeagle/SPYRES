// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA unformatted table-cache writers matching `kap/private/load_kap.f90`
//! and `kap/private/load_co_kap.f90`.
//!
//! Writes sequential unformatted Fortran records (`4`-byte signed LE byte
//! length markers framing each record payload) in exact MESA `26.4.1` field
//! and array layout (`kap(1:4, 1:num_logRs, 1:num_logTs)`).

use std::io::Write;

use crate::loader::{KapCoXTable, KapXTable};
use crate::op_mono::fortran_write;
use crate::types::KapError;

const SZ_PER_KAP_POINT: usize = 4;
const MAX_NUM_CO_TABLES: usize = 70;
const SHOW_ALLOCATIONS: bool = false;

fn push_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_fortran_record<W: Write>(
    out: &mut W,
    payload: &[u8],
) -> Result<(), KapError> {
    let len = i32::try_from(payload.len()).map_err(|_| {
        KapError::TableIo(format!(
            "Fortran sequential record length {} exceeds i32::MAX",
            payload.len()
        ))
    })?;
    let marker = len.to_le_bytes();
    let map_io = |e: std::io::Error| KapError::TableIo(e.to_string());
    out.write_all(&marker).map_err(map_io)?;
    out.write_all(payload).map_err(map_io)?;
    out.write_all(&marker).map_err(map_io)?;
    Ok(())
}

fn to_i32_len(len: usize, name: &str) -> Result<i32, KapError> {
    i32::try_from(len).map_err(|_| {
        KapError::TableIo(format!("{name} length {len} exceeds i32::MAX"))
    })
}

fn format_1pe26_16(x: f64) -> String {
    if !x.is_finite() {
        return format!("{x:>26}");
    }
    let val = if x == 0.0 { 0.0 } else { x };
    let sci = format!("{val:.16e}");
    if let Some((mant, exp)) = sci.split_once('e') {
        let e: i32 = exp.parse().unwrap_or(0);
        let sign = if e < 0 { '-' } else { '+' };
        let ea = e.unsigned_abs();
        if ea > 99 {
            format!("{mant}{sign}{ea:03}")
        } else {
            format!("{mant}E{sign}{ea:02}")
        }
    } else {
        sci
    }
}

/// Write a fixed-metal or low-$T$ `KapXTable` cache entry matching
/// `Write_Kap_X_Table_Cache` (`kap/private/load_kap.f90:677-712`).
///
/// `ix` is the 0-based index into `x_tables`. When `dbg_cache` is `false`
/// (the upstream default), writes five gfortran sequential unformatted
/// records matching `Read_Kap_X_Table`. When `dbg_cache` is `true`, writes the
/// plain-text debug header matching `load_kap.f90:682-691`.
///
/// # Errors
/// Returns [`KapError::MissingTable`] if `ix` is out of range (`#169`), or if
/// the table has no embedded raw/spline data, or [`KapError::TableIo`] on I/O
/// failure.
pub fn write_kap_x_table_cache<W: Write>(
    x_tables: &[KapXTable],
    ix: usize,
    out: &mut W,
    version: i32,
    dbg_cache: bool,
) -> Result<(), KapError> {
    let tbl = x_tables.get(ix).ok_or(KapError::MissingTable(
        "write_kap_x_table_cache: ix out of bounds (#169)",
    ))?;
    let (coeffs, ili_rs, ili_ts) = tbl.spline_data()?;
    let n_rs = tbl.log_rs.len();
    let n_ts = tbl.log_ts.len();
    if coeffs.len() != n_rs * n_ts {
        return Err(KapError::NumericalFailure(
            "write_kap_x_table_cache: spline buffer length mismatch",
        ));
    }
    let num_log_ts = to_i32_len(n_ts, "num_logTs")?;
    let num_log_rs = to_i32_len(n_rs, "num_logRs")?;

    if dbg_cache {
        println!(" write cache plain text");
        let map_io = |e: std::io::Error| KapError::TableIo(e.to_string());
        writeln!(
            out,
            "{}{}{}",
            fortran_write::int(version),
            fortran_write::int(num_log_ts),
            fortran_write::int(num_log_rs)
        )
        .map_err(map_io)?;
        writeln!(
            out,
            "{:>26}{:>26}{:>26}{:>26}{:>26}{:>26}",
            format_1pe26_16(tbl.x),
            format_1pe26_16(tbl.z),
            format_1pe26_16(tbl.log_r_min),
            format_1pe26_16(tbl.log_r_max),
            format_1pe26_16(tbl.log_t_min),
            format_1pe26_16(tbl.log_t_max),
        )
        .map_err(map_io)?;
        return Ok(());
    }

    let mut rec = Vec::with_capacity(SZ_PER_KAP_POINT * n_rs * n_ts * 8);

    // Record 1: version, num_logTs, num_logRs
    push_i32(&mut rec, version);
    push_i32(&mut rec, num_log_ts);
    push_i32(&mut rec, num_log_rs);
    write_fortran_record(out, &rec)?;

    // Record 2: X, Z, logR_min, logR_max, logT_min, logT_max
    rec.clear();
    push_f64(&mut rec, tbl.x);
    push_f64(&mut rec, tbl.z);
    push_f64(&mut rec, tbl.log_r_min);
    push_f64(&mut rec, tbl.log_r_max);
    push_f64(&mut rec, tbl.log_t_min);
    push_f64(&mut rec, tbl.log_t_max);
    write_fortran_record(out, &rec)?;

    // Record 3: ili_logRs, ili_logTs
    rec.clear();
    push_i32(&mut rec, i32::from(*ili_rs));
    push_i32(&mut rec, i32::from(*ili_ts));
    write_fortran_record(out, &rec)?;

    // Record 4: logRs(:), logTs(:)
    rec.clear();
    for &r in &tbl.log_rs {
        push_f64(&mut rec, r);
    }
    for &t in &tbl.log_ts {
        push_f64(&mut rec, t);
    }
    write_fortran_record(out, &rec)?;

    // Record 5: kap1(:) in Fortran `(1..=4, 1..=num_logRs, 1..=num_logTs)` order
    rec.clear();
    for jt in 0..n_ts {
        for ir in 0..n_rs {
            for &c in &coeffs[ir * n_ts + jt] {
                push_f64(&mut rec, c);
            }
        }
    }
    write_fortran_record(out, &rec)?;
    Ok(())
}

/// Write a Type-2 C/O-enhanced `KapCoXTable` cache entry matching
/// `Write_Kap_CO_X_Table_Cache` (`kap/private/load_co_kap.f90:809-861`).
///
/// `ix` is the 0-based index into `x_tables`. Writes sequential unformatted
/// Fortran records matching `Read_Kap_CO_X_Table`.
///
/// # Errors
/// Returns [`KapError::MissingTable`] if `ix` or `num_log_rs`/`num_log_ts`
/// are invalid or spline buffers are absent, or [`KapError::TableIo`] on I/O
/// failure.
pub fn write_kap_co_x_table_cache<W: Write>(
    x_tables: &[KapCoXTable],
    ix: usize,
    out: &mut W,
    num_log_rs: usize,
    num_log_ts: usize,
    version: i32,
) -> Result<(), KapError> {
    let tbl = x_tables.get(ix).ok_or(KapError::MissingTable(
        "write_kap_co_x_table_cache: ix out of bounds (#169)",
    ))?;
    if !tbl.present
        || num_log_rs > tbl.log_rs.len()
        || num_log_ts > tbl.log_ts.len()
        || tbl.num_co_tables > tbl.co_tables.len()
    {
        return Err(KapError::MissingTable(
            "write_kap_co_x_table_cache: table dimensions or slices missing (#169)",
        ));
    }
    let kap_len = SZ_PER_KAP_POINT * num_log_rs * num_log_ts;
    if SHOW_ALLOCATIONS {
        println!(
            " {}{}",
            fortran_write::a55("Write_Kap_CO_X_Table_Cache"),
            fortran_write::int(to_i32_len(kap_len, "kap_table")?)
        );
    }

    let num_tables = tbl.num_co_tables;
    let (ili_rs, ili_ts) = if let Some(first) = tbl.co_tables.first() {
        let (_, ir, it) = first.spline_data(
            &tbl.log_rs[..num_log_rs],
            &tbl.log_ts[..num_log_ts],
        )?;
        (*ir, *it)
    } else {
        (false, false)
    };

    let mut rec = Vec::with_capacity(kap_len * 8);

    // Record 1: version
    push_i32(&mut rec, version);
    write_fortran_record(out, &rec)?;

    // Record 2: X, Z, logR_min, logR_max, num_logRs, ili_logRs, logT_min, logT_max, num_logTs, ili_logTs
    rec.clear();
    push_f64(&mut rec, tbl.x);
    push_f64(&mut rec, tbl.z);
    push_f64(&mut rec, tbl.log_r_min);
    push_f64(&mut rec, tbl.log_r_max);
    push_i32(&mut rec, to_i32_len(num_log_rs, "num_logRs")?);
    push_i32(&mut rec, i32::from(ili_rs));
    push_f64(&mut rec, tbl.log_t_min);
    push_f64(&mut rec, tbl.log_t_max);
    push_i32(&mut rec, to_i32_len(num_log_ts, "num_logTs")?);
    push_i32(&mut rec, i32::from(ili_ts));
    write_fortran_record(out, &rec)?;

    // Record 3: num_tables, num_dXC_gt_dXO, CO_table_numbers(:,:), next_dXO_table(:), next_dXC_table(:)
    rec.clear();
    push_i32(&mut rec, to_i32_len(num_tables, "num_tables")?);
    push_i32(&mut rec, to_i32_len(tbl.num_dxc_gt_dxo, "num_dXC_gt_dXO")?);
    // Column-major Fortran layout for CO_table_numbers(1..=8, 1..=8)
    for j in 0..8 {
        for row in &tbl.co_table_numbers {
            push_i32(&mut rec, row[j]);
        }
    }
    for i in 0..MAX_NUM_CO_TABLES {
        push_i32(&mut rec, tbl.next_dxo_table.get(i).copied().unwrap_or(-1));
    }
    for i in 0..MAX_NUM_CO_TABLES {
        push_i32(&mut rec, tbl.next_dxc_table.get(i).copied().unwrap_or(-1));
    }
    write_fortran_record(out, &rec)?;

    // Record 4: logRs(1:num_logRs), logTs(1:num_logTs)
    rec.clear();
    for &r in &tbl.log_rs[..num_log_rs] {
        push_f64(&mut rec, r);
    }
    for &t in &tbl.log_ts[..num_log_ts] {
        push_f64(&mut rec, t);
    }
    write_fortran_record(out, &rec)?;

    // Per-subtable records (load_co_kap.f90:850-859)
    let mut kap_table = vec![0.0_f64; kap_len];
    for (n, sub) in tbl.co_tables[..num_tables].iter().enumerate() {
        let dxc = sub.dxc;
        let dxo = sub.dxo;
        let y = 1.0 - (tbl.x + tbl.z + dxc + dxo);
        let (coeffs, _, _) = sub.spline_data(
            &tbl.log_rs[..num_log_rs],
            &tbl.log_ts[..num_log_ts],
        )?;
        if coeffs.len() != num_log_rs * num_log_ts {
            return Err(KapError::NumericalFailure(
                "write_kap_co_x_table_cache: spline buffer length mismatch",
            ));
        }
        let mut flat_idx = 0_usize;
        for jt in 0..num_log_ts {
            for ir in 0..num_log_rs {
                for &c in &coeffs[ir * num_log_ts + jt] {
                    kap_table[flat_idx] = c;
                    flat_idx += 1;
                }
            }
        }
        let table_num = to_i32_len(n + 1, "table_num")?;
        rec.clear();
        push_i32(&mut rec, table_num);
        push_f64(&mut rec, tbl.x);
        push_f64(&mut rec, y);
        push_f64(&mut rec, tbl.z);
        push_f64(&mut rec, dxc);
        push_f64(&mut rec, dxo);
        write_fortran_record(out, &rec)?;

        rec.clear();
        for &val in &kap_table {
            push_f64(&mut rec, val);
        }
        write_fortran_record(out, &rec)?;
    }

    Ok(())
}
