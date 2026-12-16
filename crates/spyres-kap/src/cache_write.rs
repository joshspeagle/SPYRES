// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA unformatted table-cache readers/writers and strict ASCII+cache
//! table loaders matching `kap/private/load_kap.f90` and
//! `kap/private/load_co_kap.f90`.
//!
//! Reads and writes sequential unformatted Fortran records (`4`-byte signed LE
//! byte length markers framing each record payload) in exact MESA `26.4.1`
//! field and array layout (`kap(1:4, 1:num_logRs, 1:num_logTs)`).

use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::OnceLock;

use spyres_math::str_to_double;

use crate::loader::{
    find_in_dxs, find_next_dxc_table, find_next_dxo_table, fit_kap_spline,
    get_dx_lookup, KapCoSubTable, KapCoXTable, KapXTable, SplineCell,
};
use crate::op_mono::fortran_unformatted::{Record, SeqUnformatted};
use crate::op_mono::fortran_write;
use crate::types::KapError;

/// Form identifier for fixed-metal / low-$T$ kap files (`kap_def.f90:98`).
pub const KAP_TABLE_FIXED_METAL_FORM: i32 = 1;

/// Form identifier for Type-2 C/O-enhanced kap files (`kap_def.f90:99`).
pub const KAP_TABLE_CO_ENHANCED_FORM: i32 = 2;

/// Minimum supported kap table format version (`load_co_kap.f90:35`).
pub const KAP_MIN_VERSION: i32 = 37;

const SZ_PER_KAP_POINT: usize = 4;
const MAX_NUM_CO_TABLES: usize = 70;
const SHOW_ALLOCATIONS: bool = false;
const TINY: f64 = 1.0e-6;
const AXIS_TOL: f64 = 1.0e-7;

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
/// Returns [`KapError::MissingTable`] if `ix` is out of range (`#169`, `#1387`),
/// or if the table has no embedded raw/spline data, or [`KapError::TableIo`] on
/// I/O failure.
pub fn write_kap_x_table_cache<W: Write>(
    x_tables: &[KapXTable],
    ix: usize,
    out: &mut W,
    version: i32,
    dbg_cache: bool,
) -> Result<(), KapError> {
    let tbl = x_tables.get(ix).ok_or(KapError::MissingTable(
        "write_kap_x_table_cache: ix out of bounds (#169, #1387)",
    ))?;
    write_kap_x_table_cache_entry(tbl, out, version, dbg_cache)
}

fn write_kap_x_table_cache_entry<W: Write>(
    tbl: &KapXTable,
    out: &mut W,
    version: i32,
    dbg_cache: bool,
) -> Result<(), KapError> {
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
    push_i32(&mut rec, if *ili_rs { 1 } else { 2 });
    push_i32(&mut rec, if *ili_ts { 1 } else { 2 });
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
    push_kap1_coeffs(&mut rec, coeffs, n_rs, n_ts);
    write_fortran_record(out, &rec)?;
    Ok(())
}

fn push_kap1_coeffs(
    rec: &mut Vec<u8>,
    coeffs: &[[f64; 4]],
    n_rs: usize,
    n_ts: usize,
) {
    for jt in 0..n_ts {
        for ir in 0..n_rs {
            for &c in &coeffs[ir * n_ts + jt] {
                push_f64(rec, c);
            }
        }
    }
}

fn unpack_kap1_coeffs(
    rec: &mut Record<'_>,
    n_rs: usize,
    n_ts: usize,
) -> Result<Vec<[f64; 4]>, KapError> {
    let n_pts = n_rs.checked_mul(n_ts).ok_or_else(|| {
        KapError::TableIo("spline coefficient grid overflow".to_string())
    })?;
    let mut coeffs = vec![[0.0_f64; 4]; n_pts];
    for jt in 0..n_ts {
        for ir in 0..n_rs {
            for slot in &mut coeffs[ir * n_ts + jt] {
                *slot = rec.f64().map_err(map_rec_err)?;
            }
        }
    }
    Ok(coeffs)
}

fn read_log_axes(
    rec: &mut Record<'_>,
    n_rs: usize,
    n_ts: usize,
) -> Result<(Vec<f64>, Vec<f64>), KapError> {
    let mut log_rs = Vec::with_capacity(n_rs);
    for _ in 0..n_rs {
        log_rs.push(rec.f64().map_err(map_rec_err)?);
    }
    let mut log_ts = Vec::with_capacity(n_ts);
    for _ in 0..n_ts {
        log_ts.push(rec.f64().map_err(map_rec_err)?);
    }
    Ok((log_rs, log_ts))
}

/// Write a Type-2 C/O-enhanced `KapCoXTable` cache entry matching
/// `Write_Kap_CO_X_Table_Cache` (`kap/private/load_co_kap.f90:809-861`).
///
/// `ix` is the 0-based index into `x_tables`. Writes sequential unformatted
/// Fortran records matching `Read_Kap_CO_X_Table`.
///
/// # Errors
/// Returns [`KapError::MissingTable`] if `ix` or `num_log_rs`/`num_log_ts`
/// are invalid (`#169`, `#1387`) or spline buffers are absent, or
/// [`KapError::TableIo`] on I/O failure.
pub fn write_kap_co_x_table_cache<W: Write>(
    x_tables: &[KapCoXTable],
    ix: usize,
    out: &mut W,
    num_log_rs: usize,
    num_log_ts: usize,
    version: i32,
) -> Result<(), KapError> {
    let tbl = x_tables.get(ix).ok_or(KapError::MissingTable(
        "write_kap_co_x_table_cache: ix out of bounds (#169, #1387)",
    ))?;
    write_kap_co_x_table_cache_entry(tbl, out, num_log_rs, num_log_ts, version)
}

fn write_kap_co_x_table_cache_entry<W: Write>(
    tbl: &KapCoXTable,
    out: &mut W,
    num_log_rs: usize,
    num_log_ts: usize,
    version: i32,
) -> Result<(), KapError> {
    if !tbl.present
        || num_log_rs > tbl.log_rs.len()
        || num_log_ts > tbl.log_ts.len()
        || tbl.num_co_tables > tbl.co_tables.len()
    {
        return Err(KapError::MissingTable(
            "write_kap_co_x_table_cache: table dimensions or slices missing (#169, #1387)",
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
    push_i32(&mut rec, if ili_rs { 1 } else { 2 });
    push_f64(&mut rec, tbl.log_t_min);
    push_f64(&mut rec, tbl.log_t_max);
    push_i32(&mut rec, to_i32_len(num_log_ts, "num_logTs")?);
    push_i32(&mut rec, if ili_ts { 1 } else { 2 });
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
        push_kap1_coeffs(&mut rec, coeffs, num_log_rs, num_log_ts);
        write_fortran_record(out, &rec)?;
    }

    Ok(())
}

fn map_rec_err(e: &'static str) -> KapError {
    KapError::TableIo(e.to_string())
}

fn make_spline_cell(
    coeffs: Vec<[f64; 4]>,
    ili_rs: bool,
    ili_ts: bool,
) -> SplineCell {
    let cell = OnceLock::new();
    let _ = cell.set(Ok((coeffs, ili_rs, ili_ts)));
    cell
}

fn f64_to_i32(v: f64, label: &str) -> Result<i32, KapError> {
    if !v.is_finite() || v < f64::from(i32::MIN) || v > f64::from(i32::MAX) {
        return Err(KapError::TableIo(format!(
            "invalid integer {v} for {label}"
        )));
    }
    Ok(v.trunc() as i32)
}

fn to_pos_usize(v: i32, label: &str) -> Result<usize, KapError> {
    if v <= 0 {
        return Err(KapError::TableIo(format!("non-positive {label}: {v}")));
    }
    Ok(v as usize)
}

fn next_line<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    label: &str,
) -> Result<&'a str, KapError> {
    lines
        .next()
        .map(|s| s.strip_suffix('\r').unwrap_or(s))
        .ok_or_else(|| {
            KapError::TableIo(format!("unexpected EOF before {label}"))
        })
}

fn parse_row_f64s(
    line: &str,
    min_cols: usize,
    label: &str,
) -> Result<Vec<f64>, KapError> {
    let vals = line
        .split_whitespace()
        .map(|tok| {
            str_to_double(tok).map_err(|e| {
                KapError::TableIo(format!(
                    "invalid float '{tok}' in {label}: {e}"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if vals.len() < min_cols {
        return Err(KapError::TableIo(format!(
            "expected at least {min_cols} values in {label}, got {}",
            vals.len()
        )));
    }
    Ok(vals)
}

fn write_cache_best_effort(
    cache_path: Option<&Path>,
    temp_cache_path: Option<&Path>,
    bytes: &[u8],
) {
    let Some(dest) = cache_path else {
        return;
    };
    if let Some(tmp) = temp_cache_path {
        if fs::write(tmp, bytes).is_ok() {
            let _ = fs::rename(tmp, dest);
        }
    } else {
        let _ = fs::write(dest, bytes);
    }
}

struct FixedAsciiHeader {
    version: i32,
    num_log_rs: usize,
    log_r_min: f64,
    log_r_max: f64,
    num_log_ts: usize,
    log_t_min: f64,
    log_t_max: f64,
}

fn parse_fixed_ascii_header<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    expected_x: f64,
    expected_z: f64,
) -> Result<FixedAsciiHeader, KapError> {
    let _ = next_line(lines, "fixed description line")?;
    let _ = next_line(lines, "fixed column names line")?;
    let hdr_line = next_line(lines, "fixed header line")?;
    let vec = parse_row_f64s(hdr_line, 10, "fixed header")?;
    let form = f64_to_i32(vec[0], "form")?;
    let version = f64_to_i32(vec[1], "version")?;
    let xin = vec[2];
    let zz = vec[3];
    let num_log_rs =
        to_pos_usize(f64_to_i32(vec[4], "num_logRs")?, "num_logRs")?;
    let log_r_min = vec[5];
    let log_r_max = vec[6];
    let num_log_ts =
        to_pos_usize(f64_to_i32(vec[7], "num_logTs")?, "num_logTs")?;
    let log_t_min = vec[8];
    let log_t_max = vec[9];

    if version < KAP_MIN_VERSION {
        return Err(KapError::TableIo(format!(
            "kap table version {version} < min_version {KAP_MIN_VERSION}"
        )));
    }
    if form != KAP_TABLE_FIXED_METAL_FORM {
        return Err(KapError::TableIo(format!(
            "form {form} != kap_table_fixed_metal_form ({KAP_TABLE_FIXED_METAL_FORM})"
        )));
    }
    if (xin - expected_x).abs() > TINY || (zz - expected_z).abs() > TINY {
        return Err(KapError::InvalidComposition(
            "fixed kap header X or Z mismatch",
        ));
    }

    Ok(FixedAsciiHeader {
        version,
        num_log_rs,
        log_r_min,
        log_r_max,
        num_log_ts,
        log_t_min,
        log_t_max,
    })
}

/// Read a binary sequential unformatted `.bin` cache for a fixed-metal or
/// low-$T$ opacity table, matching `Read_Kap_X_Table(..., reading_cache=.true.)`
/// (`kap/private/load_kap.f90:448-583`).
///
/// # Errors
/// Returns [`KapError::TableIo`] or [`KapError::InvalidComposition`] on
/// header, dimension, version, or record format mismatch.
pub fn read_kap_x_table_cache(
    bytes: &[u8],
    expected_x: f64,
    expected_z: f64,
    expected_version: Option<i32>,
    expected_dims: Option<(usize, usize)>,
) -> Result<KapXTable, KapError> {
    let mut seq = SeqUnformatted::new(bytes.to_vec());

    let mut r1 = seq.next_record().map_err(map_rec_err)?;
    let c_version = r1.i32().map_err(map_rec_err)?;
    let c_num_log_ts =
        to_pos_usize(r1.i32().map_err(map_rec_err)?, "c_num_logTs")?;
    let c_num_log_rs =
        to_pos_usize(r1.i32().map_err(map_rec_err)?, "c_num_logRs")?;
    if let Some(v) = expected_version {
        if c_version != v {
            return Err(KapError::TableIo(format!(
                "cache version mismatch: {c_version} != {v}"
            )));
        }
    } else if c_version < KAP_MIN_VERSION {
        return Err(KapError::TableIo(format!(
            "cache version {c_version} < min_version {KAP_MIN_VERSION}"
        )));
    }
    if let Some((exp_nr, exp_nt)) = expected_dims {
        if c_num_log_rs != exp_nr || c_num_log_ts != exp_nt {
            return Err(KapError::TableIo(format!(
                "cache dims ({c_num_log_rs}, {c_num_log_ts}) != ({exp_nr}, {exp_nt})"
            )));
        }
    }

    let mut r2 = seq.next_record().map_err(map_rec_err)?;
    let c_xin = r2.f64().map_err(map_rec_err)?;
    let c_zz = r2.f64().map_err(map_rec_err)?;
    let c_log_r_min = r2.f64().map_err(map_rec_err)?;
    let c_log_r_max = r2.f64().map_err(map_rec_err)?;
    let c_log_t_min = r2.f64().map_err(map_rec_err)?;
    let c_log_t_max = r2.f64().map_err(map_rec_err)?;
    if (c_xin - expected_x).abs() > TINY || (c_zz - expected_z).abs() > TINY {
        return Err(KapError::InvalidComposition(
            "cache X or Z outside tolerance",
        ));
    }

    let mut r3 = seq.next_record().map_err(map_rec_err)?;
    let ili_rs = r3.i32().map_err(map_rec_err)? == 1;
    let ili_ts = r3.i32().map_err(map_rec_err)? == 1;

    let mut r4 = seq.next_record().map_err(map_rec_err)?;
    let (log_rs, log_ts) = read_log_axes(&mut r4, c_num_log_rs, c_num_log_ts)?;

    let mut r5 = seq.next_record().map_err(map_rec_err)?;
    let coeffs = unpack_kap1_coeffs(&mut r5, c_num_log_rs, c_num_log_ts)?;

    Ok(KapXTable {
        x: c_xin,
        z: c_zz,
        log_r_min: c_log_r_min,
        log_r_max: c_log_r_max,
        log_t_min: c_log_t_min,
        log_t_max: c_log_t_max,
        log_rs,
        log_ts,
        raw_grid: None,
        spline: make_spline_cell(coeffs, ili_rs, ili_ts),
    })
}

fn parse_fixed_ascii_body<'a>(
    hdr: &FixedAsciiHeader,
    lines: &mut impl Iterator<Item = &'a str>,
    expected_x: f64,
    expected_z: f64,
) -> Result<KapXTable, KapError> {
    let _ = next_line(lines, "fixed blank line before logR header")?;
    let _ = next_line(lines, "fixed logR label line")?;
    let log_rs_line = next_line(lines, "fixed logRs row")?;
    let mut log_rs =
        parse_row_f64s(log_rs_line, hdr.num_log_rs, "fixed logRs")?;
    log_rs.truncate(hdr.num_log_rs);
    let _ = next_line(lines, "fixed blank line before rows")?;

    let mut log_ts = Vec::with_capacity(hdr.num_log_ts);
    let mut vals = Vec::with_capacity(hdr.num_log_rs * hdr.num_log_ts);
    for jt in 0..hdr.num_log_ts {
        let row_line = next_line(lines, "fixed logT data row")?;
        let row = parse_row_f64s(
            row_line,
            1 + hdr.num_log_rs,
            &format!("fixed row {jt}"),
        )?;
        log_ts.push(row[0]);
        vals.extend_from_slice(&row[1..=hdr.num_log_rs]);
    }

    let (coeffs, ili_rs, ili_ts) = fit_kap_spline(
        &log_rs,
        &log_ts,
        &vals,
        "bicubic spline fit failed on fixed kap ASCII table",
        true,
    )?;

    Ok(KapXTable {
        x: expected_x,
        z: expected_z,
        log_r_min: hdr.log_r_min,
        log_r_max: hdr.log_r_max,
        log_t_min: hdr.log_t_min,
        log_t_max: hdr.log_t_max,
        log_rs,
        log_ts,
        raw_grid: None,
        spline: make_spline_cell(coeffs, ili_rs, ili_ts),
    })
}

/// Parse an ASCII fixed-metal or low-$T$ `.data` file and construct its bicubic
/// spline table, matching `Prepare_Kap_X_Table` header setup plus
/// `Read_Kap_X_Table(..., reading_cache=.false.)` (`kap/private/load_kap.f90:266-565`).
///
/// # Errors
/// Returns [`KapError`] if headers, composition, grid, or spline fitting fail.
pub fn read_kap_x_table_ascii(
    ascii: &str,
    expected_x: f64,
    expected_z: f64,
) -> Result<(KapXTable, i32), KapError> {
    let mut lines = ascii.split('\n');
    let hdr = parse_fixed_ascii_header(&mut lines, expected_x, expected_z)?;
    let tbl = parse_fixed_ascii_body(&hdr, &mut lines, expected_x, expected_z)?;
    Ok((tbl, hdr.version))
}

/// Load a fixed-metal or low-$T$ table from `.data` / `.bin` cache matching
/// `Prepare_Kap_X_Table` (`kap/private/load_kap.f90:213-387`).
///
/// Validates the ASCII header (`Setup_Kap_X_Table`), returns a metadata-only
/// placeholder when `read_later` is `true`, otherwise checks `cache_path` first,
/// falls back to parsing `ascii_path` + `Make_Interpolation_Data`, and performs a
/// best-effort cache write via `temp_cache_path` / `cache_path`.
///
/// # Errors
/// Returns [`KapError`] if the ASCII file is missing or malformed or fails header
/// validation.
pub fn prepare_kap_x_table(
    expected_x: f64,
    expected_z: f64,
    read_later: bool,
    ascii_path: &Path,
    cache_path: Option<&Path>,
    temp_cache_path: Option<&Path>,
) -> Result<KapXTable, KapError> {
    let ascii = fs::read_to_string(ascii_path).map_err(|e| {
        KapError::TableIo(format!(
            "missing kap data {}: {e}",
            ascii_path.display()
        ))
    })?;
    let mut lines = ascii.split('\n');
    let hdr = parse_fixed_ascii_header(&mut lines, expected_x, expected_z)?;
    if read_later {
        return Ok(KapXTable {
            x: expected_x,
            z: expected_z,
            log_r_min: hdr.log_r_min,
            log_r_max: hdr.log_r_max,
            log_t_min: hdr.log_t_min,
            log_t_max: hdr.log_t_max,
            log_rs: Vec::new(),
            log_ts: Vec::new(),
            raw_grid: None,
            spline: OnceLock::new(),
        });
    }

    if let Some(cp) = cache_path {
        if let Ok(bytes) = fs::read(cp) {
            if let Ok(tbl) = read_kap_x_table_cache(
                &bytes,
                expected_x,
                expected_z,
                Some(hdr.version),
                Some((hdr.num_log_rs, hdr.num_log_ts)),
            ) {
                return Ok(tbl);
            }
        }
    }

    let tbl = parse_fixed_ascii_body(&hdr, &mut lines, expected_x, expected_z)?;
    if cache_path.is_some() {
        let mut buf = Vec::new();
        if write_kap_x_table_cache_entry(&tbl, &mut buf, hdr.version, false)
            .is_ok()
        {
            write_cache_best_effort(cache_path, temp_cache_path, &buf);
        }
    }
    Ok(tbl)
}

struct CoAsciiHeader {
    version: i32,
    num_tables: usize,
    zfrac: [f64; 4],
    num_log_rs: usize,
    log_r_min: f64,
    log_r_max: f64,
    num_log_ts: usize,
    log_t_min: f64,
    log_t_max: f64,
}

fn parse_co_ascii_header<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    expected_x: f64,
    expected_z: f64,
) -> Result<CoAsciiHeader, KapError> {
    let _ = next_line(lines, "CO description line")?;
    let _ = next_line(lines, "CO column names line")?;
    let hdr_line = next_line(lines, "CO header line")?;
    let vec = parse_row_f64s(hdr_line, 15, "CO header")?;
    let form = f64_to_i32(vec[0], "form")?;
    let version = f64_to_i32(vec[1], "version")?;
    let num_tables =
        to_pos_usize(f64_to_i32(vec[2], "num_tables")?, "num_tables")?;
    let xin = vec[3];
    let zz = vec[4];
    let zfrac = [vec[5], vec[6], vec[7], vec[8]];
    let num_log_rs =
        to_pos_usize(f64_to_i32(vec[9], "num_logRs")?, "num_logRs")?;
    let log_r_min = vec[10];
    let log_r_max = vec[11];
    let num_log_ts =
        to_pos_usize(f64_to_i32(vec[12], "num_logTs")?, "num_logTs")?;
    let log_t_min = vec[13];
    let log_t_max = vec[14];

    if version < KAP_MIN_VERSION {
        return Err(KapError::TableIo(format!(
            "CO kap table version {version} < min_version {KAP_MIN_VERSION}"
        )));
    }
    if form != KAP_TABLE_CO_ENHANCED_FORM {
        return Err(KapError::TableIo(format!(
            "form {form} != kap_table_co_enhanced_form ({KAP_TABLE_CO_ENHANCED_FORM})"
        )));
    }
    if num_tables > MAX_NUM_CO_TABLES {
        return Err(KapError::TableIo(format!(
            "num_tables {num_tables} > max_num_CO_tables ({MAX_NUM_CO_TABLES})"
        )));
    }
    if zfrac.iter().any(|&v| v.is_nan() || v < 0.0) {
        return Err(KapError::InvalidComposition(
            "negative or non-finite Zfrac in CO kap header",
        ));
    }
    if (xin - expected_x).abs() > TINY || (zz - expected_z).abs() > TINY {
        return Err(KapError::InvalidComposition(
            "CO kap header X or Z mismatch",
        ));
    }

    Ok(CoAsciiHeader {
        version,
        num_tables,
        zfrac,
        num_log_rs,
        log_r_min,
        log_r_max,
        num_log_ts,
        log_t_min,
        log_t_max,
    })
}

/// Read a binary sequential unformatted `.bin` cache for a Type-2 C/O-enhanced
/// `KapCoXTable`, matching `Read_Kap_CO_X_Table(..., reading_cache=.true.)` and
/// `Read_Kap_CO_Table(..., reading_cache=.true.)`
/// (`kap/private/load_co_kap.f90:359-624`).
///
/// # Errors
/// Returns [`KapError::TableIo`] or [`KapError::InvalidComposition`] on
/// header, dimension, version, abundance, or record format mismatch.
pub fn read_kap_co_x_table_cache(
    bytes: &[u8],
    expected_x: f64,
    expected_z: f64,
    expected_version: Option<i32>,
    expected_dims: Option<(usize, usize)>,
    expected_num_tables: Option<usize>,
) -> Result<KapCoXTable, KapError> {
    let mut seq = SeqUnformatted::new(bytes.to_vec());

    let mut r1 = seq.next_record().map_err(map_rec_err)?;
    let c_version = r1.i32().map_err(map_rec_err)?;
    if let Some(v) = expected_version {
        if c_version != v {
            return Err(KapError::TableIo(format!(
                "CO cache version mismatch: {c_version} != {v}"
            )));
        }
    } else if c_version < KAP_MIN_VERSION {
        return Err(KapError::TableIo(format!(
            "CO cache version {c_version} < min_version {KAP_MIN_VERSION}"
        )));
    }

    let mut r2 = seq.next_record().map_err(map_rec_err)?;
    let c_xin = r2.f64().map_err(map_rec_err)?;
    let c_zz = r2.f64().map_err(map_rec_err)?;
    let c_log_r_min = r2.f64().map_err(map_rec_err)?;
    let c_log_r_max = r2.f64().map_err(map_rec_err)?;
    let c_num_log_rs =
        to_pos_usize(r2.i32().map_err(map_rec_err)?, "c_num_logRs")?;
    let ili_rs = r2.i32().map_err(map_rec_err)? == 1;
    let c_log_t_min = r2.f64().map_err(map_rec_err)?;
    let c_log_t_max = r2.f64().map_err(map_rec_err)?;
    let c_num_log_ts =
        to_pos_usize(r2.i32().map_err(map_rec_err)?, "c_num_logTs")?;
    let ili_ts = r2.i32().map_err(map_rec_err)? == 1;
    if let Some((exp_nr, exp_nt)) = expected_dims {
        if c_num_log_rs != exp_nr || c_num_log_ts != exp_nt {
            return Err(KapError::TableIo(format!(
                "CO cache dims ({c_num_log_rs}, {c_num_log_ts}) != ({exp_nr}, {exp_nt})"
            )));
        }
    }
    if (c_xin - expected_x).abs() > TINY || (c_zz - expected_z).abs() > TINY {
        return Err(KapError::InvalidComposition(
            "CO cache X or Z outside tolerance",
        ));
    }

    let mut r3 = seq.next_record().map_err(map_rec_err)?;
    let c_num_tables =
        to_pos_usize(r3.i32().map_err(map_rec_err)?, "c_num_tables")?;
    if c_num_tables > MAX_NUM_CO_TABLES {
        return Err(KapError::TableIo(format!(
            "CO cache num_tables {c_num_tables} > {MAX_NUM_CO_TABLES}"
        )));
    }
    if let Some(exp_ntab) = expected_num_tables {
        if c_num_tables != exp_ntab {
            return Err(KapError::TableIo(format!(
                "CO cache num_tables mismatch: {c_num_tables} != {exp_ntab}"
            )));
        }
    }
    let num_dxc_gt_dxo_i32 = r3.i32().map_err(map_rec_err)?;
    if num_dxc_gt_dxo_i32 < 0 {
        return Err(KapError::TableIo(format!(
            "negative CO cache num_dXC_gt_dXO: {num_dxc_gt_dxo_i32}"
        )));
    }
    let num_dxc_gt_dxo = num_dxc_gt_dxo_i32 as usize;

    let mut co_table_numbers = [[-1_i32; 8]; 8];
    for j in 0..8 {
        for row in &mut co_table_numbers {
            row[j] = r3.i32().map_err(map_rec_err)?;
        }
    }
    let mut next_dxo_table = Vec::with_capacity(MAX_NUM_CO_TABLES);
    for _ in 0..MAX_NUM_CO_TABLES {
        next_dxo_table.push(r3.i32().map_err(map_rec_err)?);
    }
    let mut next_dxc_table = Vec::with_capacity(MAX_NUM_CO_TABLES);
    for _ in 0..MAX_NUM_CO_TABLES {
        next_dxc_table.push(r3.i32().map_err(map_rec_err)?);
    }
    next_dxo_table.truncate(c_num_tables);
    next_dxc_table.truncate(c_num_tables);

    let mut r4 = seq.next_record().map_err(map_rec_err)?;
    let (log_rs, log_ts) = read_log_axes(&mut r4, c_num_log_rs, c_num_log_ts)?;

    let mut co_tables = Vec::with_capacity(c_num_tables);
    for _ in 0..c_num_tables {
        let mut r_hdr = seq.next_record().map_err(map_rec_err)?;
        let _table_num = r_hdr.i32().map_err(map_rec_err)?;
        let xin = r_hdr.f64().map_err(map_rec_err)?;
        let y = r_hdr.f64().map_err(map_rec_err)?;
        let zz = r_hdr.f64().map_err(map_rec_err)?;
        let dxc = r_hdr.f64().map_err(map_rec_err)?;
        let dxo = r_hdr.f64().map_err(map_rec_err)?;
        if (xin - expected_x).abs() > TINY || (zz - expected_z).abs() > TINY {
            return Err(KapError::InvalidComposition(
                "CO cache subtable X or Z mismatch",
            ));
        }
        if (1.0 - (xin + y + zz + dxc + dxo)).abs() > TINY {
            return Err(KapError::InvalidComposition(
                "CO cache subtable abundance sum mismatch",
            ));
        }
        let mut r_kap = seq.next_record().map_err(map_rec_err)?;
        let coeffs =
            unpack_kap1_coeffs(&mut r_kap, c_num_log_rs, c_num_log_ts)?;
        co_tables.push(KapCoSubTable {
            dxc,
            dxo,
            dxc_lookup: get_dx_lookup(dxc, zz),
            dxo_lookup: get_dx_lookup(dxo, zz),
            raw_grid: None,
            spline: make_spline_cell(coeffs, ili_rs, ili_ts),
        });
    }

    Ok(KapCoXTable {
        x: c_xin,
        z: c_zz,
        present: true,
        num_co_tables: c_num_tables,
        num_dxc_gt_dxo,
        log_r_min: c_log_r_min,
        log_r_max: c_log_r_max,
        log_t_min: c_log_t_min,
        log_t_max: c_log_t_max,
        log_rs,
        log_ts,
        co_table_numbers,
        next_dxo_table,
        next_dxc_table,
        co_tables,
    })
}

fn parse_co_ascii_body<'a>(
    hdr: &CoAsciiHeader,
    lines: &mut impl Iterator<Item = &'a str>,
    expected_x: f64,
    expected_z: f64,
) -> Result<KapCoXTable, KapError> {
    let _ = next_line(lines, "CO blank line after header")?;
    let num_gt_line = next_line(lines, "CO num_dXC_gt_dXO line")?;
    let num_dxc_gt_dxo: usize = num_gt_line
        .get(..3)
        .and_then(|s| s.trim().parse().ok())
        .or_else(|| {
            num_gt_line
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
        })
        .ok_or_else(|| {
            KapError::TableIo(format!(
                "invalid num_dXC_gt_dXO line '{num_gt_line}'"
            ))
        })?;

    loop {
        let line = next_line(lines, "CO separator line")?;
        if line.starts_with('-') {
            break;
        }
    }
    let _ = next_line(lines, "CO blank line after separator")?;

    let mut co_table_numbers = [[-1_i32; 8]; 8];
    let mut log_rs = Vec::with_capacity(hdr.num_log_rs);
    let mut log_ts = Vec::with_capacity(hdr.num_log_ts);
    let mut co_tables = Vec::with_capacity(hdr.num_tables);
    let mut vals = vec![0.0_f64; hdr.num_log_rs * hdr.num_log_ts];

    for n in 0..hdr.num_tables {
        let _ = next_line(lines, "CO subtable column label")?;
        let sub_hdr = next_line(lines, "CO subtable header")?;
        let sv =
            parse_row_f64s(sub_hdr, 6, &format!("CO subtable {n} header"))?;
        let table_num = f64_to_i32(sv[0], "table_num")?;
        let expected_num = (n + 1) as i32;
        if table_num != expected_num {
            return Err(KapError::TableIo(format!(
                "wrong CO subtable number {table_num} != {expected_num}"
            )));
        }
        let xin = sv[1];
        let y = sv[2];
        let zz = sv[3];
        let dxc = sv[4];
        let dxo = sv[5];
        if (xin - expected_x).abs() > TINY || (zz - expected_z).abs() > TINY {
            return Err(KapError::InvalidComposition(
                "CO subtable X or Z mismatch",
            ));
        }
        if (1.0 - (xin + y + zz + dxc + dxo)).abs() > TINY {
            return Err(KapError::InvalidComposition(
                "CO subtable abundance error",
            ));
        }
        let ixc = find_in_dxs(dxc);
        if ixc > 0 {
            let ixo = find_in_dxs(dxo);
            if ixo > 0 {
                co_table_numbers[(ixc - 1) as usize][(ixo - 1) as usize] =
                    expected_num;
            }
        }

        let _ = next_line(lines, "CO subtable blank before logR label")?;
        let _ = next_line(lines, "CO subtable logR label")?;
        let log_rs_line = next_line(lines, "CO subtable logRs")?;
        let row_rs =
            parse_row_f64s(log_rs_line, hdr.num_log_rs, "CO subtable logRs")?;
        if n == 0 {
            log_rs.extend_from_slice(&row_rs[..hdr.num_log_rs]);
        } else {
            for (i, (&got, &base)) in
                row_rs[..hdr.num_log_rs].iter().zip(&log_rs).enumerate()
            {
                if (got - base).abs() > AXIS_TOL {
                    return Err(KapError::TableIo(format!(
                        "inconsistent CO logRs[{i}]: {got} vs {base}"
                    )));
                }
            }
        }
        let _ = next_line(lines, "CO subtable blank before logT rows")?;

        for jt in 0..hdr.num_log_ts {
            let row_line = next_line(lines, "CO subtable data row")?;
            let row = parse_row_f64s(
                row_line,
                1 + hdr.num_log_rs,
                &format!("CO subtable {n} row {jt}"),
            )?;
            if n == 0 {
                log_ts.push(row[0]);
            } else if (row[0] - log_ts[jt]).abs() > AXIS_TOL {
                return Err(KapError::TableIo(format!(
                    "inconsistent CO logTs[{jt}]: {} vs {}",
                    row[0], log_ts[jt]
                )));
            }
            let start = jt * hdr.num_log_rs;
            vals[start..start + hdr.num_log_rs]
                .copy_from_slice(&row[1..=hdr.num_log_rs]);
        }
        let _ = next_line(lines, "CO subtable trailing blank line")?;

        let (coeffs, ili_rs, ili_ts) = fit_kap_spline(
            &log_rs,
            &log_ts,
            &vals,
            "bicubic spline fit failed on CO kap ASCII table",
            true,
        )?;
        co_tables.push(KapCoSubTable {
            dxc,
            dxo,
            dxc_lookup: get_dx_lookup(dxc, zz),
            dxo_lookup: get_dx_lookup(dxo, zz),
            raw_grid: None,
            spline: make_spline_cell(coeffs, ili_rs, ili_ts),
        });
    }

    let next_dxc_table = (0..hdr.num_tables)
        .map(|i| find_next_dxc_table(&co_tables, i))
        .collect();
    let next_dxo_table = (0..hdr.num_tables)
        .map(|i| find_next_dxo_table(&co_tables, i))
        .collect();

    Ok(KapCoXTable {
        x: expected_x,
        z: expected_z,
        present: true,
        num_co_tables: hdr.num_tables,
        num_dxc_gt_dxo,
        log_r_min: hdr.log_r_min,
        log_r_max: hdr.log_r_max,
        log_t_min: hdr.log_t_min,
        log_t_max: hdr.log_t_max,
        log_rs,
        log_ts,
        co_table_numbers,
        next_dxo_table,
        next_dxc_table,
        co_tables,
    })
}

/// Parse an ASCII Type-2 C/O-enhanced `.data` file and construct its bicubic
/// spline tables, matching `Prepare_Kap_CO_X_Table` header setup plus
/// `Read_Kap_CO_X_Table` / `Read_Kap_CO_Table(..., reading_cache=.false.)`
/// (`kap/private/load_co_kap.f90:170-712`).
///
/// Returns `(table, [Zfrac_C, Zfrac_N, Zfrac_O, Zfrac_Ne], version)`.
///
/// # Errors
/// Returns [`KapError`] if headers, composition, grid, or spline fitting fail.
pub fn read_kap_co_x_table_ascii(
    ascii: &str,
    expected_x: f64,
    expected_z: f64,
) -> Result<(KapCoXTable, [f64; 4], i32), KapError> {
    let mut lines = ascii.split('\n');
    let hdr = parse_co_ascii_header(&mut lines, expected_x, expected_z)?;
    let tbl = parse_co_ascii_body(&hdr, &mut lines, expected_x, expected_z)?;
    Ok((tbl, hdr.zfrac, hdr.version))
}

/// Load a Type-2 C/O-enhanced table from `.data` / `.bin` cache matching
/// `Prepare_Kap_CO_X_Table` (`kap/private/load_co_kap.f90:105-289`).
///
/// Returns `(table, [Zfrac_C, Zfrac_N, Zfrac_O, Zfrac_Ne])`.
///
/// # Errors
/// Returns [`KapError`] if the ASCII file is missing or malformed or fails header
/// validation.
pub fn prepare_kap_co_x_table(
    expected_x: f64,
    expected_z: f64,
    read_later: bool,
    ascii_path: &Path,
    cache_path: Option<&Path>,
    temp_cache_path: Option<&Path>,
) -> Result<(KapCoXTable, [f64; 4]), KapError> {
    let ascii = fs::read_to_string(ascii_path).map_err(|e| {
        KapError::TableIo(format!(
            "missing CO kap data {}: {e}",
            ascii_path.display()
        ))
    })?;
    let mut lines = ascii.split('\n');
    let hdr = parse_co_ascii_header(&mut lines, expected_x, expected_z)?;
    if read_later {
        return Ok((
            KapCoXTable {
                x: expected_x,
                z: expected_z,
                present: true,
                num_co_tables: hdr.num_tables,
                num_dxc_gt_dxo: 0,
                log_r_min: hdr.log_r_min,
                log_r_max: hdr.log_r_max,
                log_t_min: hdr.log_t_min,
                log_t_max: hdr.log_t_max,
                log_rs: Vec::new(),
                log_ts: Vec::new(),
                co_table_numbers: [[-1_i32; 8]; 8],
                next_dxo_table: Vec::new(),
                next_dxc_table: Vec::new(),
                co_tables: Vec::new(),
            },
            hdr.zfrac,
        ));
    }

    if let Some(cp) = cache_path {
        if let Ok(bytes) = fs::read(cp) {
            if let Ok(tbl) = read_kap_co_x_table_cache(
                &bytes,
                expected_x,
                expected_z,
                Some(hdr.version),
                Some((hdr.num_log_rs, hdr.num_log_ts)),
                Some(hdr.num_tables),
            ) {
                return Ok((tbl, hdr.zfrac));
            }
        }
    }

    let tbl = parse_co_ascii_body(&hdr, &mut lines, expected_x, expected_z)?;
    if cache_path.is_some() {
        let mut buf = Vec::new();
        if write_kap_co_x_table_cache_entry(
            &tbl,
            &mut buf,
            hdr.num_log_rs,
            hdr.num_log_ts,
            hdr.version,
        )
        .is_ok()
        {
            write_cache_best_effort(cache_path, temp_cache_path, &buf);
        }
    }
    Ok((tbl, hdr.zfrac))
}
