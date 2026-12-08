// SPDX-License-Identifier: GPL-3.0-or-later
//! Full opacity table builder and verified runtime cache manager (`FMKAP001`).
//!
//! Loads the verified immutable `$SPYRES_DATA_DIR/kap_full/kap_tables_full.bin`
//! installed by `spyres data fetch`, or builds the `FMKAP001` payload from
//! upstream `MESA_DIR/data/kap_data` ASCII files plus a pre-converted
//! `aesopus_section.bin` (caching the `FMCENV01` output strictly under
//! [`spyres_utils::resolve_spyres_cache_dir`]). Never invokes Python at runtime.

pub(crate) use crate::loader_cache::load_or_build_kap_tables;
pub use crate::loader_cache::{
    build_full_kap_tables_file, find_kap_bundle_dir, find_kap_data_dir,
    kap_source_relpaths, load_or_build_kap_tables_in, KAP_FULL_BIN_MAGIC,
};
use crate::loader_cache::{
    kapcn_filename, CO_PREFIXES, CO_XS, CO_ZS, FIXED_NUM_XS, FIXED_PREFIXES,
    FIXED_XS, FIXED_ZS, FREEDMAN_ZS,
};
use crate::loader_parse::parse_kap_tables;
use crate::spline::get_output_string;
use crate::types::KapError;
use rayon::prelude::*;
use spyres_math::str_to_double;
use spyres_utils::is_bad;
use std::fs;
use std::path::{Path, PathBuf};

fn push_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}
fn push_u32(buf: &mut Vec<u8>, v: usize) {
    buf.extend_from_slice(&(v as u32).to_le_bytes());
}
fn push_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_u32(buf, s.len());
    buf.extend_from_slice(s.as_bytes());
}

pub(crate) fn parse_f64_tok_raw<'a>(
    toks: &mut impl Iterator<Item = &'a str>,
    path: &Path,
    label: &str,
) -> Result<f64, KapError> {
    let raw = toks.next().ok_or_else(|| {
        KapError::TableIo(format!(
            "unexpected EOF reading {label} in {}",
            path.display()
        ))
    })?;
    str_to_double(raw).map_err(|e| {
        KapError::TableIo(format!(
            "invalid float '{raw}' for {label} in {}: {e}",
            path.display()
        ))
    })
}

pub(crate) fn pack_log_kap_i16(
    val: f64,
    path: &Path,
    label: &str,
) -> Result<i16, KapError> {
    // SPYRES `FMKAP001` storage-container `i16` limit (`val * 1000`, `#1241`):
    // upstream `load_kap.f90:650-671` / `load_co_kap.f90:782-803` fit and
    // zero post-fit in `Check_Interpolation_Data` (and `kapcn.f90` fits raw
    // `f64`), whereas `FMKAP001` packs pre-fit `log_kap` as `i16` and cannot
    // represent `NaN`/`Inf` or values outside `[-32.768, 32.767]`.
    if is_bad(val) {
        return Err(KapError::TableIo(format!(
            "cannot pack non-finite {label} ({val}) into FMKAP001 i16 container (#1241) in {}",
            path.display()
        )));
    }
    let scaled = (val * 1000.0).round();
    if !(f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&scaled) {
        return Err(KapError::TableIo(format!(
            "cannot pack out-of-range {label} ({val}) into FMKAP001 i16 container (#1241) in {}",
            path.display()
        )));
    }
    Ok(scaled as i16)
}

fn parse_usize_str(
    raw: &str,
    path: &Path,
    label: &str,
) -> Result<usize, KapError> {
    raw.parse::<usize>().map_err(|e| {
        KapError::TableIo(format!(
            "invalid integer '{raw}' for {label} in {}: {e}",
            path.display()
        ))
    })
}

pub(crate) fn parse_f64_str(
    raw: &str,
    path: &Path,
    label: &str,
) -> Result<f64, KapError> {
    str_to_double(raw).map_err(|e| {
        KapError::TableIo(format!(
            "invalid float '{raw}' for {label} in {}: {e}",
            path.display()
        ))
    })
}

fn parse_fixed_file_bytes(
    path: &Path,
    x: f64,
    z: f64,
) -> Result<Vec<u8>, KapError> {
    let text = fs::read_to_string(path).map_err(|e| {
        KapError::TableIo(format!("failed to read {}: {e}", path.display()))
    })?;
    let mut lines = text.lines();
    let eof_err =
        || KapError::TableIo(format!("unexpected EOF in {}", path.display()));
    lines.next().ok_or_else(eof_err)?;
    lines.next().ok_or_else(eof_err)?;
    let hdr_line = lines.next().ok_or_else(eof_err)?;
    let hdr: Vec<&str> = hdr_line.split_whitespace().collect();
    if hdr.len() < 10 {
        return Err(KapError::TableIo(format!(
            "short header ({} cols < 10) in {}",
            hdr.len(),
            path.display()
        )));
    }
    let num_lr = parse_usize_str(hdr[4], path, "num_lr")?;
    let log_r_min = parse_f64_str(hdr[5], path, "log_r_min")?;
    let log_r_max = parse_f64_str(hdr[6], path, "log_r_max")?;
    let num_lt = parse_usize_str(hdr[7], path, "num_lt")?;
    let log_t_min = parse_f64_str(hdr[8], path, "log_t_min")?;
    let log_t_max = parse_f64_str(hdr[9], path, "log_t_max")?;
    lines.next().ok_or_else(eof_err)?;
    lines.next().ok_or_else(eof_err)?;

    let mut toks = lines.flat_map(str::split_whitespace);
    let mut log_rs = Vec::with_capacity(num_lr);
    for _ in 0..num_lr {
        log_rs.push(parse_f64_tok_raw(&mut toks, path, "logR")?);
    }
    let mut log_ts = Vec::with_capacity(num_lt);
    let mut raw_i16 = Vec::with_capacity(num_lr * num_lt);
    for _ in 0..num_lt {
        log_ts.push(parse_f64_tok_raw(&mut toks, path, "logT")?);
        for _ in 0..num_lr {
            let v = parse_f64_tok_raw(&mut toks, path, "log_kap")?;
            raw_i16.push(pack_log_kap_i16(v, path, "log_kap")?);
        }
    }

    let mut out =
        Vec::with_capacity(64 + (num_lr + num_lt) * 8 + raw_i16.len() * 2);
    push_u8(&mut out, 1);
    push_f64(&mut out, x);
    push_f64(&mut out, z);
    push_f64(&mut out, log_r_min);
    push_f64(&mut out, log_r_max);
    push_f64(&mut out, log_t_min);
    push_f64(&mut out, log_t_max);
    push_u32(&mut out, num_lr);
    push_u32(&mut out, num_lt);
    for v in log_rs {
        push_f64(&mut out, v);
    }
    for v in log_ts {
        push_f64(&mut out, v);
    }
    for v in raw_i16 {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn parse_co_file_bytes(
    path: &Path,
    x: f64,
    z: f64,
) -> Result<([f64; 4], Vec<u8>), KapError> {
    let text = fs::read_to_string(path).map_err(|e| {
        KapError::TableIo(format!("failed to read {}: {e}", path.display()))
    })?;
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 10 {
        return Err(KapError::TableIo(format!(
            "short CO kap file {}",
            path.display()
        )));
    }
    let hdr: Vec<&str> = lines[2].split_whitespace().collect();
    if hdr.len() < 15 {
        return Err(KapError::TableIo(format!(
            "short CO header ({} cols < 15) in {}",
            hdr.len(),
            path.display()
        )));
    }
    let num_co_tables = parse_usize_str(hdr[2], path, "num_co_tables")?;
    let zfracs = [
        parse_f64_str(hdr[5], path, "zfrac_C")?,
        parse_f64_str(hdr[6], path, "zfrac_N")?,
        parse_f64_str(hdr[7], path, "zfrac_O")?,
        parse_f64_str(hdr[8], path, "zfrac_Ne")?,
    ];
    let num_lr = parse_usize_str(hdr[9], path, "num_lr")?;
    let log_r_min = parse_f64_str(hdr[10], path, "log_r_min")?;
    let log_r_max = parse_f64_str(hdr[11], path, "log_r_max")?;
    let num_lt = parse_usize_str(hdr[12], path, "num_lt")?;
    let log_t_min = parse_f64_str(hdr[13], path, "log_t_min")?;
    let log_t_max = parse_f64_str(hdr[14], path, "log_t_max")?;

    let num_dxc_gt_dxo_str =
        lines[4].split_whitespace().next().ok_or_else(|| {
            KapError::TableIo(format!(
                "missing num_dXC_gt_dXO in {}",
                path.display()
            ))
        })?;
    let num_dxc_gt_dxo = parse_usize_str(num_dxc_gt_dxo_str, path, "num_dxc")?;
    let mut dxc_dxo = Vec::with_capacity(num_co_tables);
    let mut line_idx = 6;
    while line_idx < lines.len() && dxc_dxo.len() < num_co_tables {
        let row: Vec<&str> = lines[line_idx].split_whitespace().collect();
        if row.len() == 4 && row[0].parse::<usize>().is_ok() {
            let dxc = parse_f64_str(row[2], path, "dxc")?;
            let dxo = parse_f64_str(row[3], path, "dxo")?;
            dxc_dxo.push((dxc, dxo));
        }
        line_idx += 1;
    }

    let mut log_rs = Vec::new();
    let mut log_ts = Vec::new();
    let mut sub_grids: Vec<Vec<i16>> = Vec::with_capacity(num_co_tables);
    while line_idx < lines.len() && sub_grids.len() < num_co_tables {
        if lines[line_idx].trim_start().starts_with("logT") {
            let mut toks = lines[line_idx + 1..]
                .iter()
                .flat_map(|l| l.split_whitespace());
            let mut lrs = Vec::with_capacity(num_lr);
            for _ in 0..num_lr {
                lrs.push(parse_f64_tok_raw(&mut toks, path, "CO logR")?);
            }
            let mut lts = Vec::with_capacity(num_lt);
            let mut grid = Vec::with_capacity(num_lr * num_lt);
            for _ in 0..num_lt {
                lts.push(parse_f64_tok_raw(&mut toks, path, "CO logT")?);
                for _ in 0..num_lr {
                    let v = parse_f64_tok_raw(&mut toks, path, "CO log_kap")?;
                    grid.push(pack_log_kap_i16(v, path, "CO log_kap")?);
                }
            }
            if log_rs.is_empty() {
                log_rs = lrs;
                log_ts = lts;
            }
            sub_grids.push(grid);
            line_idx += 2 + num_lt;
        } else {
            line_idx += 1;
        }
    }
    if sub_grids.len() != num_co_tables {
        return Err(KapError::TableIo(format!(
            "expected {num_co_tables} CO subtables, found {} in {}",
            sub_grids.len(),
            path.display()
        )));
    }

    let mut out = Vec::new();
    push_u8(&mut out, 1);
    push_f64(&mut out, x);
    push_f64(&mut out, z);
    push_u32(&mut out, num_co_tables);
    push_u32(&mut out, num_dxc_gt_dxo);
    push_f64(&mut out, log_r_min);
    push_f64(&mut out, log_r_max);
    push_f64(&mut out, log_t_min);
    push_f64(&mut out, log_t_max);
    push_u32(&mut out, num_lr);
    push_u32(&mut out, num_lt);
    for v in log_rs {
        push_f64(&mut out, v);
    }
    for v in log_ts {
        push_f64(&mut out, v);
    }
    for ((dxc, dxo), grid) in dxc_dxo.into_iter().zip(sub_grids) {
        push_f64(&mut out, dxc);
        push_f64(&mut out, dxo);
        push_u8(&mut out, 1);
        for v in grid {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((zfracs, out))
}

fn read_aesopus_section_bytes(
    aesopus_section_path: &Path,
) -> Result<Vec<u8>, KapError> {
    let bytes = fs::read(aesopus_section_path).map_err(|e| {
        KapError::TableIo(format!(
            "failed to read AESOPUS section {}: {e}",
            aesopus_section_path.display()
        ))
    })?;
    if bytes.len() < 44 {
        return Err(KapError::TableIo(format!(
            "truncated AESOPUS section {} ({} bytes)",
            aesopus_section_path.display(),
            bytes.len()
        )));
    }
    Ok(bytes)
}

pub(crate) fn fixed_field<'a>(
    line: &'a str,
    start: usize,
    width: usize,
    path: &Path,
    label: &str,
) -> Result<&'a str, KapError> {
    let bytes = line.as_bytes();
    if start >= bytes.len() {
        return Ok("");
    }
    let end = (start + width).min(bytes.len());
    std::str::from_utf8(&bytes[start..end]).map_err(|e| {
        KapError::TableIo(format!(
            "invalid UTF-8 reading {label} in {}: {e}",
            path.display()
        ))
    })
}

/// Parse a Fortran fixed-width `Fw.d` floating-point field (`kapcn.f90:100,199-202`, `#1234`).
///
/// Mirrors Fortran formatted float reads (`BLANK='NULL'`, explicit `.` suppresses `10^-d` scaling).
pub(crate) fn parse_kapcn_fixed_f(
    field: &str,
    decimals: usize,
    path: &Path,
    label: &str,
) -> Result<f64, KapError> {
    let trimmed = field.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let exp_pos = trimmed.find(['e', 'E', 'd', 'D']);
    let (mant, exp_part) = match exp_pos {
        Some(pos) => (&trimmed[..pos], &trimmed[pos..]),
        None => (trimmed, ""),
    };
    if mant.contains('.') || decimals == 0 {
        return parse_f64_str(trimmed, path, label);
    }
    let (sign, digits) = if let Some(rest) = mant.strip_prefix(['+', '-']) {
        (&mant[..1], rest)
    } else {
        ("", mant)
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return parse_f64_str(trimmed, path, label);
    }
    let mut normalized = String::with_capacity(trimmed.len() + 2);
    normalized.push_str(sign);
    if digits.len() <= decimals {
        normalized.push_str("0.");
        for _ in 0..(decimals - digits.len()) {
            normalized.push('0');
        }
        normalized.push_str(digits);
    } else {
        let split = digits.len() - decimals;
        normalized.push_str(&digits[..split]);
        normalized.push('.');
        normalized.push_str(&digits[split..]);
    }
    normalized.push_str(exp_part);
    parse_f64_str(&normalized, path, label)
}

/// Build packed `kapCN` section bytes (`read_kapCN_tables` /
/// `read_one_kapCN_table` in `kap/private/kapcn.f90`).
pub fn build_kapcn_section_bytes(kap_dir: &Path) -> Result<Vec<u8>, KapError> {
    let fcn_path = kap_dir.join("kR_Z_fCN.data");
    let fcn_text = fs::read_to_string(&fcn_path).map_err(|e| {
        KapError::TableIo(format!("failed to read {}: {e}", fcn_path.display()))
    })?;
    let mut rows: Vec<(f64, [f64; 7], [f64; 3])> = Vec::new();
    for line in fcn_text.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        // `kap/private/kapcn.f90:100`: `read(io,'(f7.5,11f9.1)') kapCN_Z(i), kapCN_fC(:,i), kapCN_fN(:,i)`
        let z = parse_kapcn_fixed_f(
            fixed_field(line, 0, 7, &fcn_path, "kapCN Z")?,
            5,
            &fcn_path,
            "kapCN Z",
        )?;
        let mut fcs = [0.0; 7];
        for (i, slot) in fcs.iter_mut().enumerate() {
            *slot = parse_kapcn_fixed_f(
                fixed_field(line, 7 + i * 9, 9, &fcn_path, "kapCN fC")?,
                1,
                &fcn_path,
                "kapCN fC",
            )?;
        }
        let mut fns = [0.0; 3];
        for (i, slot) in fns.iter_mut().enumerate() {
            *slot = parse_kapcn_fixed_f(
                fixed_field(line, 7 + (7 + i) * 9, 9, &fcn_path, "kapCN fN")?,
                1,
                &fcn_path,
                "kapCN fN",
            )?;
        }
        rows.push((z, fcs, fns));
    }
    rows.reverse();

    let mut log_rs = Vec::new();
    let mut log_ts = Vec::new();
    let mut z_payloads = Vec::with_capacity(rows.len());
    for &(z, fcs, fns) in &rows {
        let fname = kapcn_filename(z);
        if fname.is_empty() {
            return Err(KapError::TableIo(format!(
                "unsupported kapCN metallicity Z={z}"
            )));
        }
        let cn_path = kap_dir.join(fname);
        let text = fs::read_to_string(&cn_path).map_err(|e| {
            KapError::TableIo(format!(
                "failed to read {}: {e}",
                cn_path.display()
            ))
        })?;
        let lines: Vec<&str> = text.lines().collect();
        let mut sub_grids = Vec::with_capacity(63);
        let mut idx = 0;
        while idx < lines.len() && sub_grids.len() < 63 {
            let trimmed = lines[idx].trim_start();
            if trimmed.starts_with("log T") {
                if log_rs.is_empty() {
                    // `kap/private/kapcn.f90:199`: `read(io,'(5x,17f7.3)') logR`
                    let n_cols = lines[idx].len().saturating_sub(5).div_ceil(7);
                    let n_lr = n_cols.min(17);
                    for c in 0..n_lr {
                        let raw = fixed_field(
                            lines[idx],
                            5 + c * 7,
                            7,
                            &cn_path,
                            "kapCN logR",
                        )?;
                        log_rs.push(parse_kapcn_fixed_f(
                            raw,
                            3,
                            &cn_path,
                            "kapCN logR",
                        )?);
                    }
                }
                let num_lr = log_rs.len();
                if idx + 18 >= lines.len() {
                    return Err(KapError::TableIo(format!(
                        "truncated kapCN block in {}",
                        cn_path.display()
                    )));
                }
                let mut grid = Vec::with_capacity(num_lr * 18);
                let mut lts = Vec::with_capacity(18);
                for j in 0..18 {
                    // `kap/private/kapcn.f90:201`: `read(io,'(f5.3,17f7.3)') logT(j), table(:,j)`
                    let row_line = lines[idx + 1 + j];
                    lts.push(parse_kapcn_fixed_f(
                        fixed_field(row_line, 0, 5, &cn_path, "kapCN logT")?,
                        3,
                        &cn_path,
                        "kapCN logT",
                    )?);
                    for c in 0..num_lr {
                        let v = parse_kapcn_fixed_f(
                            fixed_field(
                                row_line,
                                5 + c * 7,
                                7,
                                &cn_path,
                                "kapCN log_kap",
                            )?,
                            3,
                            &cn_path,
                            "kapCN log_kap",
                        )?;
                        grid.push(pack_log_kap_i16(
                            v,
                            &cn_path,
                            "kapCN log_kap",
                        )?);
                    }
                }
                if log_ts.is_empty() {
                    log_ts = lts;
                }
                sub_grids.push(grid);
                idx += 19;
            } else {
                idx += 1;
            }
        }
        if sub_grids.len() != 63 {
            return Err(KapError::TableIo(format!(
                "expected 63 kapCN subgrids, found {} in {}",
                sub_grids.len(),
                cn_path.display()
            )));
        }
        z_payloads.push((z, fcs, fns, sub_grids));
    }

    let mut out = Vec::new();
    push_u32(&mut out, z_payloads.len());
    push_u32(&mut out, log_rs.len());
    push_u32(&mut out, log_ts.len());
    for v in log_rs {
        push_f64(&mut out, v);
    }
    for v in log_ts {
        push_f64(&mut out, v);
    }
    for (z, fcs, fns, grids) in z_payloads {
        push_f64(&mut out, z);
        for v in fcs {
            push_f64(&mut out, v);
        }
        for v in fns {
            push_f64(&mut out, v);
        }
        for g in grids {
            for v in g {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Assemble an `FMKAP001` payload buffer from upstream `kap_data` ASCII files
/// and a pre-converted `aesopus_section.bin`.
///
/// # Errors
/// Returns [`KapError::TableIo`] if any upstream table or `aesopus_section.bin`
/// is missing, malformed, or fails validation.
pub fn build_full_kap_tables_bytes(
    kap_dir: &Path,
    aesopus_section_path: &Path,
) -> Result<Vec<u8>, KapError> {
    let mut out = Vec::with_capacity(120_000_000);
    out.extend_from_slice(KAP_FULL_BIN_MAGIC);

    // 1. Fixed-metal & low-T sets (8 standard + Freedman11 = 9 sets)
    push_u32(&mut out, FIXED_PREFIXES.len() + 1);
    for &prefix in FIXED_PREFIXES {
        push_str(&mut out, prefix);
        push_u32(&mut out, FIXED_ZS.len());
        let mut tasks = Vec::with_capacity(126);
        for (iz, &z) in FIXED_ZS.iter().enumerate() {
            for &x_raw in &FIXED_XS[..FIXED_NUM_XS[iz]] {
                let x = if x_raw + z > 1.0 { 1.0 - z } else { x_raw };
                let (fname, _) = create_fname(prefix, false, x, z)?;
                tasks.push((iz, x, z, kap_dir.join(fname)));
            }
        }
        let parsed: Vec<(usize, Vec<u8>)> = tasks
            .into_par_iter()
            .map(|(iz, x, z, p)| Ok((iz, parse_fixed_file_bytes(&p, x, z)?)))
            .collect::<Result<Vec<_>, KapError>>()?;
        let mut pos = 0;
        for (iz, &z) in FIXED_ZS.iter().enumerate() {
            let n_x = FIXED_NUM_XS[iz];
            push_f64(&mut out, z);
            push_u32(&mut out, n_x);
            for _ in 0..n_x {
                out.extend_from_slice(&parsed[pos].1);
                pos += 1;
            }
        }
    }
    // Freedman11
    push_str(&mut out, "lowT_Freedman11");
    push_u32(&mut out, FREEDMAN_ZS.len());
    for &z in &FREEDMAN_ZS {
        let (fname, _) = create_fname("lowT_Freedman11", true, 0.0, z)?;
        let x_bytes = parse_fixed_file_bytes(&kap_dir.join(fname), 0.0, z)?;
        push_f64(&mut out, z);
        push_u32(&mut out, 1);
        out.extend_from_slice(&x_bytes);
    }

    // 2. Type 2 CO sets (gn93_co, gs98_co, a09_co)
    push_u32(&mut out, CO_PREFIXES.len());
    for &prefix in CO_PREFIXES {
        push_str(&mut out, prefix);
        push_u32(&mut out, CO_ZS.len());
        let mut tasks = Vec::with_capacity(40);
        for (iz, &z) in CO_ZS.iter().enumerate() {
            for &x in &CO_XS {
                let fname = format!("{}.data", create_co_fname(prefix, z, x)?);
                tasks.push((iz, x, z, kap_dir.join(fname)));
            }
        }
        let parsed: Vec<(usize, [f64; 4], Vec<u8>)> = tasks
            .into_par_iter()
            .map(|(iz, x, z, p)| {
                let (zf, b) = parse_co_file_bytes(&p, x, z)?;
                Ok((iz, zf, b))
            })
            .collect::<Result<Vec<_>, KapError>>()?;
        let mut pos = 0;
        for &z in &CO_ZS {
            let zf = parsed[pos].1;
            push_f64(&mut out, z);
            for v in zf {
                push_f64(&mut out, v);
            }
            push_u32(&mut out, CO_XS.len());
            for _ in 0..CO_XS.len() {
                out.extend_from_slice(&parsed[pos].2);
                pos += 1;
            }
        }
    }

    // 3. AESOPUS_AGSS09 (pre-converted offline from native float32 HDF5)
    let aes_bytes = read_aesopus_section_bytes(aesopus_section_path)?;
    out.extend_from_slice(&aes_bytes);

    // 4. kapCN
    let cn_bytes = build_kapcn_section_bytes(kap_dir)?;
    out.extend_from_slice(&cn_bytes);

    let _validated = parse_kap_tables(&out)?;
    Ok(out)
}

/// Format the ASCII `.data` and binary `.bin` cache filenames for a
/// fixed-metal or low-$T$ opacity table, matching MESA `load_kap.f90::create_fname`.
pub fn create_fname(
    prefix: &str,
    low_t_freedman11: bool,
    x: f64,
    z: f64,
) -> Result<(String, String), KapError> {
    let zstr = get_output_string(z)?;
    if low_t_freedman11 {
        return Ok((
            format!("{prefix}_z{zstr}.data"),
            format!("{prefix}_z{zstr}.bin"),
        ));
    }
    let xstr = get_output_string(x)?;
    Ok((
        format!("{prefix}_z{zstr}_x{xstr}.data"),
        format!("{prefix}_z{zstr}_x{xstr}.bin"),
    ))
}

/// Resolve the ASCII `.data` filename, source path, cache `.bin` path, and
/// temp cache `.bin` path, matching MESA `load_kap.f90::Get_Filenames`.
pub fn get_filenames(
    prefix: &str,
    low_t_freedman11: bool,
    x: f64,
    z: f64,
    data_dir: &Path,
    kap_cache_dir: &Path,
    kap_temp_cache_dir: &Path,
) -> Result<(String, PathBuf, PathBuf, PathBuf), KapError> {
    let (fname, cache_fname) = create_fname(prefix, low_t_freedman11, x, z)?;
    let filename = data_dir.join(&fname);
    let cache_filename = kap_cache_dir.join(&cache_fname);
    let temp_cache_filename = kap_temp_cache_dir.join(&cache_fname);
    Ok((fname, filename, cache_filename, temp_cache_filename))
}

/// Format the base CO filename stem (`{prefix}_z{Z}_x{X}`), matching MESA
/// `load_co_kap.f90::Create_fname`.
pub fn create_co_fname(
    prefix: &str,
    z: f64,
    x: f64,
) -> Result<String, KapError> {
    let zstr = get_output_string(z)?;
    let xstr = get_output_string(x)?;
    Ok(format!("{prefix}_z{zstr}_x{xstr}"))
}

/// Resolve the CO filename stem, `.data` path, `.bin` cache path, and
/// `.bin` temp cache path, matching MESA `load_co_kap.f90::Get_CO_Filenames`.
pub fn get_co_filenames(
    prefix: &str,
    z: f64,
    x: f64,
    data_dir: &Path,
    kap_cache_dir: &Path,
    kap_temp_cache_dir: &Path,
) -> Result<(String, PathBuf, PathBuf, PathBuf), KapError> {
    let stem = create_co_fname(prefix, z, x)?;
    let filename = data_dir.join(format!("{stem}.data"));
    let cache_filename = kap_cache_dir.join(format!("{stem}.bin"));
    let temp_cache_filename = kap_temp_cache_dir.join(format!("{stem}.bin"));
    Ok((stem, filename, cache_filename, temp_cache_filename))
}
