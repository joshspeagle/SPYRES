//! Upstream `ion_*.data` ASCII header/table parsing, validation, and spline
//! construction (`ionization/private/ion_tables_load.f90`).

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use spyres_interp2d::{interp_mkbicub_db, BicubicBc};
use spyres_math::str_to_double;
use spyres_utils::is_bad;
use spyres_utils::sha256::Sha256Hasher;

use crate::ion_cache::{
    read_ion_cache, validate_ion_data_dir, write_ion_cache,
};
use crate::ion_table_load::{ION_HEADER_TINY, ION_MIN_VERSION};
use crate::{
    IonError, ION_XS, ION_ZS, NUM_ION_VALS, NUM_ION_XS_FOR_Z, NUM_ION_ZS,
};

/// Second header row of an upstream `ion_*.data` table (`Load1_ion_Table`,
/// `ionization/private/ion_tables_load.f90:250-252`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IonAsciiHeader {
    /// Table format version (`version_in`, must be `>= ION_MIN_VERSION = 49`).
    pub version: i64,
    /// Tabulated hydrogen mass fraction `X_in`.
    pub x: f64,
    /// Tabulated metal mass fraction `Z_in`.
    pub z: f64,
    /// Number of $\log_{10} T$ grid points (`num_logTs`).
    pub num_log_ts: usize,
    /// Minimum $\log_{10} T$ (`logT_min`).
    pub log_t_min: f64,
    /// Maximum $\log_{10} T$ (`logT_max`).
    pub log_t_max: f64,
    /// Uniform grid spacing $\Delta\log_{10} T$ (`del_logT`).
    pub del_log_t: f64,
    /// Number of $\log Q$ grid points (`num_logQs`).
    pub num_log_qs: usize,
    /// Minimum $\log Q$ (`logQ_min`).
    pub log_q_min: f64,
    /// Maximum $\log Q$ (`logQ_max`).
    pub log_q_max: f64,
    /// Uniform grid spacing $\Delta\log Q$ (`del_logQ`).
    pub del_log_q: f64,
}

/// Reports a missing or unreadable ionization data file (`check_for_error_in_ion_data`
/// in `ionization/private/ion_tables_load.f90:89-104`).
#[must_use]
pub fn check_for_error_in_ion_data(
    err: &std::io::Error,
    fname: &Path,
) -> IonError {
    IonError::Io(format!(
        "FATAL ERROR: missing or bad ion data ({}): {err}",
        fname.display()
    ))
}

/// Reports an outdated ionization table version requiring data reinstall
/// (`request_user_to_reinstall` in `ionization/private/ion_tables_load.f90:73-86`).
#[must_use]
pub fn request_user_to_reinstall(path: &Path, version: i64) -> IonError {
    IonError::TableParse {
        path: path.display().to_string(),
        detail: format!(
            "header field version = {version} is below min_version = \
             {ION_MIN_VERSION} (reinstall ionization_data)"
        ),
    }
}

/// Reads the first ionization table header (`ION_ZS[0], ION_XS[0]`) to inspect
/// grid sizes and verify version (`ion_read_sizes` in
/// `ionization/private/ion_tables_load.f90:44-70`).
///
/// # Errors
/// Returns [`IonError`] if the file cannot be opened/parsed or its version is
/// below [`ION_MIN_VERSION`].
pub fn ion_read_sizes(
    data_dir: &Path,
    file_prefix: &str,
    z1_suffix: &str,
) -> Result<IonAsciiHeader, IonError> {
    let path = ion_table_filename(
        data_dir,
        file_prefix,
        z1_suffix,
        ION_ZS[0],
        ION_XS[0],
    );
    let file = fs::File::open(&path)
        .map_err(|e| check_for_error_in_ion_data(&e, &path))?;
    let mut lines = BufReader::new(file).lines();
    let _ = lines.next();
    let line = lines
        .next()
        .transpose()
        .map_err(|e| check_for_error_in_ion_data(&e, &path))?
        .ok_or_else(|| IonError::TableParse {
            path: path.display().to_string(),
            detail: "missing header row".to_string(),
        })?;
    let h = parse_ion_header_line(&path, &line)?;
    if h.version < ION_MIN_VERSION {
        return Err(request_user_to_reinstall(&path, h.version));
    }
    Ok(h)
}

/// Read the 11-field header row (second line) of an `ion_*.data` table.
fn read_ion_ascii_header(path: &Path) -> Result<IonAsciiHeader, IonError> {
    let file = fs::File::open(path).map_err(|e| {
        IonError::Io(format!("failed to open {}: {e}", path.display()))
    })?;
    let mut lines = BufReader::new(file).lines();
    let _ = lines.next();
    let line = lines
        .next()
        .transpose()
        .map_err(|e| {
            IonError::Io(format!("failed to read {}: {e}", path.display()))
        })?
        .ok_or_else(|| IonError::TableParse {
            path: path.display().to_string(),
            detail: "missing header row".to_string(),
        })?;
    parse_ion_header_line(path, &line)
}

/// Parse `version X Z num_logTs logT_min logT_max del_logT num_logQs
/// logQ_min logQ_max del_logQ` (`Load1_ion_Table`, matching upstream MESA where
/// header comparisons `abs(X - X_in) > tiny` allow `NaN`).
fn parse_ion_header_line(
    path: &Path,
    line: &str,
) -> Result<IonAsciiHeader, IonError> {
    let err = |detail: String| IonError::TableParse {
        path: path.display().to_string(),
        detail,
    };
    let hdr: Vec<&str> = line.split_whitespace().collect();
    if hdr.len() < 11 {
        return Err(err("incomplete header row".to_string()));
    }
    let int = |idx: usize, label: &str| -> Result<i64, IonError> {
        hdr[idx].parse::<i64>().map_err(|e| {
            err(format!("invalid header field {label} '{}': {e}", hdr[idx]))
        })
    };
    let count = |idx: usize, label: &str| -> Result<usize, IonError> {
        usize::try_from(int(idx, label)?)
            .map_err(|_| err(format!("negative header field {label}")))
    };
    let real = |idx: usize, label: &str| -> Result<f64, IonError> {
        str_to_double(hdr[idx]).map_err(|e| {
            err(format!("invalid header field {label} '{}': {e}", hdr[idx]))
        })
    };
    let h = IonAsciiHeader {
        version: int(0, "version")?,
        x: real(1, "X")?,
        z: real(2, "Z")?,
        num_log_ts: count(3, "num_logTs")?,
        log_t_min: real(4, "logT_min")?,
        log_t_max: real(5, "logT_max")?,
        del_log_t: real(6, "del_logT")?,
        num_log_qs: count(7, "num_logQs")?,
        log_q_min: real(8, "logQ_min")?,
        log_q_max: real(9, "logQ_max")?,
        del_log_q: real(10, "del_logQ")?,
    };
    if h.num_log_ts < 2
        || h.num_log_qs < 2
        || h.del_log_t <= 0.0
        || h.del_log_q <= 0.0
    {
        return Err(err(format!(
            "invalid grid ({} x {}, del_logQ={}, del_logT={})",
            h.num_log_qs, h.num_log_ts, h.del_log_q, h.del_log_t
        )));
    }
    Ok(h)
}

/// One table's `(iz, ix)` slot, path and parsed header.
pub(crate) type IonTableEntry = (usize, usize, PathBuf, IonAsciiHeader);

/// Reads the header of every `ion_*.data` table under `data_dir` and applies
/// the upstream header checks ([`validate_ion_headers`]), returning the table
/// entries and the reference grid.
#[allow(clippy::needless_range_loop)]
pub(crate) fn read_and_validate_ion_headers(
    data_dir: &Path,
    file_prefix: &str,
    z1_suffix: &str,
) -> Result<(Vec<IonTableEntry>, IonAsciiHeader), IonError> {
    validate_ion_data_dir(data_dir, file_prefix, z1_suffix)?;
    let mut entries = Vec::with_capacity(22);
    for iz in 0..NUM_ION_ZS {
        for ix in 0..NUM_ION_XS_FOR_Z[iz] {
            let path = ion_table_filename(
                data_dir,
                file_prefix,
                z1_suffix,
                ION_ZS[iz],
                ION_XS[ix],
            );
            let hdr = read_ion_ascii_header(&path)?;
            entries.push((iz, ix, path, hdr));
        }
    }
    let headers: Vec<(&Path, IonAsciiHeader, f64, f64)> = entries
        .iter()
        .map(|(iz, ix, p, h)| (p.as_path(), *h, ION_ZS[*iz], ION_XS[*ix]))
        .collect();
    let grid = validate_ion_headers(&headers)?;
    Ok((entries, grid))
}

fn validate_single_ion_header(
    path: &Path,
    h: IonAsciiHeader,
    reference: IonAsciiHeader,
    ref_name: &str,
    z_exp: f64,
    x_exp: f64,
) -> Result<(), IonError> {
    let fail = |detail: String| IonError::TableParse {
        path: path.display().to_string(),
        detail,
    };
    if reference.version > h.version {
        return Err(fail(format!(
            "header field version = {} is older than version = {} in {ref_name}",
            h.version, reference.version
        )));
    }
    for (field, got, want) in [
        ("num_logQs", h.num_log_qs, reference.num_log_qs),
        ("num_logTs", h.num_log_ts, reference.num_log_ts),
    ] {
        if got != want {
            return Err(fail(format!(
                "header field {field} = {got} differs from {want} in {ref_name}"
            )));
        }
    }
    for (field, got, want) in [("X", h.x, x_exp), ("Z", h.z, z_exp)] {
        if (want - got).abs() > ION_HEADER_TINY {
            return Err(fail(format!(
                "header field {field} = {got} differs from the expected table mass fraction {want}"
            )));
        }
    }
    for (field, got, want) in [
        ("logT_min", h.log_t_min, reference.log_t_min),
        ("logT_max", h.log_t_max, reference.log_t_max),
        ("del_logT", h.del_log_t, reference.del_log_t),
        ("logQ_min", h.log_q_min, reference.log_q_min),
        ("logQ_max", h.log_q_max, reference.log_q_max),
        ("del_logQ", h.del_log_q, reference.del_log_q),
    ] {
        if (want - got).abs() > ION_HEADER_TINY {
            return Err(fail(format!(
                "header field {field} = {got} differs from {want} in {ref_name}"
            )));
        }
    }
    Ok(())
}

/// Apply the upstream header checks to the 22 tables in load order.
///
/// `entries` holds `(path, header, expected_Z, expected_X)`. The first
/// table supplies the reference version and grid (`ion_read_sizes`,
/// `ionization/private/ion_tables_load.f90:54-69`), whose version must be
/// at least [`ION_MIN_VERSION`]. Every table is then compared with the
/// reference and its expected composition exactly as in `Load1_ion_Table`
/// (`ion_tables_load.f90:259-270`), using [`ION_HEADER_TINY`]. Returns the
/// reference header.
fn validate_ion_headers(
    entries: &[(&Path, IonAsciiHeader, f64, f64)],
) -> Result<IonAsciiHeader, IonError> {
    let (ref_path, reference, _, _) = *entries.first().ok_or_else(|| {
        IonError::Io("no ionization table headers to validate".to_string())
    })?;
    if reference.version < ION_MIN_VERSION {
        return Err(request_user_to_reinstall(ref_path, reference.version));
    }
    let ref_name = ref_path.display().to_string();
    for &(path, h, z_exp, x_exp) in entries {
        validate_single_ion_header(
            path, h, reference, &ref_name, z_exp, x_exp,
        )?;
    }
    Ok(reference)
}

pub(crate) fn compute_ion_dir_sha256(
    data_dir: &Path,
    file_prefix: &str,
    z1_suffix: &str,
) -> Result<String, IonError> {
    validate_ion_data_dir(data_dir, file_prefix, z1_suffix)?;
    let mut hasher = Sha256Hasher::new();
    for (&z, &n_xs) in ION_ZS.iter().zip(NUM_ION_XS_FOR_Z.iter()) {
        for &x in ION_XS.iter().take(n_xs) {
            let p = ion_table_filename(data_dir, file_prefix, z1_suffix, z, x);
            let bytes = fs::read(&p).map_err(|e| {
                IonError::Io(format!("failed to read {}: {e}", p.display()))
            })?;
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
    }
    Ok(hasher.finalize_hex())
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_ion_stem(prefix: &str, z1_suffix: &str, z: f64, x: f64) -> String {
    let setstr = |v: f64| -> String {
        if v > 0.99999 {
            "100".to_string()
        } else if v > 0.09999 {
            let pct = crate::fortran_floor_i32(100.0 * v + 0.5);
            if (0..=99).contains(&pct) {
                format!("{pct:2}")
            } else {
                "**".to_string()
            }
        } else {
            let pct = crate::fortran_floor_i32(100.0 * v + 0.5);
            if (0..=9).contains(&pct) {
                format!("0{pct}")
            } else {
                "0*".to_string()
            }
        }
    };
    let z_str = setstr(z);
    let x_str = setstr(x);
    let suffix = if z_str == "100" { z1_suffix } else { "" };
    format!("{prefix}_{z_str}z{x_str}x{suffix}")
}

/// Format an upstream MESA `ion_*.data` file path (`Get_ion_Table_Filenames`).
///
/// Converts mass fractions `(z, x)` to Fortran `setstr` strings (`"100"` for
/// `v > 0.99999`, `'(i2)'` with `"**"` overflow for `v > 0.09999`, and
/// `'(a,i1)'` `'0'` prefix with `"0*"` overflow otherwise) and appends
/// `z1_suffix` when `z_str == "100"`.
#[must_use]
pub fn ion_table_filename(
    data_dir: &Path,
    prefix: &str,
    z1_suffix: &str,
    z: f64,
    x: f64,
) -> PathBuf {
    let stem = format_ion_stem(prefix, z1_suffix, z, x);
    data_dir.join(format!("{stem}.data"))
}

/// Resolve both the ASCII `.data` path and the Fortran `.bin` cache path for
/// one `(Z, X)` ionization table (`Get_ion_Table_Filenames` in
/// `ionization/private/ion_tables_load.f90:179-218`).
#[must_use]
pub fn get_ion_table_filenames(
    data_dir: &Path,
    cache_dir: &Path,
    prefix: &str,
    z1_suffix: &str,
    z: f64,
    x: f64,
) -> (PathBuf, PathBuf) {
    let stem = format_ion_stem(prefix, z1_suffix, z, x);
    (
        data_dir.join(format!("{stem}.data")),
        cache_dir.join(format!("{stem}.bin")),
    )
}

/// Format a `Load1_ion_Table::failed` ASCII parsing failure (`ionization/private/ion_tables_load.f90:385-394`).
#[must_use]
pub fn load1_ion_failed(
    path: &Path,
    step: &str,
    line_number: usize,
    detail: &str,
) -> IonError {
    IonError::TableParse {
        path: path.display().to_string(),
        detail: format!(
            "Load1_ion_Table failed: {step} line {line_number}: {detail}"
        ),
    }
}

/// Parse lines after the 3-line header of an `ion_*.data` ASCII file and build
/// its 28 not-a-knot bicubic splines.
#[allow(clippy::cast_precision_loss)]
fn parse_ion_ascii_lines<'a>(
    path: &Path,
    mut lines: impl Iterator<Item = &'a str>,
    mut line_number: usize,
    grid: &IonAsciiHeader,
) -> Result<Vec<Vec<f64>>, IonError> {
    let (nq, lq_min, dq) = (grid.num_log_qs, grid.log_q_min, grid.del_log_q);
    let (nt, lt_min, dt) = (grid.num_log_ts, grid.log_t_min, grid.del_log_t);

    let mut raw = vec![vec![0.0_f64; nq * nt]; NUM_ION_VALS];
    for iq in 0..nq {
        for _ in 0..4 {
            let _ = lines.next().ok_or_else(|| {
                load1_ion_failed(
                    path,
                    "skip line",
                    line_number,
                    "unexpected EOF",
                )
            })?;
            line_number += 1;
        }
        for jt in 0..nt {
            let row_str = lines.next().ok_or_else(|| {
                load1_ion_failed(
                    path,
                    "read line",
                    line_number,
                    &format!("unexpected EOF at iQ={iq}, jT={jt}"),
                )
            })?;
            line_number += 1;
            let mut toks = row_str.split_whitespace();
            let _ = toks.next();
            for (v, ch) in raw.iter_mut().enumerate().take(NUM_ION_VALS) {
                let val_str = toks.next().ok_or_else(|| {
                    load1_ion_failed(
                        path,
                        "read tbl",
                        line_number,
                        &format!("short row at iQ={iq}, jT={jt}"),
                    )
                })?;
                let parsed = str_to_double(val_str).map_err(|e| {
                    load1_ion_failed(
                        path,
                        "read tbl",
                        line_number,
                        &format!(
                            "invalid float '{val_str}' var={v} at iQ={iq}, jT={jt}: {e}"
                        ),
                    )
                })?;
                ch[iq * nt + jt] = parsed;
            }
        }
        if iq + 1 < nq {
            for _ in 0..2 {
                let _ = lines.next().ok_or_else(|| {
                    load1_ion_failed(
                        path,
                        "skip line",
                        line_number,
                        "unexpected EOF between Q blocks",
                    )
                })?;
                line_number += 1;
            }
        }
    }

    // Match `Make_ion_Interpolation_Data` (`ion_tables_load.f90:439-445`),
    // which uses `min + i * del` (unlike `do_read`'s sequential recurrence).
    let log_qs: Vec<f64> = (0..nq).map(|i| lq_min + (i as f64) * dq).collect();
    let log_ts: Vec<f64> = (0..nt).map(|j| lt_min + (j as f64) * dt).collect();
    build_table_splines(&log_qs, &log_ts, &raw)
}

/// Load a single `(X, Z)` ionization table, consulting the per-table Fortran
/// sequential `.bin` cache when `use_cache` is true (`Load1_ion_Table` in
/// `ionization/private/ion_tables_load.f90:221-397`).
///
/// Validates header metadata against `reference` and `(x, z)` before reading
/// or building splines, sanitizes non-finite coefficients via
/// [`check_ion_interpolation_data`], and best-effort writes the Fortran `.bin`
/// cache when `use_cache` is true and `cache_path` is provided.
///
/// # Errors
/// Returns [`IonError`] if `data_path` is missing/malformed or fails header
/// checks against `reference`.
pub fn load1_ion_table(
    x: f64,
    z: f64,
    reference: &IonAsciiHeader,
    data_path: &Path,
    cache_path: Option<&Path>,
    use_cache: bool,
) -> Result<Vec<Vec<f64>>, IonError> {
    let text = fs::read_to_string(data_path)
        .map_err(|e| check_for_error_in_ion_data(&e, data_path))?;
    let mut lines = text.lines();
    let _ = lines.next().ok_or_else(|| {
        load1_ion_failed(data_path, "skip header", 0, "missing title row")
    })?;
    let hdr_line = lines.next().ok_or_else(|| {
        load1_ion_failed(data_path, "read header", 1, "missing header row")
    })?;
    let h = parse_ion_header_line(data_path, hdr_line)?;
    let _ = lines.next().ok_or_else(|| {
        load1_ion_failed(data_path, "skip separator", 2, "missing blank row")
    })?;

    validate_single_ion_header(
        data_path,
        h,
        *reference,
        "reference_header",
        z,
        x,
    )?;

    if use_cache {
        if let Some(cp) = cache_path {
            if let Ok(tbl) = read_ion_cache(x, z, reference, cp) {
                return Ok(tbl);
            }
        }
    }

    let tbl = parse_ion_ascii_lines(data_path, lines, 3, reference)?;

    if use_cache {
        if let Some(cp) = cache_path {
            // Upstream `Load1_ion_Table` (`ionization/private/ion_tables_load.f90:351-353`)
            // writes `X_in, Z_in` parsed from the ASCII header alongside `reference` grid metadata.
            let _ = write_ion_cache(h.x, h.z, reference, cp, &tbl);
        }
    }
    Ok(tbl)
}

/// Parse an upstream MESA `ion_*.data` ASCII file and construct its 28
/// not-a-knot bicubic splines (`Load1_ion_Table` +
/// `Make_ion_Interpolation_Data`).
///
/// # Errors
/// Returns [`IonError`] if the file cannot be read, is truncated, or fails
/// bicubic spline construction.
pub(crate) fn parse_ion_ascii_table(
    path: &Path,
    grid: &IonAsciiHeader,
) -> Result<Vec<Vec<f64>>, IonError> {
    let text =
        fs::read_to_string(path).map_err(|e| IonError::Io(e.to_string()))?;
    parse_ion_ascii_lines(path, text.lines().skip(3), 3, grid)
}

/// Zero non-finite fitted spline entries (`Load1_ion_Table::Check_ion_Interpolation_Data`
/// in `ionization/private/ion_tables_load.f90:362-383`).
///
/// For $\log T > 6.8$ and $\log \rho < -10$, spline second derivatives can
/// overflow; upstream replaces `NaN` and `±Inf` values with `0.0`.
pub fn check_ion_interpolation_data(coeffs: &mut [Vec<f64>]) {
    for ch in coeffs.iter_mut() {
        for val in ch.iter_mut() {
            if is_bad(*val) {
                *val = 0.0;
            }
        }
    }
}

/// Construct 28 not-a-knot bicubic splines matching `Make_ion_Interpolation_Data`
/// + `Check_ion_Interpolation_Data`.
///
/// # Errors
/// Returns [`IonError::Interp`] if spline construction fails.
pub fn build_table_splines(
    log_qs: &[f64],
    log_ts: &[f64],
    raw: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, IonError> {
    let mut coeffs = Vec::with_capacity(NUM_ION_VALS);
    for raw_v in raw.iter().take(NUM_ION_VALS) {
        let (c, _, _) = interp_mkbicub_db(
            log_qs,
            log_ts,
            raw_v,
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
            BicubicBc::NotAKnot,
            &[],
        )
        .map_err(|e| IonError::Interp(e.to_string()))?;
        let flat: Vec<f64> = c.into_iter().flatten().collect();
        coeffs.push(flat);
    }
    check_ion_interpolation_data(&mut coeffs);
    Ok(coeffs)
}

#[cfg(test)]
#[path = "unit_tests/inline/ion_ascii.rs"]
mod tests;
