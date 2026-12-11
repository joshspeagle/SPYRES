// SPDX-License-Identifier: GPL-3.0-or-later
//! gfortran list-directed output and the external units that
//! `mtx/private/DGBSVX_wrapper.f90` opens for its diagnostic dumps.
//!
//! The list-directed `real(dp)` field reproduces GNU Fortran 15.2.0
//! (MESA SDK `x86_64-linux-26.6.1`, `-fno-sign-zero`) as recorded in
//! `benchmarks/fortran_mesa/list_directed_real/expected.txt` (`#1022`).

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

/// One list-directed `real(dp)` item including its leading separator blank
/// (26 characters): `F` editing with 17 significant digits and 5 trailing
/// blanks for magnitudes in `[0.1, 1e17)` and zero (unsigned under
/// `-fno-sign-zero`), otherwise `d.ddddddddddddddddE+ddd` right-aligned.
#[must_use]
pub fn list_directed_real(val: f64) -> String {
    if val.is_nan() {
        return format!("{:>26}", "NaN");
    }
    if val.is_infinite() {
        return format!(
            "{:>26}",
            if val < 0.0 { "-Infinity" } else { "Infinity" }
        );
    }
    if val == 0.0 {
        return format!("{:>21}     ", format!("0.{}", "0".repeat(16)));
    }
    let sign = if val < 0.0 { "-" } else { "" };
    let sci = format!("{:.16e}", val.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let exp_i: i32 = exp.parse().unwrap_or(0);
    if exp_i == -1 {
        return format!("{:>21}     ", format!("{sign}0.{digits}"));
    }
    if (0..=16).contains(&exp_i) {
        let int_len = usize::try_from(exp_i + 1).unwrap_or(1);
        let (head, tail) = digits.split_at(int_len);
        return format!("{:>21}     ", format!("{sign}{head}.{tail}"));
    }
    let exp_sign = if exp_i < 0 { '-' } else { '+' };
    format!(
        "{:>26}",
        format!(
            "{sign}{}.{}E{exp_sign}{:03}",
            &digits[..1],
            &digits[1..],
            exp_i.unsigned_abs()
        )
    )
}

/// One list-directed default `integer` item including its separator
/// (12 characters).
#[must_use]
pub fn list_directed_int(val: i64) -> String {
    format!("{val:>12}")
}

/// The file each external unit number is connected to, process-wide, as in
/// the Fortran runtime. `DGBSVX_wrapper.f90` opens units 10-12 without ever
/// closing them, so a later `open` of the same file on the same unit keeps
/// the current position and appends, while connecting a unit to a different
/// file starts that file afresh (the first sequential write truncates it).
fn units() -> &'static Mutex<HashMap<i32, (String, File)>> {
    static UNITS: OnceLock<Mutex<HashMap<i32, (String, File)>>> =
        OnceLock::new();
    UNITS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `open(unit=unit, file=file)` with the default `status='unknown'`.
///
/// # Errors
///
/// The I/O error of creating the file (a Fortran runtime error upstream).
pub fn fortran_open(unit: i32, file: &str) -> std::io::Result<()> {
    let mut map = units()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((name, _)) = map.get(&unit) {
        if name == file {
            return Ok(());
        }
    }
    let f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(file)?;
    map.insert(unit, (file.to_string(), f));
    Ok(())
}

/// `write(unit, *)` of one already formatted list-directed record.
///
/// # Errors
///
/// The I/O error of the write, or an error for an unconnected unit.
pub fn fortran_write_record(unit: i32, record: &str) -> std::io::Result<()> {
    let mut map = units()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some((_, f)) = map.get_mut(&unit) else {
        return Err(std::io::Error::other("unit not connected"));
    };
    f.write_all(record.as_bytes())?;
    f.write_all(b"\n")
}
