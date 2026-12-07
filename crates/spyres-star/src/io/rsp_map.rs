// SPDX-License-Identifier: GPL-3.0-or-later
//! `RSP` 3D map column parser, resolver, and ASCII formatter
//! (`read_map_specs` and `add_to_map` in `star/private/rsp.f90:500-637`).

use std::fmt::Write as _;

use spyres_chem::{category_id, NuclideCatalog};
use spyres_schema::strip_fortran_comment;

use crate::controls::StarError;
use crate::io::history::MesaCellValue;
use crate::io::profile::columns::match_profile_scalar;
use crate::io::profile::eval::{eval_profile_scalar, ProfilePrefixCache};
use crate::io::profile::ProfileColumnSpec;
use crate::io::report::{iso_slot_for_chem_id, StepReportContext};
use crate::state::model::StarModel;

/// Maximum column count permitted in `RSP_map_columns_filename`
/// (`max_map_cols = 200` in `star/private/rsp_def.f90:119`).
pub const MAX_RSP_MAP_COLS: usize = 200;

/// Single resolved column in `RSP` 3D map output (`read_map_specs` and
/// `add_to_map` in `star/private/rsp.f90:500-637`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RspMapColumn {
    /// Built-in scalar, nuclide, or reaction-category profile column.
    Builtin(ProfileColumnSpec),
    /// Index into `StarExtras::extra_profile_columns` (`get_profile_id`,
    /// `star/private/profile_getval.f90:239-243`).
    Extra(usize),
}

fn resolve_single_map_token(
    tok: &str,
    cat: &NuclideCatalog,
    extra_col_names: &[&str],
) -> Option<RspMapColumn> {
    if let Some(canon) = match_profile_scalar(tok) {
        return Some(RspMapColumn::Builtin(ProfileColumnSpec::Scalar(canon)));
    }
    let low = tok.to_ascii_lowercase();
    if let Some(cid) = cat.get_nuclide_index(&low) {
        let canon = cat
            .get_by_id(cid)
            .map_or_else(|| low.clone(), |n| n.name.clone());
        return Some(RspMapColumn::Builtin(ProfileColumnSpec::Nuclide(
            cid, canon,
        )));
    }
    let rc = category_id(&low);
    if rc > 0 {
        return Some(RspMapColumn::Builtin(ProfileColumnSpec::CategoryEps(rc)));
    }
    extra_col_names
        .iter()
        .position(|&name| name == tok)
        .map(RspMapColumn::Extra)
}

/// Parses `RSP_map_columns_filename` tokens into ordered `(name, spec)` pairs
/// (`read_map_specs` in `star/private/rsp.f90:571-637`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any token is unknown or the list
/// exceeds [`MAX_RSP_MAP_COLS`].
pub fn parse_rsp_map_columns(
    text: &str,
    extra_col_names: &[&str],
) -> Result<(Vec<String>, Vec<RspMapColumn>), StarError> {
    let cat = NuclideCatalog::builtin_ref();
    let mut names = Vec::new();
    let mut cols = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let (code, _) = strip_fortran_comment(raw_line);
        if code.is_empty() {
            continue;
        }
        for tok in code.split_whitespace() {
            let Some(col) = resolve_single_map_token(tok, cat, extra_col_names)
            else {
                return Err(StarError::InvalidInput(format!(
                    "map_columns.list line {line_no}: unsupported or unknown profile column {tok:?}"
                )));
            };
            if cols.len() >= MAX_RSP_MAP_COLS {
                return Err(StarError::InvalidInput(format!(
                    "map_columns.list exceeded max_map_cols ({MAX_RSP_MAP_COLS})"
                )));
            }
            names.push(tok.to_owned());
            cols.push(col);
        }
    }
    Ok((names, cols))
}

/// Resolves cached `RSP_map_columns_filename` names against built-in profile
/// columns and the current step's `extra_profile_columns`
/// (`star/private/rsp.f90:607-624`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if a cached column name cannot be resolved.
pub fn resolve_rsp_map_column_names(
    names: &[String],
    extra_col_names: &[&str],
) -> Result<Vec<RspMapColumn>, StarError> {
    let cat = NuclideCatalog::builtin_ref();
    let mut cols = Vec::with_capacity(names.len());
    for name in names {
        let col = resolve_single_map_token(name, cat, extra_col_names)
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "map column {name:?} is not a supported profile or extra column"
                ))
            })?;
        cols.push(col);
    }
    Ok(cols)
}

/// `(1x,d18.10)` of `add_to_map` (`star/private/rsp.f90:538-556`), which
/// writes `get_profile_val` unchanged (no `is_bad -> 1d99` substitution as in
/// `profile.f90:890`): gfortran prints a NaN as `NaN` and an infinity as
/// `Infinity` or `-Infinity`, right-justified in 18 columns (#907, #1491).
fn write_mesa_d18_10(out: &mut String, x: f64) {
    if !x.is_finite() {
        let tok = if x.is_nan() {
            "NaN"
        } else if x < 0.0 {
            "-Infinity"
        } else {
            "Infinity"
        };
        let _ = write!(out, "{tok:>18}");
        return;
    }
    let v = if x == 0.0 { 0.0 } else { x };
    let mut raw = String::with_capacity(24);
    let _ = write!(raw, "{v:.10E}");
    let tok = if let Some((mant, exp_s)) = raw.split_once('E') {
        let exp: i32 = exp_s.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        let abs_exp = exp.unsigned_abs();
        if abs_exp < 100 {
            format!("{mant}E{sign}{abs_exp:02}")
        } else {
            format!("{mant}E{sign}{abs_exp}")
        }
    } else {
        raw
    };
    for _ in 0..18_usize.saturating_sub(tok.len()) {
        out.push(' ');
    }
    out.push_str(&tok);
}

/// Formats the two-line MESA `map.data` header (`add_to_map` in
/// `star/private/rsp.f90:522-531`).
#[must_use]
pub fn format_rsp_map_header(col_names: &[String]) -> String {
    let mut out = String::with_capacity((col_names.len() + 2) * 40);
    let _ = write!(out, "{:>18} {:>4}", 1_usize, 2_usize);
    for idx in 1..=col_names.len() {
        let _ = write!(out, " {:>18}", idx + 2);
    }
    out.push('\n');
    let _ = write!(out, "{:>18} {:>4}", "phase", "zone");
    for name in col_names {
        let _ = write!(out, " {:>18}", name.trim());
    }
    out.push('\n');
    out
}

/// Evaluates and formats one step's zone rows for `RSP_write_map`
/// (`add_to_map` in `star/private/rsp.f90:538-556`).
///
/// # Errors
/// [`StarError::InvalidInput`] when [`StepReportContext::compute_checked`] rejects an unmeasured `RSP`
/// `burn_zone_mass` read (`#991`).
pub fn format_rsp_map_rows(
    model: &StarModel,
    cols: &[RspMapColumn],
    extra_cols: &[(String, Vec<f64>)],
    zone_interval: usize,
    ibotom: usize,
    phase: f64,
) -> Result<String, StarError> {
    let nz = model.nz;
    let stride = zone_interval.max(1);
    let mut builtin_specs = Vec::with_capacity(cols.len());
    let mut nuclide_slots = Vec::with_capacity(cols.len());
    for col in cols {
        match col {
            RspMapColumn::Builtin(sp) => {
                builtin_specs.push(sp.clone());
                let slot = match sp {
                    ProfileColumnSpec::Nuclide(cid, _)
                    | ProfileColumnSpec::LogNuclide(cid, _) => {
                        iso_slot_for_chem_id(model, *cid)
                    }
                    _ => None,
                };
                nuclide_slots.push(slot);
            }
            RspMapColumn::Extra(_) => nuclide_slots.push(None),
        }
    }
    let ctx = StepReportContext::compute_checked(model)?;
    let prefixes = ProfilePrefixCache::build(model, &ctx, &builtin_specs);
    let mut out =
        String::with_capacity((nz / stride + 1) * (cols.len() * 19 + 25));

    for k in (1..=nz).step_by(stride) {
        let i_smolec = nz + 1 - k;
        if i_smolec > ibotom && i_smolec < nz {
            let kk = k - 1;
            write_mesa_d18_10(&mut out, phase);
            let _ = write!(out, " {k:>4}");
            for (col, &slot) in cols.iter().zip(&nuclide_slots) {
                let v = match col {
                    RspMapColumn::Builtin(ProfileColumnSpec::Scalar(name)) => {
                        match eval_profile_scalar(
                            name, model, &ctx, &prefixes, kk,
                        ) {
                            MesaCellValue::Int(iv) => iv as f64,
                            MesaCellValue::Float(fv) => fv,
                        }
                    }
                    RspMapColumn::Builtin(ProfileColumnSpec::Nuclide(_, _)) => {
                        slot.map_or(0.0, |j| model.cell_xa(kk)[j])
                    }
                    RspMapColumn::Builtin(ProfileColumnSpec::CategoryEps(
                        cid,
                    )) => model
                        .aux
                        .eps_nuc_categories
                        .get(kk)
                        .map_or(0.0, |c| c[cid - 1]),
                    RspMapColumn::Builtin(_) => 0.0,
                    RspMapColumn::Extra(idx) => extra_cols
                        .get(*idx)
                        .and_then(|(_, vals)| vals.get(kk).copied())
                        .unwrap_or(f64::NAN),
                };
                out.push(' ');
                write_mesa_d18_10(&mut out, v);
            }
            out.push('\n');
        }
    }
    Ok(out)
}

#[cfg(test)]
mod d18_10_tests {
    use super::write_mesa_d18_10;

    /// A non-finite value is written as gfortran's `d18.10` writes it, not
    /// as `-1.0E+99` (`star/private/rsp.f90:538-556`).
    #[test]
    fn non_finite_values_print_as_gfortran_d18_10_does() {
        let fmt = |x: f64| {
            let mut s = String::new();
            write_mesa_d18_10(&mut s, x);
            s
        };
        assert_eq!(
            fmt(f64::from_bits(0x7FF4_0000_0000_0000)),
            format!("{:>18}", "NaN")
        );
        assert_eq!(fmt(f64::INFINITY), format!("{:>18}", "Infinity"));
        assert_eq!(fmt(f64::NEG_INFINITY), format!("{:>18}", "-Infinity"));
        assert_eq!(fmt(1.5), "  1.5000000000E+00");
    }
}
