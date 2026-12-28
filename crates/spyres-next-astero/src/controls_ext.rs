// SPDX-License-Identifier: GPL-3.0-or-later
//! Accessors for `pub(crate)` indexed parameter and constraint arrays on
//! [`AsteroSearchControls`] via its public `format_namelist` representation,
//! keeping `crates/spyres-astero` completely untouched.

use spyres_astero::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, AsteroSearchParam, SpectroConstraint,
    MAX_CONSTRAINTS,
};

fn parse_indexed_key<'a>(
    line: &'a str,
    prefix: &str,
) -> Option<(usize, &'a str)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix(prefix)?.strip_prefix('(')?;
    let (idx_str, rhs) = rest.split_once(")=").or_else(|| {
        let (idx_str, after) = rest.split_once(')')?;
        let rhs = after.trim_start().strip_prefix('=')?;
        Some((idx_str, rhs))
    })?;
    let idx_1based: usize = idx_str.trim().parse().ok()?;
    if idx_1based == 0 || idx_1based > MAX_CONSTRAINTS {
        return None;
    }
    Some((idx_1based - 1, rhs.trim()))
}

fn unquote_fortran(s: &str) -> String {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix('\'').and_then(|x| x.strip_suffix('\''))
    {
        return inner.replace("''", "'");
    }
    if let Some(inner) = t.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        return inner.replace("\"\"", "\"");
    }
    t.to_owned()
}

fn parse_fortran_bool(s: &str) -> Option<bool> {
    let low = s.trim().to_ascii_lowercase();
    match low.as_str() {
        ".true." | "true" | "t" => Some(true),
        ".false." | "false" | "f" => Some(false),
        _ => None,
    }
}

fn parse_fortran_f64(s: &str) -> Option<f64> {
    s.trim().replace(['D', 'd'], "e").parse::<f64>().ok()
}

/// Extracts `(constraint_names, indexed_constraints)` from `ctrl` via
/// [`AsteroSearchControls::format_namelist`].
#[must_use]
pub fn extract_constraints(
    ctrl: &AsteroSearchControls,
) -> (
    [String; MAX_CONSTRAINTS],
    [SpectroConstraint; MAX_CONSTRAINTS],
) {
    let mut names: [String; MAX_CONSTRAINTS] =
        std::array::from_fn(|_| String::new());
    let mut items = [SpectroConstraint::default(); MAX_CONSTRAINTS];
    for line in ctrl.format_namelist().lines() {
        if let Some((i, rhs)) = parse_indexed_key(line, "constraint_name") {
            names[i] = unquote_fortran(rhs);
        } else if let Some((i, rhs)) =
            parse_indexed_key(line, "constraint_target")
        {
            if let Some(v) = parse_fortran_f64(rhs) {
                items[i].target = v;
            }
        } else if let Some((i, rhs)) =
            parse_indexed_key(line, "constraint_sigma")
        {
            if let Some(v) = parse_fortran_f64(rhs) {
                items[i].sigma = v;
            }
        } else if let Some((i, rhs)) =
            parse_indexed_key(line, "include_constraint_in_chi2_spectro")
        {
            if let Some(b) = parse_fortran_bool(rhs) {
                items[i].include = b;
            }
        } else if let Some((i, rhs)) =
            parse_indexed_key(line, "sigmas_coeff_for_constraint_limit")
        {
            if let Some(v) = parse_fortran_f64(rhs) {
                items[i].sigmas_coeff = v;
            }
        }
    }
    (names, items)
}

/// Extracts `(param_names, indexed_params)` from `ctrl` via
/// [`AsteroSearchControls::format_namelist`].
#[must_use]
pub fn extract_params(
    ctrl: &AsteroSearchControls,
) -> (
    [String; MAX_CONSTRAINTS],
    [AsteroSearchParam; MAX_CONSTRAINTS],
) {
    let mut names: [String; MAX_CONSTRAINTS] =
        std::array::from_fn(|_| String::new());
    let mut items = [AsteroSearchParam::fixed(0.0); MAX_CONSTRAINTS];
    for line in ctrl.format_namelist().lines() {
        if let Some((i, rhs)) = parse_indexed_key(line, "param_name") {
            names[i] = unquote_fortran(rhs);
        } else if let Some((i, rhs)) = parse_indexed_key(line, "vary_param") {
            if let Some(b) = parse_fortran_bool(rhs) {
                items[i].vary = b;
            }
        } else if let Some((i, rhs)) = parse_indexed_key(line, "first_param") {
            if let Some(v) = parse_fortran_f64(rhs) {
                items[i].first = v;
            }
        } else if let Some((i, rhs)) = parse_indexed_key(line, "min_param") {
            if let Some(v) = parse_fortran_f64(rhs) {
                items[i].min = v;
            }
        } else if let Some((i, rhs)) = parse_indexed_key(line, "max_param") {
            if let Some(v) = parse_fortran_f64(rhs) {
                items[i].max = v;
            }
        } else if let Some((i, rhs)) = parse_indexed_key(line, "delta_param") {
            if let Some(v) = parse_fortran_f64(rhs) {
                items[i].delta = v;
            }
        }
    }
    (names, items)
}

/// Field-by-field equality helper for [`AsteroParamSet`], which does not
/// implement `PartialEq` in `spyres-astero`.
#[must_use]
pub fn param_set_eq(a: &AsteroParamSet, b: &AsteroParamSet) -> bool {
    a.initial_mass == b.initial_mass
        && a.initial_y == b.initial_y
        && a.initial_feh == b.initial_feh
        && a.alpha == b.alpha
        && a.f_ov == b.f_ov
        && a.my_param1 == b.my_param1
        && a.my_param2 == b.my_param2
        && a.my_param3 == b.my_param3
}
