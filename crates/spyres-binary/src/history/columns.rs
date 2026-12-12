// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary history column catalog and recursive `.list` resolver
//! (`binary/private/binary_{private_def,history_specs}.f90` and
//! `binary/defaults/binary_history_columns.list`).

use std::fs;
use std::path::{Path, PathBuf};

use spyres_star::StarError;

use crate::system::system::BinarySystem;

/// Default column width for `binary_history.data`
/// (`(1pes32.16e3, 1x)`, `(i32, 1x)`, `(a32, 1x)` in `binary/defaults/binary_controls.defaults:119-121`).
pub const BINARY_LOG_COL_WIDTH: usize = 32;

/// Default `binary/defaults/binary_history_columns.list` in MESA `26.4.1`
/// (31 active columns, lines `37-131`).
pub const DEFAULT_BINARY_HISTORY_COLUMNS_TEXT: &str = "\
model_number
age
period_days
binary_separation
v_orb_1
v_orb_2
rl_1
rl_2
rl_relative_overflow_1
rl_relative_overflow_2
star_1_mass
star_2_mass
lg_mtransfer_rate
lg_mstar_dot_1
lg_mstar_dot_2
lg_system_mdot_1
lg_system_mdot_2
lg_wind_mdot_1
lg_wind_mdot_2
fixed_xfer_fraction
eff_xfer_fraction
J_orb
Jdot
jdot_mb
jdot_gr
jdot_ml
jdot_ls
jdot_missing_wind
extra_jdot
donor_index
point_mass_index
";

/// All 74 canonical column names defined in `binary_history_column_names_init`
/// (`binary/private/binary_private_def.f90:118-191`).
const CANONICAL_BINARY_HISTORY_COLUMNS: &[&str] = &[
    "model_number",
    "age",
    "donor_index",
    "period_days",
    "period_hr",
    "period_minutes",
    "lg_separation",
    "binary_separation",
    "eccentricity",
    "star_1_radius",
    "star_2_radius",
    "rl_1",
    "rl_2",
    "rl_overflow_1",
    "rl_overflow_2",
    "rl_relative_overflow_1",
    "rl_relative_overflow_2",
    "P_rot_div_P_orb_1",
    "P_rot_div_P_orb_2",
    "lg_t_sync_1",
    "lg_t_sync_2",
    "star_1_mass",
    "lg_star_1_mass",
    "star_2_mass",
    "lg_star_2_mass",
    "sum_of_masses",
    "mass_ratio",
    "obs_mass_ratio",
    "lg_mtransfer_rate",
    "lg_mstar_dot_1",
    "lg_mstar_dot_2",
    "lg_system_mdot_1",
    "lg_system_mdot_2",
    "lg_wind_mdot_1",
    "lg_wind_mdot_2",
    "star_1_div_star_2_mass",
    "delta_star_1_mass",
    "delta_star_2_mass",
    "fixed_xfer_fraction",
    "eff_xfer_fraction",
    "lg_mdot_edd",
    "mdot_edd_eta",
    "lg_accretion_luminosity",
    "bh_spin",
    "v_orb_1",
    "v_orb_2",
    "lg_F_irr",
    "J_orb",
    "J_spin_1",
    "J_spin_2",
    "J_total",
    "Jdot",
    "jdot_mb",
    "jdot_gr",
    "jdot_ml",
    "jdot_ls",
    "jdot_missing_wind",
    "extra_jdot",
    "accretion_mode",
    "acc_am_div_kep_am",
    "edot",
    "edot_tidal",
    "edot_enhance",
    "extra_edot",
    "point_mass_index",
    "ignore_rlof_flag",
    "model_twins_flag",
    "CE_flag",
    "CE_lambda1",
    "CE_lambda2",
    "CE_Ebind1",
    "CE_Ebind2",
    "CE_num1",
    "CE_num2",
];

/// Validated `binary_history_columns.list` column specification (`#163`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryHistoryColumnSpec {
    /// Canonical upstream column name (`binary_private_def.f90:118-191`).
    pub name: &'static str,
}

impl BinaryHistoryColumnSpec {
    /// Canonical header column name.
    #[must_use]
    pub const fn column_name(self) -> &'static str {
        self.name
    }

    /// The column's `bh_*` code, which `binary_photo_write` writes as
    /// `binary_history_column_spec` (`binary/private/binary_private_def.f90:
    /// 28-102`, `binary_photos.f90:136-142`): its position in the upstream
    /// column list, counted from 1.
    #[must_use]
    pub fn spec_code(self) -> i32 {
        CANONICAL_BINARY_HISTORY_COLUMNS
            .iter()
            .position(|n| *n == self.name)
            .and_then(|i| i32::try_from(i + 1).ok())
            .unwrap_or(0)
    }
}

/// Returns the default 31 `binary_history.data` column specs.
#[must_use]
pub fn default_binary_history_specs() -> Vec<BinaryHistoryColumnSpec> {
    parse_binary_history_columns(DEFAULT_BINARY_HISTORY_COLUMNS_TEXT, None)
        .expect("embedded DEFAULT_BINARY_HISTORY_COLUMNS_TEXT must be valid")
}

/// Parses a `binary_history_columns.list` text buffer (`add_binary_history_columns`
/// in `binary/private/binary_history_specs.f90:37-211`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on unknown column names or malformed
/// `include` directives, and [`StarError::IoError`] if an included file cannot
/// be read.
pub fn parse_binary_history_columns(
    text: &str,
    base_dir: Option<&Path>,
) -> Result<Vec<BinaryHistoryColumnSpec>, StarError> {
    let mut out = Vec::new();
    parse_binary_history_columns_rec(text, base_dir, 1, &mut out)?;
    Ok(out)
}

/// Resolves `sys.controls.binary_history_columns_file` (trying local directory
/// `'binary_history_columns.list'` or named path first, then `binary/defaults/`
/// per `binary/private/binary_history_specs.f90:66-78`).
pub fn resolve_binary_history_columns(
    sys: &BinarySystem,
    case_dir: Option<&Path>,
) -> Result<Vec<BinaryHistoryColumnSpec>, StarError> {
    let raw = sys.controls.binary_history_columns_file.trim();
    let target = if raw.is_empty() {
        "binary_history_columns.list"
    } else {
        raw
    };
    if let Some(p) = resolve_binary_col_file_path(target, case_dir) {
        let text = fs::read_to_string(&p).map_err(|e| {
            StarError::IoError(format!("failed to read {}: {e}", p.display()))
        })?;
        return parse_binary_history_columns(&text, p.parent().or(case_dir));
    }
    if target == "binary_history_columns.list" {
        return Ok(default_binary_history_specs());
    }
    Err(StarError::IoError(format!(
        "failed to locate binary_history_columns_file {raw:?}"
    )))
}

fn resolve_binary_col_file_path(
    name: &str,
    base_dir: Option<&Path>,
) -> Option<PathBuf> {
    let p = Path::new(name);
    if p.is_absolute() {
        return p.is_file().then(|| p.to_path_buf());
    }
    if let Some(dir) = base_dir {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
        for anc in dir.ancestors() {
            let d = anc.join("binary").join("defaults").join(name);
            if d.is_file() {
                return Some(d);
            }
        }
        None
    } else {
        p.is_file().then(|| p.to_path_buf())
    }
}

fn push_unique_binary_spec(
    out: &mut Vec<BinaryHistoryColumnSpec>,
    spec: BinaryHistoryColumnSpec,
) {
    if !out.contains(&spec) {
        out.push(spec);
    }
}

fn parse_binary_history_columns_rec(
    text: &str,
    base_dir: Option<&Path>,
    level: usize,
    out: &mut Vec<BinaryHistoryColumnSpec>,
) -> Result<(), StarError> {
    if level > 20 {
        return Err(StarError::InvalidInput(String::from(
            "too many levels of include nesting in binary_history_columns.list",
        )));
    }
    // `binary/private/binary_history_specs.f90:93-130`: read tokens with
    // `utils_lib` `token` until end of file; a name is a column or
    // `include` followed by a string.
    let toks = mesa_list_tokens(text);
    let mut it = toks.into_iter();
    while let Some(tok) = it.next() {
        let ListToken::Name(name) = tok else {
            return Err(StarError::InvalidInput(format!(
                "binary_history_columns.list: expected a name, found {tok:?}"
            )));
        };
        if name == "include" {
            let Some(ListToken::Str(inc)) = it.next() else {
                return Err(StarError::InvalidInput(String::from(
                    "binary_history_columns.list: expected quoted string after include",
                )));
            };
            let inc_trim = inc.trim_end();
            // `binary/private/binary_history_specs.f90:66-78`: empty
            // `include ''` sets `filename = 'binary_history_columns.list'`;
            // upstream tries opening `trim(filename)` in the local directory
            // first and falls back to `binary/defaults/` only on failure.
            let target = if inc_trim.is_empty() {
                "binary_history_columns.list"
            } else {
                inc_trim
            };
            if let Some(inc_path) =
                resolve_binary_col_file_path(target, base_dir)
            {
                let inc_text = fs::read_to_string(&inc_path).map_err(|e| {
                    StarError::IoError(format!(
                        "failed to read included {}: {e}",
                        inc_path.display()
                    ))
                })?;
                parse_binary_history_columns_rec(
                    &inc_text,
                    inc_path.parent().or(base_dir),
                    level + 1,
                    out,
                )?;
            } else if target == "binary_history_columns.list" {
                parse_binary_history_columns_rec(
                    DEFAULT_BINARY_HISTORY_COLUMNS_TEXT,
                    base_dir,
                    level + 1,
                    out,
                )?;
            } else {
                return Err(StarError::IoError(format!(
                    "failed to open included binary_history_columns file {inc_trim:?}"
                )));
            }
            continue;
        }
        // `do1_binary_history_spec` (`binary_history_specs.f90:178-201`):
        // case-insensitive match of `binary_history_column_name`.
        let Some(&canon) = CANONICAL_BINARY_HISTORY_COLUMNS
            .iter()
            .find(|&&c| c.eq_ignore_ascii_case(&name))
        else {
            return Err(StarError::InvalidInput(format!(
                "binary_history_columns.list: bad history list name: {name}"
            )));
        };
        push_unique_binary_spec(out, BinaryHistoryColumnSpec { name: canon });
    }
    Ok(())
}

/// A token of `utils_lib` `token` (`utils/public/utils_lib.f90:560-665`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum ListToken {
    Name(String),
    Str(String),
    /// `(`, `)` or `,`.
    Punct(char),
}

/// Splits `text` as `utils_lib` `token` does: `!` starts a comment, blanks,
/// tabs and `&` separate, `(`, `)` and `,` are single tokens, quotes delimit
/// strings (to the end of the line when unterminated), and any other run up
/// to a blank, `(`, `)` or `,` is a name.
fn mesa_list_tokens(text: &str) -> Vec<ListToken> {
    let mut toks = Vec::new();
    for line in text.lines() {
        let b: Vec<char> = line.chars().collect();
        let n = b.len();
        let mut i = 0;
        while i < n {
            let c = b[i];
            match c {
                '!' => break,
                ' ' | '\t' | '&' => i += 1,
                '(' | ')' | ',' => {
                    toks.push(ListToken::Punct(c));
                    i += 1;
                }
                '"' | '\'' => {
                    let mut j = i + 1;
                    while j < n && b[j] != c {
                        j += 1;
                    }
                    toks.push(ListToken::Str(b[i + 1..j].iter().collect()));
                    i = j + 1;
                }
                _ => {
                    let mut j = i;
                    while j + 1 < n
                        && !matches!(b[j + 1], ' ' | '(' | ')' | ',')
                    {
                        j += 1;
                    }
                    toks.push(ListToken::Name(b[i..=j].iter().collect()));
                    i = j + 1;
                }
            }
        }
    }
    toks
}
