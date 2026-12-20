// SPDX-License-Identifier: GPL-3.0-or-later
//! `RSP` 3D map column parser, resolver, and ASCII formatter
//! (`read_map_specs` and `add_to_map` in `star/private/rsp.f90:500-637`).

use std::fmt::Write as _;

use spyres_chem::{rates_category_id, NuclideCatalog};
use spyres_utils::{Token, Tokenizer};

use crate::controls::StarError;
use crate::io::history::MesaCellValue;
use crate::io::profile::columns::match_profile_scalar;
use crate::io::profile::eval::{eval_profile_scalar, ProfilePrefixCache};
use crate::io::profile::ProfileColumnSpec;
use crate::io::report::{iso_slot_for_chem_id, StepReportContext};
use crate::io::star_profile_def::{
    do_get_profile_id, profile_column_names_init, ProfileColumnRegistry,
};
use crate::state::model::StarModel;

/// Maximum column count permitted in `RSP_map_columns_filename`
/// (`max_map_cols = 200` in `star/private/rsp_def.f90:119`).
pub const MAX_RSP_MAP_COLS: usize = 200;

/// `strlen` (`const/public/const_def.f90:37`), the length of
/// `read_map_specs`'s `buffer` and `string` (`star/private/rsp.f90:579`).
const STRLEN: usize = 256;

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

/// Names `do1_profile_spec` follows with a second token
/// (`star/private/profile_getval.f90:96-157`). `get_profile_id` hands it a
/// buffer holding only the one name (`:228-232`), so the second `token`
/// call finds none and sets `ierr = -1`, and the name can then match only
/// an extra profile column (`:237-245`).
const TWO_TOKEN_PROFILE_KEYWORDS: [&str; 17] = [
    "xadot",
    "xaprev",
    "ionization",
    "typical_charge",
    "edv",
    "extra_diffusion_factor",
    "v_rad",
    "log_g_rad",
    "log_concentration",
    "diffusion_dX",
    "diffusion_D",
    "log",
    "eps_neu_rate",
    "eps_nuc_rate",
    "screened_rate",
    "raw_rate",
    "extra",
];

/// `get_profile_id(s, string)` for one map column name
/// (`star/private/profile_getval.f90:219-246`), in its order: a built-in
/// column through `do_get_profile_id` (lower-cased lookup,
/// `star/private/star_profile_def.f90:1441-1450`), then the exact-case
/// `chem_get_iso_id` and `rates_category_id` of the `case default` branch
/// (`profile_getval.f90:159-176`), then an exact match against the extra
/// profile column names. `Ok(None)` is upstream's `-1`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for a built-in upstream profile column
/// that the port's profile evaluator does not cover.
fn resolve_single_map_token(
    tok: &str,
    cat: &NuclideCatalog,
    reg: &ProfileColumnRegistry,
    extra_col_names: &[&str],
) -> Result<Option<RspMapColumn>, StarError> {
    if do_get_profile_id(reg, tok) > 0 {
        return match match_profile_scalar(tok.trim_end_matches(' ')) {
            Some(canon) => Ok(Some(RspMapColumn::Builtin(
                ProfileColumnSpec::Scalar(canon),
            ))),
            None => Err(StarError::InvalidInput(format!(
                "map column <{tok}> is an upstream profile column that the \
                 profile evaluator does not support \
                 (star/private/profile_getval.f90:219-246)"
            ))),
        };
    }
    if !TWO_TOKEN_PROFILE_KEYWORDS.contains(&tok) {
        if let Some(cid) = cat.get_nuclide_index(tok) {
            let canon = cat
                .get_by_id(cid)
                .map_or_else(|| tok.to_owned(), |n| n.name.clone());
            return Ok(Some(RspMapColumn::Builtin(
                ProfileColumnSpec::Nuclide(cid, canon),
            )));
        }
        let rc = rates_category_id(tok);
        if rc > 0 {
            return Ok(Some(RspMapColumn::Builtin(
                ProfileColumnSpec::CategoryEps(rc),
            )));
        }
    }
    Ok(extra_col_names
        .iter()
        .position(|&name| name == tok)
        .map(RspMapColumn::Extra))
}

/// Parses `RSP_map_columns_filename` into ordered `(name, spec)` pairs
/// (`read_map_specs` in `star/private/rsp.f90:571-637`): `token` with
/// `character (len=strlen)` buffer and string (`strlen = 256`,
/// `const/public/const_def.f90:37`) until `eof_token`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for a token that is not a name
/// (`:600-605`), a name `get_profile_id` cannot resolve (`:606-613`), or more
/// than [`MAX_RSP_MAP_COLS`] columns (`:614-620`).
pub fn parse_rsp_map_columns(
    text: &str,
    filename: &str,
    extra_col_names: &[&str],
) -> Result<(Vec<String>, Vec<RspMapColumn>), StarError> {
    let cat = NuclideCatalog::builtin_ref();
    let reg = profile_column_names_init()?;
    let mut names = Vec::new();
    let mut cols = Vec::new();
    let mut tok = Tokenizer::with_lengths(text, STRLEN, STRLEN);
    loop {
        let string = match tok.next_token() {
            Token::Eof => break,
            Token::Name(string) => string,
            _ => {
                return Err(StarError::InvalidInput(format!(
                    "error reading map columns list {filename} \
                     (star/private/rsp.f90:600-605)"
                )));
            }
        };
        let Some(col) =
            resolve_single_map_token(&string, cat, &reg, extra_col_names)?
        else {
            return Err(StarError::InvalidInput(format!(
                "error: <{string}> in map columns is not in your profile list \
                 (star/private/rsp.f90:606-613)"
            )));
        };
        if cols.len() >= MAX_RSP_MAP_COLS {
            return Err(StarError::InvalidInput(format!(
                "error: {filename} has too many map columns; the max is \
                 currently fixed at {MAX_RSP_MAP_COLS} \
                 (star/private/rsp.f90:614-620)"
            )));
        }
        names.push(string);
        cols.push(col);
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
    let reg = profile_column_names_init()?;
    let mut cols = Vec::with_capacity(names.len());
    for name in names {
        let col = resolve_single_map_token(name, cat, &reg, extra_col_names)?
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "map column {name:?} is not a supported profile or extra column"
                ))
            })?;
        cols.push(col);
    }
    Ok(cols)
}

/// `d18.10` as gfortran writes it in `add_to_map`
/// (`star/private/rsp.f90:543-548`), which writes `get_profile_val`
/// unchanged (no `is_bad -> 1d99` substitution as in `star/private/profile.f90:890`).
///
/// A finite value is `0.` and ten digits, correctly rounded with ties to
/// even, then the exponent: `D+ee` or `D-ee` when $|e| \le 99$, and `+eee`
/// or `-eee` (no letter) beyond. Zero is `0.0000000000D+00` with no sign for
/// $-0$, because MESA compiles with `-fno-sign-zero`
/// (`utils/makefile_header:132`). A NaN of either sign is `NaN` and an
/// infinity `Infinity` or `-Infinity`. Every field is right-justified in 18
/// columns (#907, #1491). The expected values come from the SDK compiler
/// (`benchmarks/fortran_mesa/rsp_map_d18_10_oracle/`).
fn write_mesa_d18_10(out: &mut String, x: f64) {
    let tok = if x.is_nan() {
        String::from("NaN")
    } else if x.is_infinite() {
        String::from(if x < 0.0 { "-Infinity" } else { "Infinity" })
    } else if x == 0.0 {
        String::from("0.0000000000D+00")
    } else {
        // `d.ddddddddde<n>`: ten significant digits of |x|, exactly rounded.
        let sci = format!("{:.9e}", x.abs());
        let (mant, exp_s) = sci
            .split_once('e')
            .expect("Rust's `{:e}` output always has an exponent");
        let digits: String =
            mant.chars().filter(char::is_ascii_digit).collect();
        let exp = exp_s
            .parse::<i32>()
            .expect("Rust's `{:e}` exponent is an integer")
            + 1;
        let sign = if x < 0.0 { "-" } else { "" };
        let exp_sign = if exp < 0 { '-' } else { '+' };
        let abs_exp = exp.unsigned_abs();
        if abs_exp <= 99 {
            format!("{sign}0.{digits}D{exp_sign}{abs_exp:02}")
        } else {
            format!("{sign}0.{digits}{exp_sign}{abs_exp:03}")
        }
    };
    let _ = write!(out, "{tok:>18}");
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
/// `burn_zone_mass` read (`#991`), or when `v_div_csound` / `dr_div_csound`
/// is requested before `do_report` has stored it.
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
    let prefixes = ProfilePrefixCache::build(model, &ctx, &builtin_specs)?;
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
                    // `get_profile_val` returns stored `s% v_div_csound(k)`
                    // (`profile_getval.f90:981-984`, set by `report.f90:316`).
                    RspMapColumn::Builtin(ProfileColumnSpec::Scalar(name))
                        if matches!(*name, "v_div_csound" | "v_div_cs") =>
                    {
                        crate::io::profile::eval::read_stored_v_div_csound(
                            model, kk,
                        )?
                    }
                    RspMapColumn::Builtin(ProfileColumnSpec::Scalar(name)) => {
                        match eval_profile_scalar(
                            name, model, &ctx, &prefixes, kk,
                        )? {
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
                    RspMapColumn::Extra(idx) => {
                        let (_, vals) =
                            extra_cols.get(*idx).ok_or_else(|| {
                                StarError::InvalidInput(format!(
                                    "format_rsp_map_rows: missing extra \
                                     profile column index {idx} (len {}); \
                                     upstream get_profile_val indexes \
                                     extra_profile_col_vals unchecked \
                                     (star/private/profile_getval.f90:254-257; \
                                     #169, #1974)",
                                    extra_cols.len()
                                ))
                            })?;
                        *vals.get(kk).ok_or_else(|| {
                            StarError::InvalidInput(format!(
                                "format_rsp_map_rows: extra profile column \
                                 {idx} length {} is shorter than zone index \
                                 {k}; upstream get_profile_val indexes \
                                 extra_profile_col_vals unchecked \
                                 (star/private/profile_getval.f90:254-257; \
                                 #169, #1974)",
                                vals.len()
                            ))
                        })?
                    }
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
mod read_map_specs_tests {
    use super::{parse_rsp_map_columns, RspMapColumn};
    use crate::io::profile::ProfileColumnSpec;

    /// Names are read with upstream's tokenizer until `eof_token`; comments
    /// after `!` and blank lines are skipped (`star/private/rsp.f90:596-624`).
    #[test]
    fn read_map_specs_reads_names_and_skips_comments() {
        let text = "! map columns\n\nlogT\n  logRho ! trailing\n";
        let (names, cols) =
            parse_rsp_map_columns(text, "map_columns.list", &[])
                .expect("two names");
        assert_eq!(names, vec!["logT", "logRho"]);
        assert_eq!(cols.len(), 2);
    }

    /// A quoted string is a `string_token`, not a `name_token`, and stops
    /// the read (`star/private/rsp.f90:600-605`).
    #[test]
    fn read_map_specs_rejects_a_token_that_is_not_a_name() {
        let err = parse_rsp_map_columns("'logT'\n", "map_columns.list", &[])
            .expect_err("string token");
        assert!(err.to_string().contains("rsp.f90:600-605"), "{err}");
    }

    /// A name `get_profile_id` cannot resolve stops the read
    /// (`star/private/rsp.f90:606-613`); an extra profile column resolves.
    #[test]
    fn read_map_specs_rejects_unknown_names_and_accepts_extra_columns() {
        let err = parse_rsp_map_columns("no_such_column\n", "m", &[])
            .expect_err("unknown");
        assert!(err.to_string().contains("rsp.f90:606-613"), "{err}");
        // Trailing tab is kept inside the token by Fortran `token` and must
        // fail in `do_get_profile_id` (`rsp.f90:606-613`) rather than
        // falling through to `profile_getval` (`#1804`).
        let tab_err = parse_rsp_map_columns("zone\t\n", "m", &[])
            .expect_err("trailing tab rejected at do_get_profile_id");
        assert!(tab_err.to_string().contains("rsp.f90:606-613"), "{tab_err}");
        let (names, _) =
            parse_rsp_map_columns("my_extra\n", "m", &["my_extra"])
                .expect("extra column");
        assert_eq!(names, vec!["my_extra"]);
    }

    /// `do_get_profile_id` lower-cases the name before its lookup
    /// (`star/private/star_profile_def.f90:1447`), so a built-in column
    /// resolves in any case.
    #[test]
    fn read_map_specs_resolves_builtin_columns_in_any_case() {
        let (_, cols) = parse_rsp_map_columns("Temperature\nXQ\n", "m", &[])
            .expect("built-in columns");
        assert_eq!(
            cols,
            vec![
                RspMapColumn::Builtin(ProfileColumnSpec::Scalar("temperature")),
                RspMapColumn::Builtin(ProfileColumnSpec::Scalar("xq")),
            ]
        );
    }

    /// `chem_get_iso_id` and `rates_category_id` are exact-case dictionary
    /// lookups (`star/private/profile_getval.f90:159-176`): `h1` and `pp`
    /// resolve, `H1` and `PP` do not.
    #[test]
    fn read_map_specs_matches_isotopes_and_categories_in_exact_case() {
        let (_, cols) = parse_rsp_map_columns("h1\npp\n", "m", &[])
            .expect("exact-case isotope and category");
        assert!(matches!(
            cols[0],
            RspMapColumn::Builtin(ProfileColumnSpec::Nuclide(_, _))
        ));
        assert_eq!(
            cols[1],
            RspMapColumn::Builtin(ProfileColumnSpec::CategoryEps(1))
        );
        for upper in ["H1\n", "PP\n"] {
            let err = parse_rsp_map_columns(upper, "m", &[])
                .expect_err("upper case is not found");
            assert!(err.to_string().contains("rsp.f90:606-613"), "{err}");
        }
    }

    /// A keyword that takes a second token (`log`, `xadot`, `extra`, ...)
    /// finds none in `get_profile_id`'s one-name buffer, so it resolves only
    /// as an extra profile column (`star/private/profile_getval.f90:96-157,
    /// 237-245`).
    #[test]
    fn read_map_specs_resolves_two_token_keywords_only_as_extra_columns() {
        let err =
            parse_rsp_map_columns("log\n", "m", &[]).expect_err("log alone");
        assert!(err.to_string().contains("rsp.f90:606-613"), "{err}");
        let (_, cols) = parse_rsp_map_columns("log\n", "m", &["log"])
            .expect("extra column named log");
        assert_eq!(cols, vec![RspMapColumn::Extra(0)]);
    }

    #[test]
    fn format_rsp_map_rows_rejects_missing_or_short_extra_column() {
        use crate::controls::{StarControls, StarError, StarJobControls};

        let mut model = crate::init::zams::load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("zams");
        model.aux.center_degeneracy = Some(0.0);
        let cols = [RspMapColumn::Extra(0)];

        let missing = super::format_rsp_map_rows(&model, &cols, &[], 1, 1, 0.0)
            .expect_err("missing extra col index must error loudly");
        assert!(
            matches!(missing, StarError::InvalidInput(ref msg)
                if msg.contains("#169") && msg.contains("#1974")),
            "{missing}"
        );

        let short_vals = vec![1.5_f64; model.nz - 2];
        let short = super::format_rsp_map_rows(
            &model,
            &cols,
            &[(String::from("my_extra"), short_vals)],
            1,
            1,
            0.0,
        )
        .expect_err("short extra col must error loudly");
        assert!(
            matches!(short, StarError::InvalidInput(ref msg)
                if msg.contains("#169") && msg.contains("#1974")),
            "{short}"
        );

        let ok_vals = vec![1.5_f64; model.nz];
        let rows = super::format_rsp_map_rows(
            &model,
            &cols,
            &[(String::from("my_extra"), ok_vals)],
            1,
            1,
            0.0,
        )
        .expect("full extra col succeeds");
        assert!(rows.contains("  0.1500000000D+01"), "{rows}");
    }
}

#[cfg(test)]
mod d18_10_tests {
    use super::write_mesa_d18_10;

    fn fmt(x: f64) -> String {
        let mut s = String::new();
        write_mesa_d18_10(&mut s, x);
        s
    }

    /// Output of `gen_rsp_map_d18_10_oracle.f90`, built with the MESA SDK
    /// gfortran and MESA's star flags: per row, the value's bits in hex, then
    /// the bytes of `(d18.10,1x,i4)` and `(1x,d18.10)`
    /// (`star/private/rsp.f90:543-548`).
    const ORACLE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/fortran_mesa/rsp_map_d18_10_oracle/expected.txt"
    ));

    /// Every row the gfortran oracle wrote matches byte for byte, through
    /// both of `add_to_map`'s edit descriptors: finite values with `0.`
    /// mantissa, `D` and three-digit exponents, ties, carries, zeros of both
    /// signs, subnormals, NaN and infinities.
    #[test]
    fn d18_10_matches_gfortran_for_every_oracle_row() {
        let mut rows = 0;
        for (i, line) in ORACLE.lines().enumerate() {
            let (hex, written) = line.split_at(17);
            let bits =
                u64::from_str_radix(hex.trim_end(), 16).unwrap_or_else(|e| {
                    panic!("row {}: bad hex {hex:?}: {e}", i + 1)
                });
            let x = f64::from_bits(bits);
            let row = i + 1;
            let expected = format!("{} {row:>4} {}", fmt(x), fmt(x));
            assert_eq!(written, expected, "row {row}, bits {hex}");
            rows += 1;
        }
        assert_eq!(rows, 40, "every oracle row is read");
    }

    /// Spot values from the oracle written out, so a reader sees the form
    /// (`expected.txt` rows 1, 2, 3, 17, 22 and 35).
    #[test]
    fn d18_10_spot_values_from_gfortran() {
        assert_eq!(fmt(1.5), "  0.1500000000D+01");
        assert_eq!(fmt(0.0), "  0.0000000000D+00");
        assert_eq!(fmt(-0.0), "  0.0000000000D+00");
        assert_eq!(fmt(1.0e99), "  0.1000000000+100");
        assert_eq!(
            fmt(f64::from_bits(0x2B10_0000_0000_0000)),
            "  0.2857468478-100"
        );
        assert_eq!(
            fmt(f64::from_bits(0x7FF4_0000_0000_0000)),
            format!("{:>18}", "NaN")
        );
    }
}
