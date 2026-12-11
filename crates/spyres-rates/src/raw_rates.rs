// SPDX-License-Identifier: GPL-3.0-or-later
//! Raw unscreened nuclear reaction rate evaluation (`set_raw_rate`,
//! `set_raw_rates`, `eval_reaclib_handle`) and `interp_pm` rate-table
//! evaluation (`rates/private/raw_rates.f90`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use spyres_const::MISSING_VALUE;
use spyres_interp1d::{interp_pm, interp_value_and_slope, CubicCoeffs};
use spyres_utils::is_bad;

use crate::loader::RatesCatalog;
use crate::ratelib::eval_analytic_rate;
use crate::rates_api::ReaclibRateAndDlnT;
use crate::special_rates::{parse_fortran_f64, resolve_special_rate_disk_path};
use crate::tfactors::{
    eval_reaclib_inverse_ratio, eval_reaclib_terms, TFactors,
};
use crate::types::{RatesError, ReactionInfo, DEFAULT_REACLIB_MIN_T9};

pub use crate::pycno::{eval_fl_epsnuc_3alf, eval_fl_epsnuc_3alf_with_derivs};

/// 1D piecewise-monotonic (`interp_pm`) tabulated nuclear reaction rate
/// (`rate_table_info` / `get_interp_table` in `rates/private/raw_rates.f90:845-1017`).
#[derive(Debug, Clone)]
pub struct RateTable1D {
    /// Tabulated temperature grid $T_8 = T / 10^8\,\mathrm{K}$ (strictly increasing).
    pub t8s: Vec<f64>,
    /// Fitted `interp_pm` cubic spline coefficients at each $T_8$ knot.
    pub f1: Vec<CubicCoeffs>,
}

impl RateTable1D {
    /// Constructs a [`RateTable1D`] by fitting an `interp_pm` spline to
    /// strictly increasing `t8s` ($T / 10^8\,\mathrm{K}$) and `rates`
    /// (`rates/private/raw_rates.f90:989-993`).
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if the grid has fewer than 2
    /// points, contains non-finite values, is not strictly increasing, or if
    /// `interp_pm` fitting fails.
    pub fn from_points(
        t8s: Vec<f64>,
        rates: &[f64],
    ) -> Result<Self, RatesError> {
        if t8s.len() < 2 || t8s.len() != rates.len() {
            return Err(RatesError::InvalidTableData(format!(
                "rate table requires >= 2 matching (T8, rate) points, got ({}, {})",
                t8s.len(),
                rates.len()
            )));
        }
        for i in 0..t8s.len() {
            if is_bad(t8s[i]) || is_bad(rates[i]) {
                return Err(RatesError::InvalidTableData(format!(
                    "non-finite (T8, rate) at row {}",
                    i + 1
                )));
            }
            if i > 0 && t8s[i] <= t8s[i - 1] {
                return Err(RatesError::InvalidTableData(format!(
                    "non-increasing T8 grid at row {}: {} <= {}",
                    i + 1,
                    t8s[i],
                    t8s[i - 1]
                )));
            }
        }
        let f1 = interp_pm(&t8s, rates).map_err(|e| {
            RatesError::InvalidTableData(format!(
                "interp_pm failed on special rate table: {e}"
            ))
        })?;
        Ok(Self { t8s, f1 })
    }

    /// Parses a MESA ASCII 1D rate table file (`get_interp_table` in
    /// `rates/private/raw_rates.f90:962-995`).
    ///
    /// Skips leading blank and comment lines until a line starting with a
    /// positive integer `nT8s`, then reads `nT8s` rows of `(T8, rate)` pairs
    /// (supporting Fortran `D`/`d` exponents and ignoring trailing columns).
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if the header or rows are
    /// malformed or spline fitting fails.
    pub fn from_str_table(text: &str) -> Result<Self, RatesError> {
        let mut lines = text.lines();
        let mut n_t8s: Option<usize> = None;
        for line in &mut lines {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with('#')
                || trimmed.starts_with('!')
            {
                continue;
            }
            if let Some(first_tok) = trimmed.split_whitespace().next() {
                if let Ok(n) = first_tok.parse::<usize>() {
                    if n > 0 {
                        n_t8s = Some(n);
                        break;
                    }
                }
            }
        }
        let n = n_t8s.ok_or_else(|| {
            RatesError::InvalidTableData(String::from(
                "failed to find positive integer nT8s header in rate table",
            ))
        })?;

        let mut t8s = Vec::with_capacity(n);
        let mut rates = Vec::with_capacity(n);
        for row_idx in 0..n {
            let line = lines.next().ok_or_else(|| {
                RatesError::InvalidTableData(format!(
                    "unexpected EOF in rate table at row {} of {n}",
                    row_idx + 1
                ))
            })?;
            let mut toks = line.split_whitespace();
            let t8_tok = toks.next().ok_or_else(|| {
                RatesError::InvalidTableData(format!(
                    "missing T8 column at row {}",
                    row_idx + 1
                ))
            })?;
            let rate_tok = toks.next().ok_or_else(|| {
                RatesError::InvalidTableData(format!(
                    "missing rate column at row {}",
                    row_idx + 1
                ))
            })?;
            let t8 = parse_fortran_f64(t8_tok).ok_or_else(|| {
                RatesError::InvalidTableData(format!(
                    "invalid T8 value '{t8_tok}' at row {}",
                    row_idx + 1
                ))
            })?;
            let rate = parse_fortran_f64(rate_tok).ok_or_else(|| {
                RatesError::InvalidTableData(format!(
                    "invalid rate value '{rate_tok}' at row {}",
                    row_idx + 1
                ))
            })?;
            t8s.push(t8);
            rates.push(rate);
        }
        Self::from_points(t8s, &rates)
    }

    /// Reads and parses a MESA ASCII 1D rate table from `path`.
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if the file cannot be read or
    /// parsed.
    pub fn from_file(path: &Path) -> Result<Self, RatesError> {
        let text = fs::read_to_string(path).map_err(|e| {
            RatesError::InvalidTableData(format!(
                "cannot open special rate table file '{}': {e}",
                path.display()
            ))
        })?;
        Self::from_str_table(&text).map_err(|e| {
            RatesError::InvalidTableData(format!(
                "failed to parse special rate table '{}': {e}",
                path.display()
            ))
        })
    }

    /// Returns `true` if `filename` resolves to an existing file on disk.
    #[must_use]
    pub fn exists(filename: &str, search_dir: Option<&Path>) -> bool {
        let trimmed = filename.trim();
        if trimmed.is_empty() {
            return false;
        }
        resolve_special_rate_disk_path(trimmed, search_dir).is_some()
    }

    /// Resolves and loads `filename` following upstream MESA precedence
    /// (`rates/private/raw_rates.f90:948-960`): local / `search_dir` file first,
    /// then `$MESA_DIR/data/rates_data/rate_tables/<filename>` (or
    /// `SPYRES_DATA_DIR/rates_data/rate_tables/<filename>`, the `rates_data`
    /// data bundle).
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if the file cannot be found,
    /// read, or parsed.
    pub fn resolve_and_load(
        filename: &str,
        search_dir: Option<&Path>,
    ) -> Result<Self, RatesError> {
        let trimmed = filename.trim();
        if trimmed.is_empty() {
            return Err(RatesError::InvalidTableData(String::from(
                "empty special rate table filename",
            )));
        }
        if let Some(path) = resolve_special_rate_disk_path(trimmed, search_dir)
        {
            return Self::from_file(&path);
        }
        Err(RatesError::InvalidTableData(format!(
            "cannot open special rate table file '{trimmed}'"
        )))
    }

    /// Evaluates `(rate, drate_dt)` at temperature `temp` ($\mathrm{K}$) via
    /// clamped `interp_pm` interpolation (`eval_table` in
    /// `rates/private/raw_rates.f90:845-877`).
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if interpolation fails.
    pub fn eval(&self, temp: f64) -> Result<(f64, f64), RatesError> {
        eval_interp_rate_table(&self.t8s, &self.f1, temp)
    }

    /// Returns a deterministic FNV-1a 64-bit fingerprint of this table's knot
    /// and spline values for network identity caching.
    #[must_use]
    pub fn content_fingerprint(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&(self.t8s.len() as u64).to_le_bytes());
        for (&t8, c) in self.t8s.iter().zip(&self.f1) {
            mix(&t8.to_bits().to_le_bytes());
            mix(&c[0].to_bits().to_le_bytes());
        }
        h
    }
}

/// The `other_rate_get` hook (`rates_other_rate_get`,
/// `rates/public/rates_def.f90:797`; interface `other_rate_get_interface`,
/// `star/public/star_data_procedures.inc`), which star installs before it
/// sets up a net's rate tables when `use_other_rate_get` is set
/// (`star/private/net.f90:754-757`).
///
/// `set_raw_rate` calls it after evaluating a rate that does not come from a
/// rate table, with that rate in `raw_rate` (`raw_rates.f90:754-756`). Its
/// result replaces the evaluation's `ierr`.
pub trait OtherRateGet: Send + Sync {
    /// `other_rate_get(ir, temp, tf, raw_rate, ierr)` for the 1-based
    /// reaction `ir` named `name`.
    ///
    /// # Errors
    /// The hook's `ierr /= 0`.
    fn other_rate_get(
        &self,
        ir: usize,
        name: &str,
        temp: f64,
        tf: &TFactors,
        raw_rate: &mut f64,
    ) -> Result<(), RatesError>;
}

impl std::fmt::Debug for dyn OtherRateGet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherRateGet")
    }
}

/// `set_raw_rate(ir, temp, tf, raw_rate, ierr)`
/// (`rates/private/raw_rates.f90:69-785`) on the built-in catalog for the
/// 1-based reaction `ir` (`get_raw_rate`, `rates/public/rates_lib.f90`).
///
/// A reaction evaluated from a rate table returns at once
/// (`raw_rates.f90:84-118`); any other is evaluated and then passed to
/// `other`, the `other_rate_get` hook, when one is installed
/// (`:754-756`). The hook's result replaces the evaluation's: a rate that
/// `eval_raw_rate` found negative or missing (`:830-839`, `ierr = -1` with
/// the rate already stored) is returned when the hook succeeds.
///
/// # Errors
/// [`RatesError::UnknownReaction`] if `ir` is out of bounds or the rate
/// cannot be found (see [`eval_reaction_raw`]); the evaluation's error when
/// no hook is installed; the hook's error otherwise.
pub fn set_raw_rate_with(
    ir: usize,
    temp: f64,
    tf: &TFactors,
    other: Option<&dyn OtherRateGet>,
) -> Result<f64, RatesError> {
    let cat = RatesCatalog::builtin();
    let info = cat.reaction_by_id(ir)?;
    if info.op_code == 1 {
        return eval_reaction_raw(cat, info, temp, tf);
    }
    let (mut raw_rate, check) = eval_reaction_raw_parts(cat, info, temp, tf)?;
    match other {
        Some(hook) => {
            hook.other_rate_get(ir, &info.name, temp, tf, &mut raw_rate)?;
        }
        None => check?,
    }
    Ok(raw_rate)
}

/// [`set_raw_rate_with`] with no `other_rate_get` hook installed.
///
/// # Errors
/// As [`set_raw_rate_with`].
pub fn set_raw_rate(
    ir: usize,
    temp: f64,
    tf: &TFactors,
) -> Result<f64, RatesError> {
    set_raw_rate_with(ir, temp, tf, None)
}

/// `set_raw_rates(n, irs, temp, tf, rates, ierr)`
/// (`rates/private/raw_rates.f90:42-64`, `get_raw_rates` in
/// `rates/public/rates_lib.f90`): [`set_raw_rate_with`] for every entry of
/// `irs`, leaving `rates[i]` unchanged where `irs[i]` is 0 (`ir <= 0`
/// cycles). Every entry is evaluated; a failing entry keeps the rate
/// `set_raw_rate` stored before failing, if any, and the error of the last
/// failing entry is returned (`ierr = op_err; cycle`).
///
/// # Errors
/// The error of the last entry that failed.
///
/// # Panics
/// If `rates` is shorter than `irs`.
pub fn set_raw_rates_with(
    irs: &[usize],
    temp: f64,
    tf: &TFactors,
    other: Option<&dyn OtherRateGet>,
    rates: &mut [f64],
) -> Result<(), RatesError> {
    let cat = RatesCatalog::builtin();
    let mut last_err = None;
    for (i, &ir) in irs.iter().enumerate() {
        if ir == 0 {
            continue;
        }
        let result = (|| {
            let info = cat.reaction_by_id(ir)?;
            if info.op_code == 1 {
                rates[i] = eval_reaction_raw(cat, info, temp, tf)?;
                return Ok(());
            }
            let (mut raw_rate, check) =
                eval_reaction_raw_parts(cat, info, temp, tf)?;
            let hooked = match other {
                Some(hook) => {
                    hook.other_rate_get(ir, &info.name, temp, tf, &mut raw_rate)
                }
                None => check,
            };
            rates[i] = raw_rate;
            hooked
        })();
        if let Err(e) = result {
            last_err = Some(e);
        }
    }
    last_err.map_or(Ok(()), Err)
}

/// [`set_raw_rates_with`] with no hook, on a fresh array of zeros.
///
/// # Errors
/// As [`set_raw_rates_with`].
pub fn set_raw_rates(
    irs: &[usize],
    temp: f64,
    tf: &TFactors,
) -> Result<Vec<f64>, RatesError> {
    let mut out = vec![0.0; irs.len()];
    set_raw_rates_with(irs, temp, tf, None, &mut out)?;
    Ok(out)
}

fn eval_reaclib_with_cat(
    cat: &RatesCatalog,
    handle: &str,
    t9: f64,
    check_e_flag: bool,
) -> Result<(f64, f64, f64, f64), RatesError> {
    let (is_rev, terms) = cat.reaclib_terms(handle)?;
    let (lam, dlam, rlam, drlam) =
        eval_reaclib_terms(terms, t9, DEFAULT_REACLIB_MIN_T9, check_e_flag);
    if is_rev {
        Ok((rlam, drlam, lam, dlam))
    } else {
        Ok((lam, dlam, rlam, drlam))
    }
}

/// `reaclib_rate_and_dlnT(lo, hi, ...)` (`rates/private/reaclib_eval.f90`)
/// on the `reaclib_rates` entries `lo..=hi`, which `get_reaclib_lo_hi`
/// cached for a reaction (`rates/private/raw_rates.f90:1071-1078`):
/// `(lambda, dlambda_dlnT, rlambda, drlambda_dlnT)` at $T_9$.
///
/// # Errors
/// [`RatesError::UnknownReaction`] when `lo..=hi` is not the whole range of
/// one forward handle.
pub fn eval_reaclib_range(
    cat: &RatesCatalog,
    lo: usize,
    hi: usize,
    t9: f64,
) -> Result<(f64, f64, f64, f64), RatesError> {
    let handle = cat.reaclib_reaction_handle(lo).ok_or_else(|| {
        RatesError::UnknownReaction(format!("reaclib entry {lo}"))
    })?;
    if cat.reaclib_indices_for_reaction(handle) != Some((lo, hi)) {
        return Err(RatesError::UnknownReaction(format!(
            "reaclib entries {lo}..={hi} are not the range of '{handle}'"
        )));
    }
    let (is_rev, terms) = cat.reaclib_terms(handle)?;
    if is_rev {
        return Err(RatesError::UnknownReaction(format!(
            "'{handle}' is not a forward reaclib handle"
        )));
    }
    Ok(eval_reaclib_terms(terms, t9, DEFAULT_REACLIB_MIN_T9, false))
}

/// `get_reaclib_rate_and_dlnT(ir, temp, ...)`
/// (`rates/private/raw_rates.f90:1020-1138`) on the built-in catalog: a
/// reaction that `reaclib_reverse` names as the reverse of a REACLIB entry is
/// evaluated from the entries of that entry's handle with forward and
/// reverse swapped (`do_jina_reaclib_reverse`, `:1106-1135`); any other from
/// its own entries (`do_jina_reaclib`, `:1081-1103`). The entries are
/// evaluated by `reaclib_rate_and_dlnT` (`ratelib.f90:4191-4223`) at
/// `temp*1d-9`, which zeroes all four values below `reaclib_min_T9` unless
/// the first entry is a `'w'` rate.
///
/// Upstream caches `reaction_is_reverse`, `reverse_reaction_id` and the
/// entry ranges per reaction; the cached values are the ones computed here.
///
/// # Errors
/// [`RatesError::UnknownReaction`] for an unknown `ir`; where upstream stops
/// (`mesa_error` in `do_jina_reaclib_reverse`, `:1123-1128`); where the
/// reverse handle names no reaction, so that `get_reaclib_lo_hi` reads
/// `reaction_reaclib_lo(0)` outside the array (`:1112-1121`, #1656); and
/// where `do_jina_reaclib` fails, which leaves the four values unset
/// (`:1083-1093`; the caller's locals are not initialized in the reference
/// object, #896).
pub fn get_reaclib_rate_and_dlnt(
    ir: usize,
    temp: f64,
) -> Result<ReaclibRateAndDlnT, RatesError> {
    let cat = RatesCatalog::builtin();
    let name = cat.reaction_by_id(ir)?.name.as_str();
    let t9 = temp * 1.0e-9;
    let reverse = cat.reaclib_reverse(name);
    if reverse > 0 {
        let handle = cat.reaclib_reaction_handle(reverse).ok_or_else(|| {
            RatesError::UnknownReaction(format!(
                "reaclib entry {reverse} for {name}"
            ))
        })?;
        if cat.reaction_id_by_name(handle).is_none() {
            return Err(RatesError::UnknownReaction(format!(
                "{handle} failed in reaclib_index: get_reaclib_lo_hi then \
                 reads reaction_reaclib_lo(0) outside the array \
                 (rates/private/raw_rates.f90:1112-1121, #1656)"
            )));
        }
        let (lo, hi) =
            cat.reaclib_indices_for_reaction(handle).ok_or_else(|| {
                RatesError::UnknownReaction(format!(
                    "{handle} failed in do_jina_reaclib_reverse \
                     (rates/private/raw_rates.f90:1123-1128)"
                ))
            })?;
        let (rlambda, drlambda_dln_t, lambda, dlambda_dln_t) =
            eval_reaclib_range(cat, lo, hi, t9)?;
        return Ok(ReaclibRateAndDlnT {
            lambda,
            dlambda_dln_t,
            rlambda,
            drlambda_dln_t,
        });
    }
    let (lo, hi) = cat.reaclib_indices_for_reaction(name).ok_or_else(|| {
        RatesError::UnknownReaction(format!(
            "{name} failed in do_jina_reaclib: upstream leaves the rate \
             unset (rates/private/raw_rates.f90:1083-1093, #896)"
        ))
    })?;
    let (lambda, dlambda_dln_t, rlambda, drlambda_dln_t) =
        eval_reaclib_range(cat, lo, hi, t9)?;
    Ok(ReaclibRateAndDlnT {
        lambda,
        dlambda_dln_t,
        rlambda,
        drlambda_dln_t,
    })
}

/// Evaluates a REACLIB reaction handle
/// `(forward_rate, dforward_dlnT, reverse_rate, dreverse_dlnT)` at temperature
/// $T_9 = T / 10^9\,\mathrm{K}$.
///
/// # Errors
/// Returns [`RatesError::UnknownReaction`] if `handle` is not in the catalog.
pub fn eval_reaclib_handle(
    handle: &str,
    t9: f64,
    check_e_flag: bool,
) -> Result<(f64, f64, f64, f64), RatesError> {
    eval_reaclib_with_cat(RatesCatalog::builtin(), handle, t9, check_e_flag)
}

/// Evaluates a built-in REACLIB rate only when `handle` matches a forward
/// REACLIB entry (`is_rev == false`), matching upstream
/// `do_reaclib_indices_for_reaction` (`rates/private/reaclib_eval.f90:239-267`)
/// used by `try1_reaclib_*` and `reaclib_rate`.
///
/// # Errors
/// Returns [`RatesError::UnknownReaction`] if `handle` is missing or only
/// registered as a reverse handle.
pub fn eval_reaclib_forward_handle(
    handle: &str,
    t9: f64,
    check_e_flag: bool,
) -> Result<(f64, f64, f64, f64), RatesError> {
    let cat = RatesCatalog::builtin();
    let (is_rev, terms) = cat.reaclib_terms(handle)?;
    if is_rev {
        return Err(RatesError::UnknownReaction(handle.to_string()));
    }
    Ok(eval_reaclib_terms(
        terms,
        t9,
        DEFAULT_REACLIB_MIN_T9,
        check_e_flag,
    ))
}

/// Evaluates `set_raw_rate` for a [`ReactionInfo`] entry given [`RatesCatalog`],
/// [`TFactors`], and optional file-based special rate overrides
/// (`set_raw_rate`, `eval_table`, and `eval_table_reverse` in
/// `rates/private/raw_rates.f90:84-118,845-920`).
///
/// When `info.name` is present in `overrides`, evaluates its table directly.
/// When `info.name` is not overridden but its paired reaction `reverse_name` is
/// present in `overrides`:
/// - If `info.name` is a reverse reaction (not a forward REACLIB handle),
///   computes detailed balance $\lambda_{\mathrm{rev}} = \mathrm{inv\_lambda}(T_9)
///   \cdot \lambda_{\mathrm{fwd,table}}(T)$.
/// - If `info.name` is a forward reaction, returns an error matching MESA
///   `raw_rates.f90:104-112`.
///
/// # Errors
/// Returns [`RatesError`] if a table evaluation fails, detailed balance is
/// requested for a forward reaction from a reverse-only table, or the forward
/// REACLIB entry required for detailed balance is unavailable.
pub fn eval_reaction_raw_with_overrides<S: std::hash::BuildHasher>(
    cat: &RatesCatalog,
    info: &ReactionInfo,
    temp: f64,
    tf: &TFactors,
    overrides: &HashMap<String, Arc<RateTable1D>, S>,
    reverse_name: Option<&str>,
) -> Result<f64, RatesError> {
    eval_reaction_raw_with_table_policy(
        cat,
        info,
        temp,
        tf,
        true,
        overrides,
        reverse_name,
    )
}

/// Evaluates `set_raw_rate` with both special rate overrides and the MESA
/// `rate_list.txt` replacement rule (`rates/private/rates_initialize.f90:536-552`
/// and `rates/private/raw_rates.f90:84-118,748-771`).
///
/// When `use_default_rate_tables` is `false` (a case-local `rate_list.txt`
/// replaced the default table list), any `op_code == 1` reaction omitted from
/// `overrides` (and not reverse-derived via `reverse_name`) has
/// `use_rate_table = false` upstream and falls through to `do_default` REACLIB
/// evaluation. If the reaction is absent from REACLIB (e.g., `r_al26-1_to_al26-2`,
/// `r_al26-2_to_al26-1`, `r1..r9`), upstream `do_jina_reaclib` shadows `ierr` and
/// leaves `lambda` unset and reports success (`rates/private/raw_rates.f90:
/// 1083-1093`, `:770`). This is not a `-finit-real=snan` read: in the
/// reference object `raw_rates.o`, `do_default` is inlined into
/// `set_raw_rate`, `lambda` sits at `0x28(%rsp)` and nothing stores to that
/// slot on the default path (the only `7FF4000000000000` store goes to
/// `rr`, the `eval_table` argument), so MESA returns whatever an earlier call
/// left there. With no defined value to reproduce, SPYRES returns
/// [`RatesError::UnknownReaction`] (`#169`, `#896`, `#1300`).
///
/// # Errors
/// Returns [`RatesError`] when table evaluation fails, detailed balance is
/// requested from a reverse-only table, or the fallback REACLIB lookup fails.
pub fn eval_reaction_raw_with_table_policy<S: std::hash::BuildHasher>(
    cat: &RatesCatalog,
    info: &ReactionInfo,
    temp: f64,
    tf: &TFactors,
    use_default_rate_tables: bool,
    overrides: &HashMap<String, Arc<RateTable1D>, S>,
    reverse_name: Option<&str>,
) -> Result<f64, RatesError> {
    if let Some(tbl) = overrides.get(&info.name) {
        return Ok(tbl.eval(temp)?.0);
    }
    if let Some(rev_name) = reverse_name {
        if let Some(rev_tbl) = overrides.get(rev_name) {
            // `rates/private/raw_rates.f90:95-112`:
            // `do_reaclib_lookup(reaction_name(ir), reaclib_rates% reaction_dict)`:
            // forward reactions have a forward (`is_rev == false`) REACLIB entry,
            // while reverse reactions (`r_o16_ga_c12`, `r_c12_to_he4_he4_he4`) do not.
            let is_forward_reaclib = matches!(
                cat.reaclib_terms(&info.name),
                Ok((false, terms)) if !terms.is_empty()
            );
            if is_forward_reaclib {
                return Err(RatesError::InvalidTableData(format!(
                    "cannot evaluate forward reaction '{}' from detailed balance with reverse rate table '{}'; provide both rates or only '{}'",
                    info.name, rev_name, info.name
                )));
            }
            let (fr_table, _) = rev_tbl.eval(temp)?;
            let (_, terms) = cat.reaclib_terms(rev_name)?;
            let first = terms.first().ok_or_else(|| {
                RatesError::UnknownReaction(format!(
                    "missing REACLIB terms for detailed balance of '{rev_name}'"
                ))
            })?;
            let inv_lambda = eval_reaclib_inverse_ratio(first, tf.t9);
            return Ok(inv_lambda * fr_table);
        }
    }
    if !use_default_rate_tables && info.op_code == 1 {
        return eval_reaclib_with_cat(cat, &info.name, tf.t9, false)
            .map(|(f, _, _, _)| f)
            .map_err(|_| {
                RatesError::UnknownReaction(format!(
                    "unlisted default table reaction '{}' under local rate_list.txt is absent from REACLIB; upstream do_jina_reaclib (rates/private/raw_rates.f90:1083-1093) shadows ierr and returns uninitialized stack memory (#169, #896, #1300)",
                    info.name
                ))
            });
    }
    eval_reaction_raw(cat, info, temp, tf)
}

#[inline]
pub(crate) fn check_valid_rate_pair(
    info: &ReactionInfo,
    fr: f64,
    rr: f64,
) -> Result<(), RatesError> {
    if fr < 0.0 || rr < 0.0 || fr == MISSING_VALUE || rr == MISSING_VALUE {
        return Err(RatesError::InvalidTableData(format!(
            "invalid or missing raw rate for '{}' (op_code {}): fr={fr}, rr={rr}",
            info.name, info.op_code
        )));
    }
    Ok(())
}

/// Evaluates `set_raw_rate` for a [`ReactionInfo`] entry given [`RatesCatalog`]
/// and [`TFactors`] at temperature `temp` ($\mathrm{K}$).
///
/// # Errors
/// Returns [`RatesError::UnknownReaction`] if a required REACLIB handle, rate
/// table, or `op_code` is missing/unsupported, or [`RatesError::InvalidTableData`]
/// if rate-table interpolation fails or `eval_raw_rate` rejects negative/`MISSING_VALUE` outputs.
pub fn eval_reaction_raw(
    cat: &RatesCatalog,
    info: &ReactionInfo,
    temp: f64,
    tf: &TFactors,
) -> Result<f64, RatesError> {
    let (raw_rate, check) = eval_reaction_raw_parts(cat, info, temp, tf)?;
    check?;
    Ok(raw_rate)
}

/// [`eval_reaction_raw`] split as `set_raw_rate` sees it: the stored rate,
/// and the `ierr` of `eval_raw_rate`'s negative or missing value check
/// (`raw_rates.f90:830-839`), which returns after the rate is stored.
///
/// # Errors
/// The errors of [`eval_reaction_raw`] other than that check.
pub fn eval_reaction_raw_parts(
    cat: &RatesCatalog,
    info: &ReactionInfo,
    temp: f64,
    tf: &TFactors,
) -> Result<(f64, Result<(), RatesError>), RatesError> {
    match info.op_code {
        0 => {
            let (f, _, _, _) =
                eval_reaclib_with_cat(cat, &info.target_handle, tf.t9, false)?;
            Ok((f, Ok(())))
        }
        1 => Ok((cat.eval_rate_table(info.id, temp)?.0, Ok(()))),
        // `raw_rate = -1` special-routine sentinel (`rates/private/raw_rates.f90:358-639`);
        // network initialization (`crates/spyres-net/src/initialize.rs:739`) maps `< 0` -> `exp(-99)`.
        2 => Ok((-1.0, Ok(()))),
        3..=28 => {
            let (fr, rr) = eval_analytic_rate(info.op_code, tf);
            let check = check_valid_rate_pair(info, fr, rr);
            Ok((if info.is_reverse { rr } else { fr }, check))
        }
        29 => {
            let (fr, _, rr, _) =
                eval_reaclib_with_cat(cat, &info.target_handle, tf.t9, true)?;
            let check = check_valid_rate_pair(info, fr, rr);
            Ok((if info.is_reverse { rr } else { fr }, check))
        }
        30 => {
            let (fr1, _, _, _) =
                eval_reaclib_with_cat(cat, "r_fe54_ag_ni58", tf.t9, true)?;
            let (_, _, fr2, _) =
                eval_reaclib_with_cat(cat, "r_ni57_na_fe54", tf.t9, true)?;
            let (fr3, _, rr3, _) =
                eval_reaclib_with_cat(cat, "r_fe54_ap_co57", tf.t9, true)?;
            let fr = fr1 + fr2 + fr3;
            let check = check_valid_rate_pair(info, fr, rr3);
            Ok((fr, check))
        }
        31 => {
            let (f1, _, r1, _) = eval_reaclib_with_cat(
                cat,
                "r_o16_o16_to_he4_si28",
                tf.t9,
                true,
            )?;
            let (f2, _, r2, _) =
                eval_reaclib_with_cat(cat, "r_o16_o16_to_h1_p31", tf.t9, true)?;
            let fr = f1 + f2;
            let rr = r1 + r2;
            let check = check_valid_rate_pair(info, fr, rr);
            Ok((if info.is_reverse { rr } else { fr }, check))
        }
        other => Err(RatesError::UnknownReaction(format!(
            "{} (unsupported raw rate op_code {other})",
            info.name
        ))),
    }
}

/// Evaluates an `interp_pm` 1D cubic spline rate table `(t8s, f1)` at
/// temperature `temp` ($\mathrm{K}$), returning `(rate, drate_dt)`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the table is empty or
/// interpolation fails.
pub fn eval_interp_rate_table(
    t8s: &[f64],
    f1: &[CubicCoeffs],
    temp: f64,
) -> Result<(f64, f64), RatesError> {
    if t8s.is_empty() {
        return Err(RatesError::InvalidTableData(
            "empty interpolated rate table".to_string(),
        ));
    }
    let t8 = (temp * 1.0e-8).clamp(t8s[0], t8s[t8s.len() - 1]);
    let (val, slope) = interp_value_and_slope(t8s, f1, t8).map_err(|e| {
        RatesError::InvalidTableData(format!(
            "rate table interpolation failed at T={temp:e}: {e}"
        ))
    })?;
    Ok((val, slope * 1.0e-8))
}
