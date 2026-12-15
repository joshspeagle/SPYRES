// SPDX-License-Identifier: GPL-3.0-or-later
//! Cached 10,001-point `interp_m3q` nuclear reaction rate tables and FNV-1a
//! network identity fingerprinting (`rates/private/rates_support.f90`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use spyres_const::LN10;
use spyres_interp1d::{interp_m3q, CubicCoeffs};
use spyres_math::{exp, exp10};
use spyres_rates::rate_table_cache::{
    read_reaction_from_cache, write_reaction_to_cache, RattabGrid,
};
use spyres_rates::raw_rates::eval_reaction_raw_parts;
use spyres_rates::{
    eval_reaclib_range, eval_reaction_raw_with_overrides, OtherRateGet,
    RateTable1D, RatesCatalog, RatesError, ReactionInfo, TFactors,
};
use spyres_utils::is_bad;

use crate::run_state::{RateTableCache, RatesRunState};
use crate::types::{
    NetError, NetGeneralInfo, NRATTAB, RATTAB_THI, RATTAB_TLO, RATTAB_TSTP,
};

/// Upper bound on caller `rate_factors` in `do_get_raw_rates`
/// (`rates/public/rates_def.f90:822`, `rates/private/rates_support.f90:120`).
pub const MAX_SAFE_RATE_FOR_ANY_TEMP: f64 = 1.0e40;

static LOGTTAB: OnceLock<Vec<f64>> = OnceLock::new();
static TTAB: OnceLock<Vec<f64>> = OnceLock::new();
/// Raw tables already evaluated in this process, keyed by reaction and the
/// reaclib entries they came from; values only, so a run's cache state and
/// lazy fills are unaffected by what other runs evaluated.
static RATTAB_CACHE: OnceLock<Mutex<HashMap<String, Arc<Vec<f64>>>>> =
    OnceLock::new();

/// Returns the shared 10,001-point $\log_{10} T$ grid `logttab`.
#[must_use]
pub fn global_logttab() -> &'static [f64] {
    LOGTTAB.get_or_init(|| {
        (0..NRATTAB)
            .map(|i| RATTAB_TLO + (i as f64) * RATTAB_TSTP)
            .collect()
    })
}

/// Returns the shared 10,001-point $T = 10^{\log_{10} T}$ grid `ttab`.
#[must_use]
pub fn global_ttab() -> &'static [f64] {
    TTAB.get_or_init(|| global_logttab().iter().map(|&lt| exp10(lt)).collect())
}

/// The rates module's `warn_rates_for_high_temp` (`rates/public/rates_def.f90:817`,
/// default `.true.`): a process-wide flag, as upstream's module variable is.
static WARN_RATES_FOR_HIGH_TEMP: AtomicBool = AtomicBool::new(true);

/// Sets the rates module's `warn_rates_for_high_temp`
/// (`rates_warning_init`, `rates/public/rates_lib.f90:99-107`; `newt` turns it
/// off around the solver iterations, `star/private/struct_burn_mix.f90:789-796`).
pub fn set_warn_rates_for_high_temp(warn: bool) {
    WARN_RATES_FOR_HIGH_TEMP.store(warn, Ordering::Relaxed);
}

/// The current `warn_rates_for_high_temp` (see [`set_warn_rates_for_high_temp`]).
#[must_use]
pub fn warn_rates_for_high_temp() -> bool {
    WARN_RATES_FOR_HIGH_TEMP.load(Ordering::Relaxed)
}

impl NetGeneralInfo {
    /// Evaluates raw unscreened reaction rates `(rate_raw, rate_raw_dt, rate_raw_drho)`
    /// across `self.reactions` using the precomputed `interp_m3q` rate tables
    /// (`do_get_raw_rates` in `rates/private/rates_support.f90`).
    pub fn eval_raw_rates_from_tables(
        &self,
        ye: f64,
        log_t_in: f64,
        btemp: f64,
        bden: f64,
        rate_factors: &[f64],
        rate_raw: &mut [f64],
        rate_raw_dt: &mut [f64],
        rate_raw_drho: &mut [f64],
    ) -> Result<(), NetError> {
        eval_raw_rates_with_grid(
            &self.reactions,
            &self.rattab_splines,
            self.max_safe_logt_for_rates,
            global_logttab(),
            ye,
            log_t_in,
            btemp,
            bden,
            rate_factors,
            rate_raw,
            rate_raw_dt,
            rate_raw_drho,
        )
    }
}

/// Evaluates raw unscreened reaction rates from `splines` and `logttab`
/// (`do_get_raw_rates` in `rates/private/rates_support.f90:33-179`), in
/// upstream's order: the density and `Ye` factors of every reaction
/// (`:59-86`), the table interpolation (`:101-117`, nested
/// `get_rates_from_table` at `:143-177`), the `max_safe_rate_for_any_temp`
/// stop (`:119-126`), the `raw_rate_factor` scaling (`:128-133`), and the
/// zeroed temperature derivatives above `max_safe_logT_for_rates`
/// (`:135-137`).
///
/// A NaN or $-\infty$ $\log_{10} T$ is not an error: upstream's
/// `int((logtemp - rattab_tlo)/rattab_tstp)` gives `-huge` on the reference
/// host, the bracket clamps to the first interval and the rates come out
/// NaN or from extrapolation, as in MESA.
///
/// # Errors
/// [`NetError::IntegrationError`] where upstream returns `ierr = -1`
/// (`logtemp > rattab_thi`, `:103-106`) or stops the run (a
/// `raw_rate_factor` above `max_safe_rate_for_any_temp`, `:119-126`); and,
/// as an explicit error where upstream reads an unset value, a `Ye`
/// exponent outside 0-2 (`select case` at `:64-71` has no default and
/// leaves `dtab(i)` unset, #169) or fewer rate factors than reactions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_raw_rates_with_grid(
    reactions: &[ReactionInfo],
    splines: &[Arc<Vec<CubicCoeffs>>],
    cap_logt: f64,
    logttab: &[f64],
    ye: f64,
    log_t_in: f64,
    btemp: f64,
    bden: f64,
    rate_factors: &[f64],
    rate_raw: &mut [f64],
    rate_raw_dt: &mut [f64],
    rate_raw_drho: &mut [f64],
) -> Result<(), NetError> {
    if logttab.is_empty() {
        return Err(NetError::IntegrationError(
            "empty rate temperature grid in eval_raw_rates_with_grid"
                .to_string(),
        ));
    }
    if rate_factors.len() < reactions.len() {
        return Err(NetError::IntegrationError(format!(
            "{} rate factors for {} reactions (raw_rate_factor(:) in \
             rates_support.f90:39)",
            rate_factors.len(),
            reactions.len()
        )));
    }
    let n = reactions.len();
    let mut dtab = vec![0.0_f64; n];
    let mut ddtab = vec![0.0_f64; n];
    for (i, rxn) in reactions.iter().enumerate() {
        let mut d = match rxn.ye_exp {
            0 => 1.0,
            1 => ye,
            2 => ye * ye,
            other => {
                return Err(NetError::IntegrationError(format!(
                    "reaction '{}' has Ye exponent {other}; upstream's \
                     select case (rates_support.f90:64-71) leaves dtab \
                     unset (#169)",
                    rxn.name
                )));
            }
        };
        let irho = rxn.rho_exp;
        match irho {
            1 => d *= bden,
            2 => d = (d * bden) * bden,
            3 => d = ((d * bden) * bden) * bden,
            4 => d = (((d * bden) * bden) * bden) * bden,
            _ => {}
        }
        dtab[i] = d;
        ddtab[i] = f64::from(irho) * d / bden;
    }

    // `if (warn_rates_for_high_temp .and. logtemp_in >= max_safe_logT_for_rates)`
    // writes one line per evaluation, format `(A,F0.6,A,F0.6,A)`
    // (`rates/private/rates_support.f90:90-93`).
    if warn_rates_for_high_temp() && log_t_in >= cap_logt {
        println!(
            "WARNING: evaluating rates with lgT={log_t_in:.6} which is above \
             lgT={cap_logt:.6}, rates have been truncated"
        );
    }

    let nrattab = logttab.len();
    let logtemp = if log_t_in >= cap_logt {
        cap_logt
    } else {
        log_t_in
    };

    if nrattab > 1 {
        if logtemp > RATTAB_THI {
            return Err(NetError::IntegrationError(format!(
                "logT={logtemp} exceeds RATTAB_THI={RATTAB_THI}"
            )));
        }
        // `iat0 = int(...) + 1`, `iat = max(1, min(iat0 - mp/2 + 1,
        // imax - mp + 1))` with `mp = 4` (`:107-108`); `k = iat + 1`
        // (`:149`) is `iat` 0-based. A NaN or out-of-range quotient clamps
        // to the first interval in both.
        let iat0 = ((logtemp - RATTAB_TLO) / RATTAB_TSTP) as isize + 1;
        let iat = iat0 - 1;
        let mut k = iat.clamp(1, (nrattab as isize) - 3) as usize;
        while logtemp < logttab[k] && k > 0 {
            k -= 1;
        }
        while logtemp > logttab[k + 1] && k + 1 < nrattab - 1 {
            k += 1;
        }
        let dt = logtemp - logttab[k];
        let bt_ln10 = btemp * LN10;
        for i in 0..n {
            let c = &splines[i][k];
            rate_raw[i] =
                (c[0] + dt * (c[1] + dt * (c[2] + dt * c[3]))) * dtab[i];
            rate_raw_drho[i] = rate_raw[i] * ddtab[i] / dtab[i];
            rate_raw_dt[i] = (c[1] + 2.0 * dt * (c[2] + 1.5 * dt * c[3]))
                * dtab[i]
                / bt_ln10;
        }
    } else {
        // Single-temperature table (`:111-116`).
        for i in 0..n {
            rate_raw[i] = splines[i][0][0] * dtab[i];
            rate_raw_dt[i] = 0.0;
            rate_raw_drho[i] = rate_raw[i] * ddtab[i] / dtab[i];
        }
    }

    for (i, rxn) in reactions.iter().enumerate() {
        if rate_factors[i] > MAX_SAFE_RATE_FOR_ANY_TEMP {
            return Err(NetError::IntegrationError(format!(
                "Rate has exceeded any sensible limit for a reaction rate: \
                 rate_factors[{i}]={} > max_safe_rate_for_any_temp={} for \
                 '{}' (rates_support.f90:119-126)",
                rate_factors[i], MAX_SAFE_RATE_FOR_ANY_TEMP, rxn.name
            )));
        }
    }
    for i in 0..n {
        let fac = rate_factors[i];
        rate_raw[i] *= fac;
        rate_raw_dt[i] *= fac;
        rate_raw_drho[i] *= fac;
    }
    if logtemp >= cap_logt {
        for v in &mut rate_raw_dt[..n] {
            *v = 0.0;
        }
    }
    Ok(())
}

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x100000001b3);
    }
}

pub(crate) fn compute_net_identity_id(
    net_filename: &str,
    chem_id: &[usize],
    reactions: &[ReactionInfo],
    doing_approx21: bool,
    add_co56_to_approx21: bool,
    approx21_ye_iso: usize,
    fe56ec_n_neut: i32,
    rate_overrides: &[(String, Arc<RateTable1D>)],
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    fnv1a_update(&mut h, &(net_filename.len() as u64).to_le_bytes());
    fnv1a_update(&mut h, net_filename.as_bytes());
    fnv1a_update(&mut h, &(chem_id.len() as u64).to_le_bytes());
    for &cid in chem_id {
        fnv1a_update(&mut h, &(cid as u64).to_le_bytes());
    }
    fnv1a_update(&mut h, &(reactions.len() as u64).to_le_bytes());
    for r in reactions {
        fnv1a_update(&mut h, &(r.id as u64).to_le_bytes());
        fnv1a_update(&mut h, &(r.name.len() as u64).to_le_bytes());
        fnv1a_update(&mut h, r.name.as_bytes());
    }
    let flags =
        u8::from(doing_approx21) | (u8::from(add_co56_to_approx21) << 1);
    fnv1a_update(&mut h, &[flags]);
    fnv1a_update(&mut h, &(approx21_ye_iso as u64).to_le_bytes());
    fnv1a_update(&mut h, &fe56ec_n_neut.to_le_bytes());
    if !rate_overrides.is_empty() {
        let mut sorted: Vec<(&str, u64)> = rate_overrides
            .iter()
            .map(|(n, t)| (n.as_str(), t.content_fingerprint()))
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
        fnv1a_update(&mut h, &(sorted.len() as u64).to_le_bytes());
        for (name, fp) in sorted {
            fnv1a_update(&mut h, &(name.len() as u64).to_le_bytes());
            fnv1a_update(&mut h, name.as_bytes());
            fnv1a_update(&mut h, &fp.to_le_bytes());
        }
    }
    h
}

/// Builds the `NRATTAB` cubic spline for one reaction's raw rate table.
#[cfg(test)]
///
/// Maps `weaklib_only` (`op_code == 2`) sentinel returns (`< 0.0`, returned by
/// raw REACLIB evaluation before `eval_weak` lookup) to `exp(-99.0)`, matching
/// MESA REACLIB initialization (`coefficients(1) = -99.0`).
pub(crate) fn spline_reaction_rate_table<E, F>(
    rxn: &ReactionInfo,
    logttab: &[f64],
    ttab: &[f64],
    label: &str,
    eval_fn: F,
) -> Result<Arc<Vec<CubicCoeffs>>, NetError>
where
    E: std::fmt::Display,
    F: Fn(f64, &TFactors) -> Result<f64, E>,
{
    let y = raw_table_values(rxn, logttab, ttab, label, None, |t, tf| {
        eval_fn(t, tf).map(|r| (r, Ok(())))
    })?;
    spline_values(rxn, logttab, &y, label)
}

/// `get_net_rates_for_tables` over the whole grid
/// (`rates/private/rates_support.f90:244-274, 567-599`): the raw rate of
/// `rxn` at each `ttab` temperature.
/// The raw table of `rxn` on `logttab`: `eval_fn` gives the rate `set_raw_rate`
/// stores at each temperature and the `ierr` of its value check; `hook` is
/// the `other_rate_get` hook, applied after the evaluation when the rate is
/// not from a rate table, its result replacing that `ierr`
/// (`rates/private/raw_rates.f90:754-756`).
fn raw_table_values<E, F>(
    rxn: &ReactionInfo,
    logttab: &[f64],
    ttab: &[f64],
    label: &str,
    hook: Option<&dyn OtherRateGet>,
    eval_fn: F,
) -> Result<Vec<f64>, NetError>
where
    E: std::fmt::Display,
    F: Fn(f64, &TFactors) -> Result<(f64, Result<(), RatesError>), E>,
{
    let fail = |e: &dyn std::fmt::Display| {
        NetError::IntegrationError(format!(
            "failed to evaluate {label} '{}': {e}",
            rxn.name
        ))
    };
    let mut y = Vec::with_capacity(logttab.len());
    for idx in 0..logttab.len() {
        let tf = TFactors::from_log_t(logttab[idx], ttab[idx]);
        let (raw, check) = eval_fn(ttab[idx], &tf).map_err(|e| fail(&e))?;
        // Weaklib-only reactions hold `-99.0` in REACLIB slot 1 so raw table
        // evaluation yields `exp(-99.0)` instead of the `-1.0` sentinel.
        let mut rate = if rxn.op_code == 2 && raw < 0.0 {
            exp(-99.0_f64)
        } else {
            raw
        };
        match hook {
            Some(h) => h
                .other_rate_get(rxn.id, &rxn.name, ttab[idx], &tf, &mut rate)
                .map_err(|e| fail(&e))?,
            None => check.map_err(|e| fail(&e))?,
        }
        if is_bad(rate) {
            return Err(NetError::IntegrationError(format!(
                "non-finite rate {rate} while building {label} '{}' at logT={}",
                rxn.name, logttab[idx]
            )));
        }
        y.push(rate);
    }
    Ok(y)
}

/// The `interp_m3q` interpolant of a raw table (`rates_support.f90:289-304`).
fn spline_values(
    rxn: &ReactionInfo,
    logttab: &[f64],
    y: &[f64],
    label: &str,
) -> Result<Arc<Vec<CubicCoeffs>>, NetError> {
    let coeffs = interp_m3q(logttab, y).map_err(|e| {
        NetError::IntegrationError(format!(
            "failed to spline {label} '{}': {e}",
            rxn.name
        ))
    })?;
    Ok(Arc::new(coeffs))
}

/// Interpolants already built in this process, keyed by the raw table's
/// bits, so nets defined again share one copy.
type SplineMemo = HashMap<u64, Vec<(Vec<f64>, Arc<Vec<CubicCoeffs>>)>>;
static SPLINE_MEMO: OnceLock<Mutex<SplineMemo>> = OnceLock::new();

fn shared_spline(
    rxn: &ReactionInfo,
    logttab: &[f64],
    y: &[f64],
) -> Result<Arc<Vec<CubicCoeffs>>, NetError> {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for v in y {
        fnv1a_update(&mut h, &v.to_bits().to_le_bytes());
    }
    let same = |a: &[f64]| {
        a.len() == y.len()
            && a.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
    };
    let memo = SPLINE_MEMO.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(c) = memo.lock().ok().and_then(|m| {
        m.get(&h)?
            .iter()
            .find(|(v, _)| same(v))
            .map(|(_, c)| Arc::clone(c))
    }) {
        return Ok(c);
    }
    let c = spline_values(rxn, logttab, y, "reaction")?;
    if let Ok(mut m) = memo.lock() {
        m.entry(h).or_default().push((y.to_vec(), Arc::clone(&c)));
    }
    Ok(c)
}

/// The rate-table grid of `rates/public/rates_def.f90:295-304`.
#[must_use]
pub fn rattab_grid() -> RattabGrid {
    RattabGrid {
        thi: RATTAB_THI,
        tlo: RATTAB_TLO,
        tstp: RATTAB_TSTP,
        nrattab: NRATTAB,
    }
}

/// How a created table is evaluated.
#[derive(Clone, PartialEq, Eq)]
enum TableSource {
    /// A special rate table, or its reverse by detailed balance
    /// (`raw_rates.f90:84-123`), with the reverse partner's name.
    Custom(Option<String>),
    /// `do_default` from the reaclib entries `lo..=hi`, reversed or not
    /// (`raw_rates.f90:1023-1135`).
    Reaclib(bool, usize, usize),
    /// Any other `set_raw_rate` branch.
    Other,
}

/// `do_make_rate_tables` (`rates/private/rates_support.f90:182-317`) for one
/// net definition in a run: each table is read from the run's rate-table
/// cache when it is there (`read_reaction_from_cache`, `:350-458`), else
/// created, which fills the run's lazy caches (#1656), and then written to
/// the cache (`write_reaction_to_cache`, `:462-514`).
pub(crate) fn build_rate_tables_in_run_with_policy(
    reactions: &[ReactionInfo],
    st: &mut RatesRunState,
    rate_overrides: &[(String, Arc<RateTable1D>)],
    use_default_rate_tables: bool,
) -> Result<Vec<Arc<Vec<CubicCoeffs>>>, NetError> {
    let cat = RatesCatalog::builtin();
    let mut override_map: HashMap<String, Arc<RateTable1D>> =
        HashMap::with_capacity(rate_overrides.len());
    for (name, tbl) in rate_overrides {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            continue;
        }
        let known_in_net = reactions.iter().any(|r| r.name == trimmed);
        if !known_in_net && cat.reaction_id_by_name(trimmed).is_none() {
            return Err(NetError::InvalidReactionOrIso(format!(
                "unknown reaction '{trimmed}' in filename_of_special_rate"
            )));
        }
        override_map.insert(trimmed.to_string(), Arc::clone(tbl));
    }
    // `raw_rates_records(ir)% use_rate_table`.
    let use_rate_table = |name: &str| {
        override_map.contains_key(name)
            || (use_default_rate_tables
                && cat
                    .reaction_id_by_name(name)
                    .and_then(|id| cat.reaction_by_id(id).ok())
                    .is_some_and(|r| r.op_code == 1))
    };
    // `which` of `rates_support.f90:369-380, 476-485`.
    let which_of = |st: &RatesRunState, name: &str| -> i32 {
        let reverse_is_table = st.reverse_of(name).is_some_and(use_rate_table);
        i32::from(!(use_rate_table(name) || reverse_is_table))
    };
    let grid = rattab_grid();
    let cache_dir = match st.cache() {
        RateTableCache::Off => None,
        RateTableCache::Dir(d) => Some(d.clone()),
    };
    let suffix = st.cache_suffix().to_string();

    // `rates_support.f90:212-224`: read what the cache holds.
    let mut values: Vec<Option<Arc<Vec<f64>>>> = vec![None; reactions.len()];
    if let Some(dir) = &cache_dir {
        for (k, rxn) in reactions.iter().enumerate() {
            if which_of(st, &rxn.name) != 1 {
                continue;
            }
            if let Some(v) =
                read_reaction_from_cache(dir, &rxn.name, &suffix, 1, &grid)
            {
                values[k] = Some(Arc::new(v));
                st.record_read();
            }
        }
    }

    // `rates_support.f90:244-274`: the first temperature evaluates every
    // created table in net order, which is when the lazy caches fill; the
    // later temperatures see what that pass filled, so a reaction whose
    // reverse it filled and whose reverse is a rate table switches to
    // detailed balance from the second temperature on
    // (`raw_rates.f90:84-118`).
    let source_of = |st: &RatesRunState, rxn: &ReactionInfo| {
        let rev_name = st.reverse_of(&rxn.name).map(str::to_string);
        let custom = !override_map.is_empty()
            && (override_map.contains_key(&rxn.name)
                || rev_name
                    .as_deref()
                    .is_some_and(|rn| override_map.contains_key(rn)));
        custom.then_some(TableSource::Custom(rev_name))
    };
    let mut plan: Vec<(usize, TableSource)> = Vec::new();
    for (k, rxn) in reactions.iter().enumerate() {
        if values[k].is_some() {
            continue;
        }
        let src = match source_of(st, rxn) {
            Some(custom) => custom,
            None if rxn.op_code == 0 || (!use_default_rate_tables && rxn.op_code == 1) => {
                let (rev, lo, hi) = st.default_reaclib_entries(&rxn.name)?;
                TableSource::Reaclib(rev, lo, hi)
            }
            None => TableSource::Other,
        };
        plan.push((k, src));
    }
    let plan: Vec<(usize, TableSource, TableSource)> = plan
        .into_iter()
        .map(|(k, first)| {
            let rest = source_of(st, &reactions[k]).unwrap_or(first.clone());
            (k, first, rest)
        })
        .collect();

    let logttab = global_logttab();
    let ttab = global_ttab();
    let memo = RATTAB_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    // `rates_other_rate_get` (`raw_rates.f90:754-756`); the process-wide memo
    // holds hook-free tables only.
    let hook = st.other_rate_get();
    let hook = hook.as_deref();
    let memo = if hook.is_some() { None } else { Some(memo) };
    let eval_on = |rxn: &ReactionInfo,
                   src: &TableSource,
                   lt: &[f64],
                   tt: &[f64]|
     -> Result<Vec<f64>, NetError> {
        match src {
            // `eval_table` and `eval_table_reverse` return before the hook
            // (`raw_rates.f90:84-118`).
            TableSource::Custom(rev_name) => raw_table_values(
                rxn,
                lt,
                tt,
                "overridden reaction",
                None,
                |t, tf| {
                    eval_reaction_raw_with_overrides(
                        cat,
                        rxn,
                        t,
                        tf,
                        &override_map,
                        rev_name.as_deref(),
                    )
                    .map(|r| (r, Ok(())))
                },
            ),
            // `do_default` (`raw_rates.f90:762-770`): `ierr` stays 0.
            TableSource::Reaclib(rev, lo, hi) => {
                raw_table_values(rxn, lt, tt, "reaction", hook, |_, tf| {
                    eval_reaclib_range(cat, *lo, *hi, tf.t9).map(
                        |(lambda, _, rlambda, _)| {
                            (if *rev { rlambda } else { lambda }, Ok(()))
                        },
                    )
                })
            }
            TableSource::Other => {
                let hook = if rxn.op_code == 1 { None } else { hook };
                raw_table_values(rxn, lt, tt, "reaction", hook, |t, tf| {
                    eval_reaction_raw_parts(cat, rxn, t, tf)
                })
            }
        }
    };
    let created: Vec<(usize, Arc<Vec<f64>>)> = plan
        .par_iter()
        .map(|(k, first, rest)| {
            let rxn = &reactions[*k];
            let key = match (first == rest, first) {
                (false, _) | (true, TableSource::Custom(_)) => None,
                (true, TableSource::Reaclib(rev, lo, hi)) => {
                    Some(format!("{}#{rev}#{lo}#{hi}", rxn.name))
                }
                (true, TableSource::Other) => Some(rxn.name.clone()),
            };
            let key = key.filter(|_| memo.is_some());
            if let (Some(key), Some(memo)) = (&key, memo) {
                if let Some(y) =
                    memo.lock().ok().and_then(|m| m.get(key).cloned())
                {
                    return Ok((*k, y));
                }
            }
            let mut y = eval_on(rxn, rest, logttab, ttab)?;
            if first != rest {
                y[0] = eval_on(rxn, first, &logttab[..1], &ttab[..1])?[0];
            }
            let y = Arc::new(y);
            if let (Some(key), Some(memo)) = (key, memo) {
                if let Ok(mut m) = memo.lock() {
                    m.insert(key, Arc::clone(&y));
                }
            }
            Ok((*k, y))
        })
        .collect::<Result<Vec<_>, NetError>>()?;

    // `rates_support.f90:308-314`: write every created table.
    for (k, y) in created {
        let name = &reactions[k].name;
        let which = which_of(st, name);
        st.record_created(name, which);
        if let Some(dir) = &cache_dir {
            if let Err(e) =
                write_reaction_to_cache(dir, name, &suffix, which, &grid, &y)
            {
                // Upstream reports and carries on (`rates_support.f90:493-496`).
                eprintln!("{e}");
            }
        }
        values[k] = Some(y);
    }

    reactions
        .iter()
        .zip(values)
        .map(|(rxn, y)| {
            let y =
                y.ok_or_else(|| NetError::MissingReaction(rxn.name.clone()))?;
            shared_spline(rxn, logttab, &y)
        })
        .collect()
}
