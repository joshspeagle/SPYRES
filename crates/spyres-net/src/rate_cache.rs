// SPDX-License-Identifier: GPL-3.0-or-later
//! Cached 10,001-point `interp_m3q` nuclear reaction rate tables and FNV-1a
//! network identity fingerprinting (`rates/private/rates_support.f90`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use spyres_const::LN10;
use spyres_interp1d::{interp_m3q, CubicCoeffs};
use spyres_math::{exp, exp10};
use spyres_rates::{
    eval_reaction_raw, eval_reaction_raw_with_overrides, RateTable1D,
    RatesCatalog, ReactionInfo, TFactors,
};
use spyres_utils::is_bad;

use crate::reverse_pairs::reactions_are_stoichiometric_reverses;
use crate::types::{
    NetError, NetGeneralInfo, NRATTAB, RATTAB_THI, RATTAB_TLO, RATTAB_TSTP,
};

/// Upper bound on caller `rate_factors` in `do_get_raw_rates`
/// (`rates/public/rates_def.f90:822`, `rates/private/rates_support.f90:120`).
pub const MAX_SAFE_RATE_FOR_ANY_TEMP: f64 = 1.0e40;

static LOGTTAB: OnceLock<Vec<f64>> = OnceLock::new();
static TTAB: OnceLock<Vec<f64>> = OnceLock::new();
static RATTAB_CACHE: OnceLock<Mutex<HashMap<String, Arc<Vec<CubicCoeffs>>>>> =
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

/// Evaluates raw unscreened reaction rates from `splines` and `logttab`,
/// handling both multi-point cubic tables (`nrattab > 1`) and single-temperature
/// tables (`nrattab == 1`) plus the `max_safe_rate_for_any_temp` stop
/// (`do_get_raw_rates` in `rates/private/rates_support.f90:33-179`).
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
    let nrattab = logttab.len();
    let clamped = log_t_in >= cap_logt;
    let logtemp = if clamped { cap_logt } else { log_t_in };

    let (k, dt) = if nrattab > 1 {
        if !logtemp.is_finite() || logtemp > RATTAB_THI {
            return Err(NetError::IntegrationError(format!(
                "logT={logtemp} exceeds RATTAB_THI={RATTAB_THI}"
            )));
        }
        let iat0 = ((logtemp - RATTAB_TLO) / RATTAB_TSTP) as isize + 1;
        let iat = iat0 - 1;
        let mut idx = iat.clamp(1, (nrattab as isize) - 3) as usize;
        while idx > 0 && logtemp < logttab[idx] {
            idx -= 1;
        }
        while idx + 1 < nrattab && logtemp > logttab[idx + 1] {
            idx += 1;
        }
        (idx, logtemp - logttab[idx])
    } else {
        (0, 0.0)
    };
    let bt_ln10 = btemp * LN10;

    for (i, rxn) in reactions.iter().enumerate() {
        let mut dtab = match rxn.ye_exp {
            1 => ye,
            2 => ye * ye,
            _ => 1.0,
        };
        let irho = rxn.rho_exp;
        match irho {
            1 => dtab *= bden,
            2 => dtab = (dtab * bden) * bden,
            3 => dtab = ((dtab * bden) * bden) * bden,
            4 => dtab = (((dtab * bden) * bden) * bden) * bden,
            _ => {}
        }
        let ddtab = f64::from(irho) * dtab / bden;
        let fac = rate_factors.get(i).copied().unwrap_or(1.0);
        if fac > MAX_SAFE_RATE_FOR_ANY_TEMP {
            return Err(NetError::IntegrationError(format!(
                "rate_factors[{i}]={fac} exceeds max_safe_rate_for_any_temp={MAX_SAFE_RATE_FOR_ANY_TEMP} for reaction '{}'",
                rxn.name
            )));
        }
        let c = &splines[i][k];
        if nrattab > 1 {
            let poly = c[0] + dt * (c[1] + dt * (c[2] + dt * c[3]));
            let dpoly = c[1] + 2.0 * dt * (c[2] + 1.5 * dt * c[3]);
            let r = poly * dtab;
            rate_raw[i] = r * fac;
            rate_raw_drho[i] = (r * ddtab / dtab) * fac;
            rate_raw_dt[i] = if clamped {
                0.0
            } else {
                (dpoly * dtab / bt_ln10) * fac
            };
        } else {
            // Single-temperature table branch (`rates/private/rates_support.f90:111-116,128-133`).
            let base = c[0] * dtab;
            rate_raw[i] = base * fac;
            rate_raw_dt[i] = 0.0 * fac;
            rate_raw_drho[i] = (base * ddtab / dtab) * fac;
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
    let mut y = Vec::with_capacity(NRATTAB);
    for idx in 0..NRATTAB {
        let tf = TFactors::from_log_t(logttab[idx], ttab[idx]);
        let raw = eval_fn(ttab[idx], &tf).map_err(|e| {
            NetError::IntegrationError(format!(
                "failed to evaluate {label} '{}': {e}",
                rxn.name
            ))
        })?;
        // Weaklib-only reactions hold `-99.0` in REACLIB slot 1 so raw table
        // evaluation yields `exp(-99.0)` instead of the `-1.0` sentinel.
        let rate = if rxn.op_code == 2 && raw < 0.0 {
            exp(-99.0_f64)
        } else {
            raw
        };
        if is_bad(rate) {
            return Err(NetError::IntegrationError(format!(
                "non-finite rate {rate} while building {label} '{}' at logT={}",
                rxn.name, logttab[idx]
            )));
        }
        y.push(rate);
    }
    let coeffs = interp_m3q(logttab, &y).map_err(|e| {
        NetError::IntegrationError(format!(
            "failed to spline {label} '{}': {e}",
            rxn.name
        ))
    })?;
    Ok(Arc::new(coeffs))
}

pub(crate) fn build_rate_tables_with_overrides(
    reactions: &[ReactionInfo],
    rev_map: &HashMap<usize, usize>,
    rate_overrides: &[(String, Arc<RateTable1D>)],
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

    let id_to_name: HashMap<usize, &str> =
        reactions.iter().map(|r| (r.id, r.name.as_str())).collect();
    let override_infos: Vec<(&str, &ReactionInfo)> = override_map
        .keys()
        .filter_map(|name| {
            reactions
                .iter()
                .find(|r| r.name == *name)
                .or_else(|| {
                    cat.reaction_id_by_name(name)
                        .and_then(|id| cat.reaction_by_id(id).ok())
                })
                .map(|info| (name.as_str(), info))
        })
        .collect();

    let find_reverse_name = |rxn: &ReactionInfo| -> Option<String> {
        if let Some(&r_id) = rev_map.get(&rxn.id) {
            if let Some(&r_name) = id_to_name.get(&r_id) {
                return Some(r_name.to_string());
            }
        }
        if !override_map.is_empty() {
            for &(ov_name, ov_info) in &override_infos {
                if reactions_are_stoichiometric_reverses(rxn, ov_info) {
                    return Some(ov_name.to_string());
                }
            }
        }
        None
    };

    let mut custom_indices: Vec<(usize, Option<String>)> = Vec::new();
    let mut default_rxns: Vec<&ReactionInfo> = Vec::new();
    for (idx, rxn) in reactions.iter().enumerate() {
        let rev_name = find_reverse_name(rxn);
        let needs_custom = !override_map.is_empty()
            && (override_map.contains_key(&rxn.name)
                || rev_name
                    .as_deref()
                    .is_some_and(|rn| override_map.contains_key(rn)));
        if needs_custom {
            custom_indices.push((idx, rev_name));
        } else {
            default_rxns.push(rxn);
        }
    }

    let cache_mutex = RATTAB_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut uncached = Vec::new();
    {
        let guard = cache_mutex.lock().map_err(|e| {
            NetError::IntegrationError(format!(
                "rate table cache mutex poisoned: {e}"
            ))
        })?;
        for rxn in &default_rxns {
            if !guard.contains_key(&rxn.name) {
                uncached.push((*rxn).clone());
            }
        }
    }
    if !uncached.is_empty() {
        let logttab = global_logttab();
        let ttab = global_ttab();
        let built: Vec<(String, Arc<Vec<CubicCoeffs>>)> = uncached
            .par_iter()
            .map(|rxn| {
                let arc_coeffs = spline_reaction_rate_table(
                    rxn,
                    logttab,
                    ttab,
                    "reaction",
                    |t, tf| eval_reaction_raw(cat, rxn, t, tf),
                )?;
                Ok((rxn.name.clone(), arc_coeffs))
            })
            .collect::<Result<Vec<_>, NetError>>()?;
        let mut guard = cache_mutex.lock().map_err(|e| {
            NetError::IntegrationError(format!(
                "rate table cache mutex poisoned: {e}"
            ))
        })?;
        for (name, arc_c) in built {
            guard.insert(name, arc_c);
        }
    }

    let custom_built: HashMap<usize, Arc<Vec<CubicCoeffs>>> =
        if custom_indices.is_empty() {
            HashMap::new()
        } else {
            let logttab = global_logttab();
            let ttab = global_ttab();
            custom_indices
                .par_iter()
                .map(|(rxn_idx, rev_name)| {
                    let rxn = &reactions[*rxn_idx];
                    let arc_coeffs = spline_reaction_rate_table(
                        rxn,
                        logttab,
                        ttab,
                        "overridden reaction",
                        |t, tf| {
                            eval_reaction_raw_with_overrides(
                                cat,
                                rxn,
                                t,
                                tf,
                                &override_map,
                                rev_name.as_deref(),
                            )
                        },
                    )?;
                    Ok((*rxn_idx, arc_coeffs))
                })
                .collect::<Result<HashMap<_, _>, NetError>>()?
        };

    let guard = cache_mutex.lock().map_err(|e| {
        NetError::IntegrationError(format!(
            "rate table cache mutex poisoned: {e}"
        ))
    })?;
    reactions
        .iter()
        .enumerate()
        .map(|(idx, rxn)| {
            if let Some(arc_c) = custom_built.get(&idx) {
                Ok(Arc::clone(arc_c))
            } else {
                guard
                    .get(&rxn.name)
                    .map(Arc::clone)
                    .ok_or_else(|| NetError::MissingReaction(rxn.name.clone()))
            }
        })
        .collect()
}
