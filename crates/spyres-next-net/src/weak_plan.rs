// SPDX-License-Identifier: GPL-3.0-or-later
//! Weak rates of a network resolved once (#2228).
//!
//! The frozen `eval1_weak_rate` (`spyres_net::weak_eval`, MESA's
//! `eval1_weak_rate` in `net/private/net_derivs.f90:1600-1640`) looks up,
//! at every call, the two nuclides of the reaction by id, the weak table by
//! the pair of names, and the low-temperature rate by reaction name (the
//! last also evaluates a REACLIB term at `T9 = 0.01`). None of these depend
//! on the zone. [`WeakRate::resolve`] does them once, and
//! [`WeakRate::eval`] repeats the rest of the frozen arithmetic in the same
//! order, so its results are the frozen ones bit for bit (oracle test
//! `weak_plan_matches_eval1_weak_rate_bit_for_bit` in `tests/a21_contract.rs`).
//!
//! Only the path without special weak rates (`do_ecapture`) and without
//! Suzuki tables is resolved; a network with special weak rates keeps the
//! frozen call.

use spyres_chem::NuclideCatalog;
use spyres_const::LN2;
use spyres_net::{NetError, NetGeneralInfo};
use spyres_rates::tfactors::eval_reaclib_terms;
use spyres_rates::types::{ReaclibTerm, DEFAULT_REACLIB_MIN_T9};
use spyres_rates::weak::{
    try_eval_weak_reaction_with_table_ierr, weaklib_blend,
};
use spyres_rates::{RatesCatalog, WeakTable};

/// One weak reaction with its zone-independent data looked up.
#[derive(Debug, Clone)]
pub struct WeakRate {
    name: String,
    pair: [u16; 2],
    lhs: String,
    rhs: String,
    lhs_z: usize,
    /// The built-in table of the pair (`None`: the pair has none, which
    /// is an error at evaluation unless a user table replaces it).
    builtin: Option<&'static WeakTable>,
    /// MESA's `weak_lowT_rate` of the reaction.
    low: f64,
}

/// A weak rate and its logarithmic derivatives (s^-1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeakValue {
    /// Rate.
    pub rate: f64,
    /// `d rate / d ln T`.
    pub d_dln_t: f64,
    /// `d rate / d ln rho`.
    pub d_dln_rho: f64,
}

impl WeakRate {
    /// Looks up reaction `name` with nuclide ids `pair` (both non-zero).
    /// `None` when either id is zero or unknown, where the frozen call
    /// returns zero or an error at every zone; the caller keeps the
    /// frozen call there.
    #[must_use]
    pub fn resolve(name: &str, pair: [u16; 2]) -> Option<Self> {
        if pair[0] == 0 || pair[1] == 0 {
            return None;
        }
        let nuclides = NuclideCatalog::builtin_ref();
        let lhs = nuclides.get_by_id(pair[0] as usize)?;
        let rhs = nuclides.get_by_id(pair[1] as usize)?;
        let cat = RatesCatalog::builtin();
        Some(Self {
            name: name.to_owned(),
            pair,
            lhs: lhs.name.clone(),
            rhs: rhs.name.clone(),
            lhs_z: lhs.z,
            builtin: cat.weak_by_pair(&lhs.name, &rhs.name).ok(),
            low: low_t_rate(cat, name, pair[0], pair[1]),
        })
    }

    /// The rate at `t` (K), `ye` and `rho` (g cm^-3) with weaklib on, no
    /// Suzuki tables and a rate factor of 1, as the frozen
    /// `eval1_weak_rate(1, name, pair, t, ye, rho, 0, 0, 1, false,
    /// g.user_weak_table(pair), None)` computes it.
    ///
    /// # Errors
    /// Where the frozen call fails: a pair without a table, a failed table
    /// evaluation, or a non-finite final weaklib channel.
    pub fn eval(
        &self,
        g: &NetGeneralInfo,
        t: f64,
        ye: f64,
        rho: f64,
    ) -> Result<WeakValue, NetError> {
        let t9 = t * 1.0e-9;
        let ye_rho = ye * rho;
        let table = match (g.user_weak_table(self.pair), self.builtin) {
            (Some(u), _) => u,
            (None, Some(b)) => b,
            (None, None) => {
                return Err(NetError::IntegrationError(format!(
                    "weak reaction '{}' ({} -> {}): no weak table for the pair",
                    self.name, self.lhs, self.rhs
                )))
            }
        };
        let (mut ev, wk_ierr) = try_eval_weak_reaction_with_table_ierr(
            table, &self.lhs, &self.rhs, t9, ye_rho, false,
        )
        .map_err(|e| {
            NetError::IntegrationError(format!(
                "weak reaction '{}' ({} -> {}): {e}",
                self.name, self.lhs, self.rhs
            ))
        })?;
        // `eval_weak_blended_no_special_ierr` (spyres_net::weak_eval) with
        // `has_weaklib = true`, in its order.
        if self.low > 0.0 {
            let blend = weaklib_blend();
            let (t_off, t_on) = if self.lhs_z >= blend.weaklib_blend_hi_z {
                (
                    blend.t9_weaklib_full_off_hi_z,
                    blend.t9_weaklib_full_on_hi_z,
                )
            } else {
                (blend.t9_weaklib_full_off, blend.t9_weaklib_full_on)
            };
            let (alfa, d_alfa_dln_t) = if t9 >= t_on {
                (1.0, 0.0)
            } else if t9 > t_off {
                ((t9 - t_off) / (t_on - t_off), t9 / (t_on - t_off))
            } else {
                (0.0, 0.0)
            };
            let beta = 1.0 - alfa;
            let raw_lam = ev.lambda;
            ev.lambda = alfa * raw_lam + beta * self.low;
            ev.dlambda_dln_t =
                alfa * ev.dlambda_dln_t + d_alfa_dln_t * (ev.lambda - self.low);
            ev.dlambda_dln_rho *= alfa;
        }
        if wk_ierr {
            return Err(NetError::IntegrationError(format!(
                "weak reaction '{}' final-channel weaklib ierr!=0 \
                 (eval_weak.f90:237)",
                self.name
            )));
        }
        // `eval1_weak_rate`: times `weak_rate_factor = 1`.
        Ok(WeakValue {
            rate: ev.lambda * 1.0,
            d_dln_t: ev.dlambda_dln_t * 1.0,
            d_dln_rho: ev.dlambda_dln_rho * 1.0,
        })
    }
}

/// MESA's weaklib-only REACLIB placeholder (as the frozen
/// `is_weaklib_placeholder`, `rates/private/reaclib_input.f90:279-294`).
fn is_weaklib_placeholder(term: &ReaclibTerm) -> bool {
    term.chapter == 1
        && term.rflag == b'w'
        && term.coeffs == [-99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

/// `weak_lowT_rate` with weaklib on, as the frozen `weak_low_t_rate`
/// (`spyres_net::weak_eval`, `rates/private/rates_initialize.f90:403-459`).
fn low_t_rate(cat: &RatesCatalog, name: &str, lhs: u16, rhs: u16) -> f64 {
    if cat.reaction_id_by_name(name).is_none() {
        if let Ok((is_rev, terms)) = cat.reaclib_terms(name) {
            if !terms.is_empty() {
                let slice = &terms[terms.len() - 1..];
                if is_weaklib_placeholder(&slice[0]) {
                    return -1.0;
                }
                let (fw, _, rv, _) = eval_reaclib_terms(
                    slice,
                    0.01,
                    DEFAULT_REACLIB_MIN_T9,
                    false,
                );
                return if is_rev { rv } else { fw };
            }
        }
        return -1.0;
    }
    if let Some((half_life, _)) = cat.weak_info_by_ids(lhs, rhs) {
        if half_life > 0.0 {
            return LN2 / half_life;
        }
    }
    -1.0e-99
}
