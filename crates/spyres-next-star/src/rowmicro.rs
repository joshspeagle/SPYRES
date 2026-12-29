// SPDX-License-Identifier: GPL-3.0-or-later
//! Microphysics of the accepted state for the history row and the energy
//! check, from the engine's held values shifted to first order (`#2225`).
//!
//! At the end of a step the engine holds EOS, opacity and neutrino data
//! evaluated at the last Newton iterate in zones a cache kept (at
//! [`Derived::kept_inputs`]), and the structure's network output of the
//! last iterate. The accepted state differs from those inputs by the last
//! Newton correction. Each held value `v` is carried to the state's `ln rho`,
//! `ln T` with its own partials, `v + dv/dln rho * dln rho + dv/dln T *
//! dln T`, whose error is second order in the correction. A zone is
//! evaluated afresh instead when that first-order change exceeds a
//! relative limit in any field (the guard), when its held data belong to
//! another composition, or when no held data of the state's mesh exist.
//!
//! A rotating sample of zones (every `stride`-th, shifted by one each step)
//! is also evaluated afresh, and its shifted values compared with the fresh
//! ones: a provider that disagrees with itself between the solve and the
//! row (a fault planted in one stage, a stale cache) shows there at full
//! size, while the shift itself leaves only its second-order error.

use spyres_next_engine::micro::{
    Field, NetOut, ThermoBatch, NUM_EPS_CATEGORIES,
};
use spyres_next_engine::state::{Derived, SpeciesMajor, State};

use crate::error::ToyError as StarError;
use crate::physics::abar_zbar;
use crate::run::Micro;
use crate::species::Species;

/// How the history row and the energy check get the accepted state's
/// microphysics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RowMicro {
    /// A fresh evaluation of every zone by every provider.
    Fresh,
    /// The engine's held values shifted to first order, with the guard and
    /// the rotating sample (default).
    Shifted {
        /// Largest relative first-order change `|dv| / |v|` of any field
        /// kept by the shift; a zone above it is evaluated afresh.
        limit: f64,
        /// Every `stride`-th zone is evaluated afresh and compared, at a
        /// phase that advances by one each step; `0` turns the sample off.
        stride: usize,
    },
}

/// The guard limit of [`RowMicro::Shifted`] by default: the largest
/// relative first-order change kept (`#2225`). Set by measurement on the
/// timing star: at `5e-4` the largest difference of `log_Lnuc` from a fresh
/// evaluation is `2.4e-8` relative over 50 steps at the coarse resolution
/// (`1.6e-7` at `1e-3`, `5.8e-7` at `1e-2`) and `2.5e-8` over 200 steps
/// at the fine one, with about one zone in ten evaluated afresh.
pub const DEFAULT_SHIFT_LIMIT: f64 = 5e-4;

/// The sample stride of [`RowMicro::Shifted`] by default: every zone is
/// compared once in ten steps.
pub const DEFAULT_SAMPLE_STRIDE: usize = 10;

impl Default for RowMicro {
    fn default() -> Self {
        Self::Shifted {
            limit: DEFAULT_SHIFT_LIMIT,
            stride: DEFAULT_SAMPLE_STRIDE,
        }
    }
}

/// What the shift did on one step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ShiftStats {
    /// Zones evaluated afresh by the guard (first-order change above the
    /// limit, another composition, or no held data), outside the sample.
    pub guarded: usize,
    /// Zones of the rotating sample (also evaluated afresh; guarded zones
    /// included, with their shifted values).
    pub sampled: usize,
    /// Over the sample: `sum dm |eps_shifted -
    /// eps_fresh| / sum dm |eps_fresh|` of the nuclear heating
    /// (dimensionless; `0` without a sample).
    pub sample_eps: f64,
    /// Over the sample: the largest `|v_shifted - v_fresh| / |v_fresh|` of
    /// the EOS energy, `ln P` and the opacity (dimensionless).
    pub sample_micro: f64,
}

/// The accepted state's microphysics for the row and the energy check:
/// the evaluation, what the shift did (`None` for a fresh one) and which
/// zones hold an exact evaluation at the state (`None` when all do; in
/// the shifted form the guarded and the sampled zones, `#2225`).
pub type RowEval = ((Derived, NetOut), Option<ShiftStats>, Option<Vec<bool>>);

/// The microphysics of `state` by `mode`, from the engine's held data
/// `held` (for `state`) and the structure's last network inputs `net_in`
/// and output `net_out`. `step` sets the sample's phase.
///
/// # Errors
/// Applies `rec.hist[k] + rec.beta * val[k]` (and `*= rec.beta` on partials)
/// to a **raw** network evaluation `eps_nuc` on active BDF2 zones. Never call
/// on `net_out.eps_nuc` copied from `physics.rs`'s scratch buffer, which
/// already carries the BDF2 transform.
pub(crate) fn apply_bdf2_heat(
    bdf2_heat: Option<&crate::compose::SharedBdf2Heat>,
    state: &State,
    net: &mut NetOut,
) {
    let Some(cell) = bdf2_heat else {
        return;
    };
    let Ok(rec) = cell.lock() else {
        return;
    };
    let nz = state.n_zones();
    if rec.dm.len() != nz
        || rec.hist.len() != nz
        || rec.active.len() != nz
        || rec
            .dm
            .iter()
            .zip(&state.dm)
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return;
    }
    for k in 0..nz {
        if rec.active[k] {
            net.eps_nuc.val[k] = rec.hist[k] + rec.beta * net.eps_nuc.val[k];
            net.eps_nuc.d_ln_rho[k] *= rec.beta;
            net.eps_nuc.d_ln_t[k] *= rec.beta;
        }
    }
}

/// On a provider failure.
#[allow(clippy::too_many_lines)]
pub fn row_micro(
    micro: &Micro,
    mode: RowMicro,
    state: &State,
    held: &Derived,
    net: (&ThermoBatch, &NetOut),
    step: u64,
) -> Result<RowEval, StarError> {
    row_micro_with_bdf2(micro, mode, state, held, net, step, None)
}

/// As [`row_micro`], applying `bdf2_heat` **once** only to fresh network
/// evaluations (never double-applying on zones copied from `physics.rs`'s
/// scratch buffer, which already holds `hist + beta * f_live`).
#[allow(clippy::too_many_lines)]
pub fn row_micro_with_bdf2(
    micro: &Micro,
    mode: RowMicro,
    state: &State,
    held: &Derived,
    net: (&ThermoBatch, &NetOut),
    step: u64,
    bdf2_heat: Option<&crate::compose::SharedBdf2Heat>,
) -> Result<RowEval, StarError> {
    let RowMicro::Shifted { limit, stride } = mode else {
        let mut eval = micro.evaluate(state)?;
        apply_bdf2_heat(bdf2_heat, state, &mut eval.1);
        return Ok((eval, None, None));
    };
    let (net_in, net_out) = net;
    let nz = state.n_zones();
    let ns = state.x.n_species();
    let sized = |f: &Field| f.val.len() == nz;
    let usable = sized(&held.eos.e)
        && sized(&held.kap.kap)
        && sized(&held.neu.eps_neu)
        && sized(&net_out.eps_nuc)
        && net_in.ln_rho.len() == nz
        && net_in.x.n_species() == ns;
    if !usable {
        let all = ShiftStats {
            guarded: nz,
            ..ShiftStats::default()
        };
        let mut eval = micro.evaluate(state)?;
        apply_bdf2_heat(bdf2_heat, state, &mut eval.1);
        return Ok((eval, Some(all), None));
    }
    let mut d = Derived {
        eos: held.eos.clone(),
        kap: held.kap.clone(),
        neu: held.neu.clone(),
        ..Derived::default()
    };
    // The categories are held unshifted (no partials): exact in the
    // guarded and sampled zones, elsewhere those of the structure's last
    // network inputs, within the shift limit of the state in ln rho and
    // ln T times the category's own sensitivity.
    let mut n = NetOut {
        n_species: net_out.n_species,
        eps_nuc: net_out.eps_nuc.clone(),
        eps_cats: if net_out.eps_cats.len() == NUM_EPS_CATEGORIES * nz {
            net_out.eps_cats.clone()
        } else {
            vec![f64::NAN; NUM_EPS_CATEGORIES * nz]
        },
        // The reactions' neutrino losses, held unshifted like the
        // categories (the history's `log_Lneu`).
        eps_neu_nuc: if net_out.eps_neu_nuc.len() == nz {
            net_out.eps_neu_nuc.clone()
        } else {
            vec![f64::NAN; nz]
        },
        ..NetOut::default()
    };
    let mut guarded = vec![false; nz];
    for k in 0..nz {
        let other_x = held.kept_x.get(k * ns).is_some_and(|v| v.is_finite())
            || (0..ns).any(|s| {
                net_in.x.get(s, k).to_bits() != state.x.get(s, k).to_bits()
            });
        let kept = held.kept_inputs.get(k).copied().unwrap_or([f64::NAN; 2]);
        let (lr, lt) = if kept[0].is_finite() && kept[1].is_finite() {
            (kept[0], kept[1])
        } else {
            (state.ln_rho[k], state.ln_t[k])
        };
        let micro_d = (state.ln_rho[k] - lr, state.ln_t[k] - lt);
        let net_d = (
            state.ln_rho[k] - net_in.ln_rho[k],
            state.ln_t[k] - net_in.ln_t[k],
        );
        let mut ok = !other_x;
        for f in fields_mut(&mut d) {
            ok &= shift(f, k, micro_d, limit);
        }
        ok &= shift(&mut n.eps_nuc, k, net_d, limit);
        guarded[k] = !ok;
    }
    let phase = if stride > 0 {
        usize::try_from(step).map_or(0, |s| s % stride)
    } else {
        0
    };
    let sampled: Vec<bool> =
        (0..nz).map(|k| stride > 0 && k % stride == phase).collect();
    let exact: Vec<bool> = (0..nz).map(|k| guarded[k] || sampled[k]).collect();
    let zones: Vec<usize> = (0..nz).filter(|&k| exact[k]).collect();
    let mut tally = ShiftStats {
        guarded: guarded
            .iter()
            .zip(&sampled)
            .filter(|(g, s)| **g && !**s)
            .count(),
        sampled: sampled.iter().filter(|s| **s).count(),
        ..ShiftStats::default()
    };
    if zones.is_empty() {
        return Ok(((d, n), Some(tally), Some(exact)));
    }
    let (fd, mut fnet) = micro.evaluate_batch(
        &subset(&micro.net.species, state, &zones),
        state.model_number,
    )?;
    if let Some(rec) = bdf2_heat.and_then(|c| c.lock().ok()) {
        if rec.dm.len() == nz
            && rec.hist.len() == nz
            && rec.active.len() == nz
            && rec
                .dm
                .iter()
                .zip(&state.dm)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            for (i, &k) in zones.iter().enumerate() {
                if rec.active[k] {
                    fnet.eps_nuc.val[i] =
                        rec.hist[k] + rec.beta * fnet.eps_nuc.val[i];
                    fnet.eps_nuc.d_ln_rho[i] *= rec.beta;
                    fnet.eps_nuc.d_ln_t[i] *= rec.beta;
                }
            }
        }
    }
    let (mut num, mut den) = (0.0, 0.0);
    for (i, &k) in zones.iter().enumerate() {
        if sampled[k] {
            let ef = fnet.eps_nuc.val[i];
            num += state.dm[k] * (n.eps_nuc.val[k] - ef).abs();
            den += state.dm[k] * ef.abs();
            for (a, b) in [
                (&d.eos.e, &fd.eos.e),
                (&d.eos.ln_p, &fd.eos.ln_p),
                (&d.kap.kap, &fd.kap.kap),
            ] {
                let r = (a.val[k] - b.val[i]).abs() / b.val[i].abs();
                tally.sample_micro = tally.sample_micro.max(r);
            }
        }
        for (dst, src) in fields_mut(&mut d).into_iter().zip(fields(&fd)) {
            put(dst, k, src, i);
        }
        put(&mut n.eps_nuc, k, &fnet.eps_nuc, i);
        if let Some(e) = fnet.eps_neu_nuc.get(i) {
            n.eps_neu_nuc[k] = *e;
        }
        let w = NUM_EPS_CATEGORIES;
        if fnet.eps_cats.len() >= (i + 1) * w {
            n.eps_cats[k * w..(k + 1) * w]
                .copy_from_slice(&fnet.eps_cats[i * w..(i + 1) * w]);
        }
    }
    if den > 0.0 {
        tally.sample_eps = num / den;
    }
    Ok(((d, n), Some(tally), Some(exact)))
}

/// Shifts field `f` at zone `k` by `(dln rho, dln T)` to first order;
/// returns whether the relative change was within `limit`.
fn shift(f: &mut Field, k: usize, (dr, dt): (f64, f64), limit: f64) -> bool {
    if dr == 0.0 && dt == 0.0 {
        return true;
    }
    let dv = f.d_ln_rho[k] * dr + f.d_ln_t[k] * dt;
    let v = f.val[k];
    f.val[k] = v + dv;
    dv.abs() <= limit * v.abs()
}

/// Copies zone `i` of `src` into zone `k` of `dst`.
fn put(dst: &mut Field, k: usize, src: &Field, i: usize) {
    dst.val[k] = src.val[i];
    dst.d_ln_rho[k] = src.d_ln_rho[i];
    dst.d_ln_t[k] = src.d_ln_t[i];
}

/// Every shifted field of `d`, in a fixed order.
fn fields_mut(d: &mut Derived) -> [&mut Field; 11] {
    let e = &mut d.eos;
    [
        &mut e.ln_p,
        &mut e.e,
        &mut e.s,
        &mut e.grad_ad,
        &mut e.cp,
        &mut e.gamma1,
        &mut e.chi_rho,
        &mut e.chi_t,
        &mut e.delta,
        &mut d.kap.kap,
        &mut d.neu.eps_neu,
    ]
}

/// [`fields_mut`], shared.
fn fields(d: &Derived) -> [&Field; 11] {
    let e = &d.eos;
    [
        &e.ln_p,
        &e.e,
        &e.s,
        &e.grad_ad,
        &e.cp,
        &e.gamma1,
        &e.chi_rho,
        &e.chi_t,
        &e.delta,
        &d.kap.kap,
        &d.neu.eps_neu,
    ]
}

/// The thermodynamic batch of `zones` of `state`.
pub(crate) fn subset(
    sp: &Species,
    state: &State,
    zones: &[usize],
) -> ThermoBatch {
    let ns = state.x.n_species();
    let mut x = SpeciesMajor::zeros(ns, zones.len());
    let (mut abar, mut zbar) = (Vec::new(), Vec::new());
    for (i, &k) in zones.iter().enumerate() {
        for s in 0..ns {
            x.set(s, i, state.x.get(s, k));
        }
        let (a, z) = abar_zbar(sp, &state.x, k);
        abar.push(a);
        zbar.push(z);
    }
    ThermoBatch {
        first_zone: 0,
        ln_rho: zones.iter().map(|&k| state.ln_rho[k]).collect(),
        ln_t: zones.iter().map(|&k| state.ln_t[k]).collect(),
        abar,
        zbar,
        x,
        eta: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compose::Bdf2HeatRecord;
    use std::sync::{Arc, Mutex};

    #[test]
    fn bdf2_apply_runs_once_matching_reused_solver_scratch() {
        let s = State {
            dm: vec![1.0e30, 2.0e30],
            ..State::default()
        };
        let rec = Arc::new(Mutex::new(Bdf2HeatRecord {
            dm: s.dm.clone(),
            eps: vec![0.0, 0.0],
            hist: vec![3.0e10, 4.0e10],
            active: vec![true, false],
            beta: 2.0 / 3.0,
        }));
        let raw_val = [9.0e10_f64, 5.0e10_f64];
        let raw_dr = [1.5e10_f64, 2.0e10_f64];
        let raw_dt = [1.8e11_f64, 3.0e10_f64];

        // Fresh path: apply_bdf2_heat transforms raw -> hist + beta * raw once.
        let mut fresh = NetOut {
            n_species: 1,
            eps_nuc: Field {
                val: raw_val.to_vec(),
                d_ln_rho: raw_dr.to_vec(),
                d_ln_t: raw_dt.to_vec(),
            },
            ..NetOut::default()
        };
        apply_bdf2_heat(Some(&rec), &s, &mut fresh);

        // Reused scratch path (physics.rs already transformed it once):
        let scratch = NetOut {
            n_species: 1,
            eps_nuc: Field {
                val: vec![3.0e10 + (2.0 / 3.0) * 9.0e10, 5.0e10],
                d_ln_rho: vec![(2.0 / 3.0) * 1.5e10, 2.0e10],
                d_ln_t: vec![(2.0 / 3.0) * 1.8e11, 3.0e10],
            },
            ..NetOut::default()
        };
        for k in 0..2 {
            assert!(
                (fresh.eps_nuc.val[k] - scratch.eps_nuc.val[k]).abs()
                    <= 1.0e-15 * scratch.eps_nuc.val[k].abs()
            );
            assert!(
                (fresh.eps_nuc.d_ln_rho[k] - scratch.eps_nuc.d_ln_rho[k]).abs()
                    <= 1.0e-15 * scratch.eps_nuc.d_ln_rho[k].abs()
            );
            assert!(
                (fresh.eps_nuc.d_ln_t[k] - scratch.eps_nuc.d_ln_t[k]).abs()
                    <= 1.0e-15 * scratch.eps_nuc.d_ln_t[k].abs()
            );
        }
    }
}
