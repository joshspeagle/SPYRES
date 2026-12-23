// SPDX-License-Identifier: GPL-3.0-or-later
//! Multigroup Rosseland mean opacity and finite-difference derivatives from
//! `stella/src/oparon.f:1-146` (`#172`).

use crate::constants::{NFREQ, URHO};
use crate::error::StellaError;
use crate::hapsepnc::happa;
use crate::strad_state::{blackd_fn, StradState, DELTA};

/// Port of `SUBROUTINE Opacit` (`stella/src/oparon.f:1-146`).
///
/// Exported as `oparon::opacit` (`oparon_opacit` at crate root) to stay
/// distinct from S1a's [`crate::opazr::opacit`].
///
/// Upstream `oparon.f:119-123` assigns `Tp = Tp + DTp` before evaluating
/// `BLACKD(L, Tp + DTp)`, so the temperature-perturbed Rosseland weights are
/// evaluated at `Tp_old + 2 * DTp` (`#2169`). This port reproduces that
/// expression verbatim.
///
/// # Errors
/// Propagates any error returned by [`happa`].
pub fn opacit(state: &mut StradState) -> Result<(), StellaError> {
    let mut sum_dwn = 0.0_f64;
    let mut sum_up = 0.0_f64;
    happa(state)?;
    for l in 1..=NFREQ {
        let bd = blackd_fn(state, l, state.eos.tp) * state.weight[l - 1];
        sum_dwn += bd;
        sum_up += bd / state.happal[l - 1];
    }
    let cap_ros = sum_dwn / ((sum_up * state.ur) * URHO);
    state.eos.cappa = cap_ros;
    let save_happal = state.happal;

    let tp_old = state.eos.tp;
    let xe_old = state.eos.xe;
    let dtp = tp_old * DELTA;
    state.eos.xe = xe_old + state.eos.xet * dtp;
    sum_dwn = 0.0;
    sum_up = 0.0;
    state.eos.tp = tp_old + dtp;
    happa(state)?;
    // Upstream quirk (`oparon.f:119-123`, `#2169`): `Tp` was already bumped by
    // `DTp`, so `BLACKD(L, Tp + DTp)` evaluates at `Tp_old + 2 * DTp`.
    let tp_for_bd = state.eos.tp + dtp;
    for l in 1..=NFREQ {
        let bd = blackd_fn(state, l, tp_for_bd) * state.weight[l - 1];
        sum_dwn += bd;
        sum_up += bd / state.happal[l - 1];
    }
    let cap_ros_t = sum_dwn / ((sum_up * state.ur) * URHO);
    state.eos.capt = (cap_ros_t - state.eos.cappa) / dtp;

    let pl_old = state.eos.pl;
    state.eos.pl = pl_old * (1.0 + DELTA);
    state.eos.xe = xe_old + state.eos.xepl * DELTA;
    sum_dwn = 0.0;
    sum_up = 0.0;
    state.eos.tp = tp_old;
    happa(state)?;
    for l in 1..=NFREQ {
        let bd = blackd_fn(state, l, tp_old) * state.weight[l - 1];
        sum_dwn += bd;
        sum_up += bd / state.happal[l - 1];
    }
    let cap_ros_pl = sum_dwn / ((sum_up * state.ur) * URHO);
    state.eos.cappl = (cap_ros_pl - state.eos.cappa) / DELTA;

    state.eos.pl = pl_old;
    state.eos.xe = xe_old;
    state.happal = save_happal;
    Ok(())
}
