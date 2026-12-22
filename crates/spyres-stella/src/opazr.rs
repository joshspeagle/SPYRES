// SPDX-License-Identifier: GPL-3.0-or-later
//! Approximate Rosseland/absorption opacity from `stella/src/opazr.f:1-42`
//! (`#172`).

use crate::constants::{CCAPS, CCAPZ, CTOMP};
use crate::state::EosState;

const DUSTK: f64 = 1.0e1;
const TP_DUST: f64 = 0.02;
const CNEUTR: f64 = 0.020;

/// Compute `Capab`, `Cappa`, `CapT`, and `CapPl` matching `SUBROUTINE OPACIT`
/// (`stella/src/opazr.f:1-42`).
///
/// Preserves the upstream nested neutral-factor expression
/// `Scap + Cneutr * (Yat(1) + Cneutr * Yat(2))` verbatim (`opazr.f:31`).
pub fn opacit(state: &mut EosState) {
    let tp = state.tp;
    let pl = state.pl;
    let tp_sqrt = state.tp_sqrt;
    let denom = (tp * tp) * tp_sqrt;
    let wcap = CCAPS
        * pl
        * (state.scap + CNEUTR * (state.yat[0] + CNEUTR * state.yat[1]))
        / denom;
    let z_plus_2 = state.z_mean + 2.0;
    let zcap = CCAPZ * (z_plus_2 * z_plus_2) * state.yz_mean * pl / denom;
    let mut capab = wcap * state.xe + zcap;
    if tp < TP_DUST {
        let dt = TP_DUST - tp;
        capab += DUSTK * (dt * dt);
    }
    let cappa = capab + CTOMP * state.xe;
    let mut capt = state.xet * (wcap + CTOMP)
        + (CCAPS * state.xe * state.scap_t
            + CCAPZ
                * z_plus_2
                * (2.0 * state.zmt * state.yz_mean + z_plus_2 * state.yzmt))
            * pl
            / denom
        - 3.5 * (wcap * state.xe + zcap) / tp;
    if tp < TP_DUST {
        capt -= 2.0 * DUSTK * (TP_DUST - tp);
    }
    let cappl = state.xepl * (wcap + CTOMP)
        + (CCAPS * state.xe * state.scap_pl
            + CCAPZ
                * z_plus_2
                * (2.0 * state.zmpl * state.yz_mean + z_plus_2 * state.yzmpl))
            * pl
            / denom
        + (wcap * state.xe + zcap);

    state.capab = capab;
    state.cappa = cappa;
    state.capt = capt;
    state.cappl = cappl;
}
