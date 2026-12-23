// SPDX-License-Identifier: GPL-3.0-or-later
//! Blackbody UBV filter photometry from `stella/src/ubv.f:1-137` (`#172`).
//! Truncated `COMMON /COLOR/` omitting `MR`, `MI`, `LubvR`, `LubvI` is tracked
//! in `#2176`.

use spyres_math::crlibm::{exp_rn, log10_rn};

use crate::constants::ULGR;
use crate::strad_state::StradState;

const FIU: [f64; 5] = [
    8.767_293_5e-03,
    5.068_359_1e-02,
    1.592_887_5e-01,
    3.187_543_3e-01,
    1.171_048_7e-01,
];
const FIB: [f64; 6] = [
    1.836_253_3e-03,
    3.584_218_6e-02,
    1.070_949_2e-01,
    1.365_161_2e-01,
    1.105_187_6e-01,
    4.117_589_9e-02,
];
const FIV: [f64; 8] = [
    8.652_097_8e-03,
    6.143_711_7e-02,
    1.756_365_6e-01,
    2.162_199_5e-01,
    1.734_065_3e-01,
    8.394_212_3e-02,
    1.242_497_8e-02,
    3.467_745_5e-03,
];
const WLU: [f64; 5] = [
    3.182_568_3e-01,
    3.313_492_8e-01,
    3.479_062_3e-01,
    3.681_484_9e-01,
    3.922_658_2e-01,
];
const WLB: [f64; 6] = [
    3.722_946_1e-01,
    3.888_796_7e-01,
    4.115_987_9e-01,
    4.406_829_1e-01,
    4.763_960_2e-01,
    5.190_752_9e-01,
];
const WLV: [f64; 8] = [
    4.854_031_3e-01,
    4.994_366_4e-01,
    5.186_605_1e-01,
    5.432_701_6e-01,
    5.734_889_4e-01,
    6.096_021_7e-01,
    6.519_777_6e-01,
    7.010_921_9e-01,
];

/// Port of `FUNCTION FP(X)` (`stella/src/ubv.f:121-137`).
#[must_use]
pub fn fp(tph: f64, x: f64) -> f64 {
    const C1: f64 = 0.110_952_14;
    const C2: f64 = 14.387_7;
    let tpubv = tph * 1.0e-3;
    let mut yy = (x * tpubv) / C2;
    if yy <= 0.0 {
        return 0.0;
    }
    yy = exp_rn(-1.0 / yy);
    if yy == 0.0 {
        return 0.0;
    }
    yy /= 1.0 - yy;
    let inner = C1 * tpubv * x;
    let i2 = inner * inner;
    let mut z = x * (i2 * i2);
    z /= yy;
    if z == 0.0 {
        return 0.0;
    }
    1.0 / z
}

/// Port of `SUBROUTINE UBV` (`stella/src/ubv.f:1-120`).
///
/// Note upstream `ubv.f:87` declares a shorter `COMMON /COLOR/` omitting
/// `MR`, `MI`, `LubvR`, `LubvI`, so only `MBOL`, `MU`, `MB`, `MV` are written
/// here (first four `REAL*8` slots match the full layout).
pub fn ubv(state: &mut StradState) {
    let tpubv = state.tph * 1.0e-3;
    let r = 5.0 * (log10_rn(state.rph / 6.96) + ULGR - 10.0);
    state.mbol = 12.37 - 10.0 * log10_rn(tpubv) - r;

    let mut qu = 0.0_f64;
    let mut qb = 0.0_f64;
    let mut qv = 0.0_f64;
    for i in 0..5 {
        qu += FIU[i] * fp(state.tph, WLU[i]);
    }
    for i in 0..6 {
        qb += FIB[i] * fp(state.tph, WLB[i]);
    }
    for i in 0..8 {
        qv += FIV[i] * fp(state.tph, WLV[i]);
    }
    let bcu = if qu == 0.0 {
        -1.0e75
    } else {
        2.5 * log10_rn(qu)
    };
    let bcb = if qb == 0.0 {
        -1.0e75
    } else {
        2.5 * log10_rn(qb)
    };
    let bcv = if qv == 0.0 {
        -1.0e75
    } else {
        2.5 * log10_rn(qv)
    };
    state.mu = state.mbol - bcu;
    state.mb = state.mbol - bcb;
    state.mv = state.mbol - bcv;
}
