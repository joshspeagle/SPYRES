#![allow(clippy::missing_panics_doc, clippy::too_many_lines)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Optical-depth zoning (`NTH`) and radius smoothing (`SMOOTH`) from
//! `stella/strad/nthnew.f:1-308` (`#172`).

use crate::constants::{MZON, NATOM, NFREQ, NVARS};
use crate::error::StellaError;
use crate::hapsepnc::happa;
use crate::sahaandd::ursos;
use crate::strad_state::{black_fn, StradState};

const EPTHIN: f64 = 1.0e-1;
const EPTHIC: f64 = 1.0e-3;
const THTTAU: f64 = 15.0;
const DSMTH: f64 = 1.3;

/// Port of `SUBROUTINE NTH(INCND)` (`stella/strad/nthnew.f:1-193`).
///
/// # Errors
/// Propagates errors from [`ursos`] and [`happa`], and returns
/// [`StellaError::UpstreamOutOfBounds`] if `Nzon` is outside `4..=MZON` or
/// `Nfrus` is outside `0..=NFREQ` (`#1759`).
pub fn nth(state: &mut StradState, incnd: i32) -> Result<(), StellaError> {
    let nzon_i32 = state.nzon;
    if !(4..=i32::try_from(MZON).expect("MZON fits i32")).contains(&nzon_i32) {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "nth",
            index: i64::from(nzon_i32),
            issue: "#1759",
            detail: format!(
                "Nzon ({nzon_i32}) outside 4..={MZON} (nthnew.f:166)"
            ),
        });
    }
    if !(0..=i32::try_from(NFREQ).expect("NFREQ fits i32"))
        .contains(&state.nfrus)
    {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "nth",
            index: i64::from(state.nfrus),
            issue: "#1759",
            detail: format!(
                "Nfrus ({}) outside 0..={NFREQ} (nthnew.f:126)",
                state.nfrus
            ),
        });
    }
    let nfrus = usize::try_from(state.nfrus).expect("checked >= 0");
    let mut newth = false;
    let mut ntm = nzon_i32;
    let mut tau_l = [0.0_f64; NFREQ];
    let mut tau_t = [0.0_f64; NFREQ];
    let mut mth_new = [0_i32; NFREQ];
    for l in 0..nfrus {
        tau_t[l] = 0.0;
        state.nthnew[l] = 0;
        mth_new[l] = nzon_i32;
        ntm = ntm.min(state.nthick[l]);
    }

    let mut kmth = nzon_i32;
    let mut tau_min = 0.0_f64;
    while kmth > 1
        && (kmth >= ntm || tau_min <= state.tau_tol * THTTAU || kmth >= incnd)
    {
        let k = usize::try_from(kmth).expect("checked > 1");
        let ry_k = state.ry[k - 1];
        let ry_km1 = state.ry[k - 2];
        state.eos.tp = state.ty[k - 1];
        state.eos.pl = 3.0 * state.dm[k - 1]
            / ((ry_k * ry_k * ry_k) - (ry_km1 * ry_km1 * ry_km1));
        for ii in 1..=NATOM {
            state.eos.yat[ii - 1] = state.yabun[StradState::yabun_idx(ii, k)];
        }
        state.eos.rad_p = false;
        ursos(&mut state.eos)?;
        state.kmhap = kmth;
        happa(state)?;

        for l in 0..nfrus {
            let mut tauste = ((ry_k - ry_km1) * state.eos.pl) * state.happal[l];
            if state.scat {
                let tau_abs = (ry_k - ry_km1) * state.hapabs[l] * state.eos.pl;
                let tau_sca = tauste - tau_abs;
                if tau_sca > 1.0 {
                    tauste = (tau_abs * tau_sca).sqrt();
                } else {
                    tauste = tau_abs;
                }
            }
            tau_t[l] += tauste;
            if l == 0 || tau_t[l] < tau_min {
                tau_min = tau_t[l];
            }
            if kmth == state.nthick[l] {
                tau_l[l] = tau_t[l];
            }
            if tau_t[l] > THTTAU && state.nthnew[l] == 0 {
                state.nthnew[l] = kmth;
            }
            if tauste < THTTAU / state.tau_tol {
                mth_new[l] = kmth;
            }
        }
        kmth -= 1;
    }

    for l in 0..nfrus {
        let cand = mth_new[l].min(state.nthnew[l]).min(nzon_i32 - 3);
        if (tau_l[l] > state.tau_tol * THTTAU
            || tau_l[l] * state.tau_tol < THTTAU
            || mth_new[l] < state.nthick[l])
            && cand != state.nthick[l]
        {
            state.nthick[l] = cand;
            newth = true;
        }
    }

    let nvars_i32 = i32::try_from(NVARS).expect("fits i32");
    for km in (incnd + 1)..=(nzon_i32 - 3) {
        let km_u = usize::try_from(km).map_err(|_| {
            StellaError::UpstreamOutOfBounds {
                routine: "nth",
                index: i64::from(km),
                issue: "#1759",
                detail: "KM < 1 in NTH LTHICK loop (nthnew.f:172)".to_string(),
            }
        })?;
        let tp = state.ty[km_u - 1];
        state.eos.tp = tp;
        for l in 1..=nfrus {
            let bla = black_fn(state, l, tp).max(1.0e-40);
            let row = nvars_i32 * nzon_i32 - state.ncnd
                + (nzon_i32 - state.ncnd)
                    * i32::try_from(l - 1).expect("fits i32")
                + km;
            let row_u = usize::try_from(row).map_err(|_| {
                StellaError::UpstreamOutOfBounds {
                    routine: "nth",
                    index: i64::from(row),
                    issue: "#1759",
                    detail: "Y row < 1 in NTH LTHICK update (nthnew.f:177)"
                        .to_string(),
                }
            })?;
            let y_val = state.y[StradState::y_idx(row_u, 1)];
            let lt_idx = StradState::lthick_idx(l, km_u);
            if state.lthick[lt_idx] {
                if (y_val / bla - 1.0).abs() > EPTHIN
                    || km > state.nthick[l - 1]
                {
                    state.lthick[lt_idx] = false;
                    newth = true;
                }
            } else if (y_val / bla - 1.0).abs() < EPTHIC
                && km <= state.nthick[l - 1]
            {
                state.lthick[lt_idx] = true;
                newth = true;
            }
        }
    }
    if newth {
        state.needbr = true;
    }
    Ok(())
}

/// Port of `SUBROUTINE SMOOTH` (`stella/strad/nthnew.f:194-308`).
///
/// # Errors
/// Returns [`StellaError::UpstreamOutOfBounds`] if `Ncnd < 0` or `Nzon > MZON`
/// causes out-of-bounds indexing into `DM` / `Y` (`#1759`).
pub fn smooth(state: &mut StradState) -> Result<(), StellaError> {
    if state.ncnd < 0
        || state.nzon > i32::try_from(MZON).expect("MZON fits i32")
    {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "smooth",
            index: i64::from(state.ncnd),
            issue: "#1759",
            detail: format!(
                "Ncnd ({}) or Nzon ({}) out of bounds in SMOOTH (nthnew.f:284-285)",
                state.ncnd, state.nzon
            ),
        });
    }
    let ncnd = usize::try_from(state.ncnd).expect("checked >= 0");
    let nzon = usize::try_from(state.nzon).expect("checked");
    if ncnd + 2 > nzon {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "smooth",
            index: i64::try_from(ncnd + 2).expect("fits i64"),
            issue: "#1759",
            detail: "NCND+2 > NZON in SMOOTH (nthnew.f:284)".to_string(),
        });
    }

    let mut ism = 0_i32;
    loop {
        let mut foundp = false;
        let mut peek = false;
        let mut dnbeg = 0.0_f64;
        let y_p2 = state.y[StradState::y_idx(ncnd + 2, 1)];
        let y_p1 = state.y[StradState::y_idx(ncnd + 1, 1)];
        let mut dnn0 =
            state.dm[ncnd + 1] / ((y_p2 * y_p2 * y_p2) - (y_p1 * y_p1 * y_p1));
        for km in (ncnd + 3)..=nzon {
            let y_k = state.y[StradState::y_idx(km, 1)];
            let mut y_km1 = state.y[StradState::y_idx(km - 1, 1)];
            let y_km2 = state.y[StradState::y_idx(km - 2, 1)];
            let mut dnn = state.dm[km - 1]
                / ((y_k * y_k * y_k) - (y_km1 * y_km1 * y_km1));
            if dnn > dnn0 * DSMTH {
                foundp = true;
                if !peek {
                    dnbeg = dnn0;
                }
                peek = true;
                y_km1 = y_km2 + (y_km1 - y_km2) * ((dnn0 * DSMTH) / dnn);
                state.y[StradState::y_idx(km - 1, 1)] = y_km1;
                dnn = state.dm[km - 1]
                    / ((y_k * y_k * y_k) - (y_km1 * y_km1 * y_km1));
                ism += 1;
            }
            if peek {
                if dnn * DSMTH < dnn0 {
                    y_km1 = y_k - (y_k - y_km1) * ((dnn * DSMTH) / dnn0);
                    state.y[StradState::y_idx(km - 1, 1)] = y_km1;
                    dnn = state.dm[km - 1]
                        / ((y_k * y_k * y_k) - (y_km1 * y_km1 * y_km1));
                    ism += 1;
                }
                if dnn < dnbeg {
                    peek = false;
                }
            }
            dnn0 = dnn;
        }
        if !foundp {
            break;
        }
    }
    if ism != 0 && state.capture_diag {
        state.log_unit4(format!("Smooth done {ism} times"));
    }
    Ok(())
}
