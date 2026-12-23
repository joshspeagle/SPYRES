#![allow(clippy::manual_midpoint, clippy::missing_panics_doc)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Multigroup radiation transport RHS from `stella/strad/traneq.f:1-224`
//! (`#172`).

use crate::constants::{NFREQ, NVARS};
use crate::error::StellaError;
use crate::strad_state::{black_fn, blackd_fn, StradState};

#[inline]
fn fsave_idx(
    state: &StradState,
    l_1based: usize,
    k_offset: i32,
    add: i32,
) -> Result<usize, StellaError> {
    let raw = i32::try_from(NVARS).expect("fits i32") * state.nzon - state.ncnd
        + (state.nzon - state.ncnd) * k_offset
        + state.km
        + add;
    let idx =
        usize::try_from(raw).map_err(|_| StellaError::UpstreamOutOfBounds {
            routine: "traneq",
            index: i64::from(raw),
            issue: "#1759",
            detail: format!(
                "FSAVE index {raw} < 1 for L={l_1based} (traneq.f:114-216)"
            ),
        })?;
    if idx == 0 || idx > state.fsave.len() {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "traneq",
            index: i64::try_from(idx).expect("fits i64"),
            issue: "#1759",
            detail: format!("FSAVE index {idx} out of bounds for L={l_1based} (traneq.f:114-216)"),
        });
    }
    Ok(idx - 1)
}

/// Port of `SUBROUTINE TranEq` (`stella/strad/traneq.f:1-224`).
///
/// Reproduces the `Ncnd < 0` flux-limiter clamping expressions verbatim,
/// including the asymmetric `Km` vs `Km - 1` (`:155,158-159`) and `Km + 1` vs
/// `Km` (`:168,171`) indexing (`#2173`).
///
/// # Errors
/// Returns [`StellaError::UpstreamOutOfBounds`] if `FSAVE`, `EDDJ`, or
/// `LTHICK` indices fall outside bounds (including `LfrDebug = 56` when
/// `Nstep >= NDebug`, `#1759`).
#[allow(clippy::too_many_lines)]
pub fn traneq(state: &mut StradState) -> Result<(), StellaError> {
    let nfrus = usize::try_from(state.nfrus).map_err(|_| {
        StellaError::UpstreamOutOfBounds {
            routine: "traneq",
            index: i64::from(state.nfrus),
            issue: "#1759",
            detail: "Nfrus < 0 in TranEq (traneq.f:109)".to_string(),
        }
    })?;
    if nfrus > NFREQ {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "traneq",
            index: i64::from(state.nfrus),
            issue: "#1759",
            detail: format!(
                "Nfrus ({nfrus}) > NFREQ ({NFREQ}) in TranEq (traneq.f:109)"
            ),
        });
    }
    let km = state.km;
    if km < 1 || km > state.nzon {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "traneq",
            index: i64::from(km),
            issue: "#1759",
            detail: format!(
                "Km ({km}) outside 1..={} in TranEq (traneq.f:114)",
                state.nzon
            ),
        });
    }
    let km_u = usize::try_from(km).expect("checked >= 1");

    state.totj = 0.0;
    state.totw = 0.0;
    state.totwpr = 0.0;

    if km == state.ncnd + 1 {
        let tavg = 0.5 * (state.eos.tp + state.tp0);
        for l in 1..=nfrus {
            state.blckd[l - 1] = blackd_fn(state, l, tavg);
        }
    }

    for l in 1..=nfrus {
        let l_i32 = i32::try_from(l).expect("fits i32");
        let i_fj = fsave_idx(state, l, l_i32 - 1, 0)?;
        let fj = state.fsave[i_fj];
        if fj * state.weight[l - 1] < -1.0 && state.frst {
            state.badste = true;
            return Ok(());
        }
        if state.frst {
            if state.dur[l - 1] > 0.0 {
                state.djnu[l - 1] = if l == 1 {
                    let i_next = fsave_idx(state, l, 1, 0)?;
                    let f2 = state.freqmn[1] * state.freqmn[1];
                    state.fsave[i_next] * state.dur[1] * (f2 * f2)
                        / state.weight[0]
                } else if l == nfrus {
                    let f = state.freqmn[l - 1] * state.freqmn[l - 1];
                    -fj * state.dur[l - 1] * (f * f) / state.weight[l - 1]
                } else {
                    let i_next = fsave_idx(state, l, l_i32, 0)?;
                    let fp = state.freqmn[l] * state.freqmn[l];
                    let fm = state.freqmn[l - 1] * state.freqmn[l - 1];
                    (state.fsave[i_next] * state.dur[l] * (fp * fp)
                        - fj * state.dur[l - 1] * (fm * fm))
                        / state.weight[l - 1]
                };
            } else {
                state.djnu[l - 1] = if l == 1 {
                    let f = state.freqmn[0] * state.freqmn[0];
                    fj * state.dur[0] * (f * f) / state.weight[0]
                } else if l == nfrus {
                    let i_prev = fsave_idx(state, l, l_i32 - 2, 0)?;
                    let f = state.freqmn[l - 2] * state.freqmn[l - 2];
                    -state.fsave[i_prev] * state.dur[l - 2] * (f * f)
                        / state.weight[l - 1]
                } else {
                    let i_prev = fsave_idx(state, l, l_i32 - 2, 0)?;
                    let fm = state.freqmn[l - 1] * state.freqmn[l - 1];
                    let fp = state.freqmn[l - 2] * state.freqmn[l - 2];
                    (fj * state.dur[l - 1] * (fm * fm)
                        - state.fsave[i_prev] * state.dur[l - 2] * (fp * fp))
                        / state.weight[l - 1]
                };
            }
        }

        let fh0 = if km == state.ncnd + 1 {
            let v = if km > 1 {
                let tavg = 0.5 * (state.eos.tp + state.tp0);
                let t2 = tavg * tavg;
                state.flcore * state.blckd[l - 1] * state.capcor
                    / (6.0 * (t2 * t2) * state.rs0 * state.hapl[l - 1])
            } else {
                state.flcore
            };
            if state.frst {
                state.fhcore[l - 1] = v;
            }
            v
        } else {
            let raw_fh0 =
                state.fsave[fsave_idx(state, l, l_i32 - 1, state.krad - 1)?];
            if raw_fh0.abs() > state.floor[NVARS] && state.ncnd < 0 {
                let eddh_k = state.eddh[km_u - 1];
                if raw_fh0 < 0.0 {
                    // Upstream quirk (`traneq.f:155`, `#2173`): uses Km here.
                    -raw_fh0.abs().min(fj.abs() * 2.0 * eddh_k)
                } else {
                    // Upstream quirk (`traneq.f:158-159`, `#2173`): uses Km-1 here.
                    let fj_m1 =
                        state.fsave[fsave_idx(state, l, l_i32 - 1, -1)?];
                    raw_fh0.abs().min(fj_m1.abs() * 2.0 * eddh_k)
                }
            } else {
                raw_fh0
            }
        };

        let raw_fh1_opt = if km < state.nzon {
            Some(state.fsave[fsave_idx(state, l, l_i32 - 1, state.krad)?])
        } else {
            None
        };
        let fh1 = if let Some(raw_fh1) = raw_fh1_opt {
            if raw_fh1.abs() > state.floor[NVARS] && state.ncnd < 0 {
                let eddh_k = state.eddh[km_u - 1];
                if raw_fh1 < 0.0 {
                    // Upstream quirk (`traneq.f:168`, `#2173`): uses Km+1 here.
                    let fj_p1 = state.fsave[fsave_idx(state, l, l_i32 - 1, 1)?];
                    -raw_fh1.abs().min(fj_p1.abs() * 2.0 * eddh_k)
                } else {
                    // Upstream quirk (`traneq.f:171`, `#2173`): uses Km here.
                    raw_fh1.abs().min(fj.abs() * 2.0 * eddh_k)
                }
            } else {
                raw_fh1
            }
        } else {
            state.hedd[l - 1] * fj
        };

        let eddj_k = state.eddj[StradState::km_freq_idx(km_u, l)];
        let blk = black_fn(state, l, state.eos.tp);
        state.dfj[l - 1] = -fj
            * ((state.u1 - state.u0) / (state.r1 - state.r0) * (1.0 + eddj_k)
                + (3.0 - eddj_k) * state.udivr)
            + state.djnu[l - 1]
            + state.clight
                * (-(fh1 * state.rs1 - fh0 * state.rs0) * state.rcinv1
                    + state.haab[l - 1] * state.eos.pl * (blk - fj));

        if let Some(raw_fh1) = raw_fh1_opt {
            let fj_p1 = state.fsave[fsave_idx(state, l, l_i32 - 1, 1)?];
            let eddj_kp1 = state.eddj[StradState::km_freq_idx(km_u + 1, l)];
            // Upstream uses raw `FSAVE` (`raw_fh1`) here, not flux-limited `FH1`
            // (`traneq.f:182-183`, `#2173`).
            let mut dfh_l = -4.0 * raw_fh1 * state.u1 / state.r1
                + state.clight
                    * (-(eddj_kp1 * fj_p1 - eddj_k * fj) * 2.0
                        / (state.r2 - state.r0)
                        - state.haph[l - 1] * 3.0 * (state.dm1 + state.dm2)
                            / (state.rc2 - state.rc0)
                            * raw_fh1
                        - ((1.5 * eddj_k - 0.5) * fj * state.r0
                            + (1.5 * eddj_kp1 - 0.5) * fj_p1 * state.r2)
                            / state.rs1);
            if state.capture_diag
                && state.nstep >= state.ndebug
                && km > state.ncnd
                && km < state.ncnd + 3
                && l_i32 == state.lfr_debug
            {
                state.log_unit4(format!(
                    " LfrDebug={} Nperturb={}",
                    state.lfr_debug, state.nperturb
                ));
                state.log_unit4(format!(
                    " traneq Km & L DFH(L)={km} {l} {dfh_l}"
                ));
            }
            if km != state.nzon - 1 && km != state.ncnd + 1 {
                let fh_p1 = state.fsave
                    [fsave_idx(state, l, l_i32 - 1, state.krad + 1)?];
                dfh_l += state.clight
                    * state.rvis
                    * (fh0 * (state.rs0 / state.rs1) - 2.0 * fh1
                        + fh_p1 * (state.rs2 / state.rs1))
                    / (2.0 * (state.r1 - state.r0));
            } else if km == state.nzon - 1 {
                dfh_l += state.clight
                    * state.rvis
                    * (fh0 * (state.rs0 / state.rs1) - 2.0 * fh1
                        + state.hedd[l - 1] * fj_p1 * (state.rs2 / state.rs1))
                    / (2.0 * (state.r1 - state.r0));
            }
            state.dfh[l - 1] = dfh_l;
        } else {
            state.dfh[l - 1] = 0.0;
        }

        if state.lthick[StradState::lthick_idx(l, km_u)] {
            state.totj -= (fh1 * state.rs1 - fh0 * state.rs0) / state.dm1
                * state.weight[l - 1];
        } else {
            state.totj +=
                (fj.max(0.0) - blk) * state.haab[l - 1] * state.weight[l - 1];
        }
        state.totw += (fj - blk) * state.haab[l - 1] * state.weight[l - 1];
        state.totwpr -= (fh1 * state.rs1 - fh0 * state.rs0) / state.dm1
            * state.weight[l - 1];
        if state.capture_diag
            && state.nstep >= state.ndebug
            && km > state.ncnd
            && km < state.ncnd + 3
            && l_i32 == state.lfr_debug
        {
            state.log_unit4(format!(
                " traneq exit Km & L DFH(L)={}",
                state.dfh[l - 1]
            ));
        }
    }
    state.heatra = state.totj * state.ckrad;
    Ok(())
}
