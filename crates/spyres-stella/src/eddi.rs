#![allow(
    clippy::cast_possible_truncation,
    clippy::manual_midpoint,
    clippy::missing_panics_doc
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Feautrier-style ray-tracing Eddington factor calculation from
//! `stella/strad/eddi.f:1-535` (`#172`).

use spyres_math::glibc::{exp as exp_rn, log as log_rn};

use crate::constants::{MFREQ, MZON, NATOM, NFREQ, NVARS};
use crate::error::StellaError;
use crate::hapsepnc::happa;
use crate::oparon::opacit as oparon_opacit;
use crate::sahaandd::ursos;
use crate::strad_state::{black_fn, blackd_fn, fblack_fn, StradState, NP};

const TRET: f64 = 1.0 / 3.0;
const RM0_FACTOR: f64 = 0.025_f32 as f64;

#[inline]
fn fjr(
    state: &StradState,
    km: i32,
    l_1based: usize,
) -> Result<f64, StellaError> {
    let nvars_i32 = i32::try_from(NVARS).expect("fits i32");
    let raw = nvars_i32 * state.nzon
        + (state.nzon - state.ncnd)
            * i32::try_from(l_1based - 1).expect("fits i32")
        - state.ncnd
        + km;
    let idx =
        usize::try_from(raw).map_err(|_| StellaError::UpstreamOutOfBounds {
            routine: "feau",
            index: i64::from(raw),
            issue: "#1759",
            detail: format!(
                "FJr index {raw} < 1 for km={km}, L={l_1based} (eddi.f:147)"
            ),
        })?;
    if idx == 0 || idx > state.y.len() {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "feau",
            index: i64::try_from(idx).expect("fits i64"),
            issue: "#1759",
            detail: format!("FJr index {idx} out of bounds (eddi.f:147)"),
        });
    }
    Ok(state.y[idx - 1])
}

/// Port of `SUBROUTINE Feau(incnd, Kntold)` (`stella/strad/eddi.f:1-535`).
///
/// # Errors
/// Propagates errors from [`ursos`], [`happa`], and [`oparon_opacit`], returns
/// [`StellaError::UpstreamStop`] for `KNadap == 2 || KNadap == 3` (`stop 52` at
/// `eddi.f:286-289`), and returns [`StellaError::UpstreamOutOfBounds`] on
/// out-of-range frequency or zone indices (including `eddi.f:477` and
/// `eddi.f:513`, `#2172`).
#[allow(clippy::too_many_lines)]
pub fn feau(
    state: &mut StradState,
    incnd: i32,
    kntold: i32,
) -> Result<(), StellaError> {
    let nzon_i32 = state.nzon;
    if !(1..=i32::try_from(MZON).expect("MZON fits i32")).contains(&nzon_i32) {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "feau",
            index: i64::from(nzon_i32),
            issue: "#1759",
            detail: format!(
                "Nzon ({nzon_i32}) outside 1..={MZON} (eddi.f:153)"
            ),
        });
    }
    if !(0..=i32::try_from(NFREQ).expect("NFREQ fits i32"))
        .contains(&state.nfrus)
    {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "feau",
            index: i64::from(state.nfrus),
            issue: "#1759",
            detail: format!(
                "Nfrus ({}) outside 0..={NFREQ} (eddi.f:203)",
                state.nfrus
            ),
        });
    }
    if incnd < 0 || incnd > nzon_i32 {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "feau",
            index: i64::from(incnd),
            issue: "#1759",
            detail: format!(
                "incnd ({incnd}) outside 0..={nzon_i32} (eddi.f:154)"
            ),
        });
    }

    let nzon = usize::try_from(nzon_i32).expect("checked >= 1");
    let nfrus = usize::try_from(state.nfrus).expect("checked >= 0");
    let incnd_u = usize::try_from(incnd).expect("checked >= 0");

    let mut tret_l = false;
    state.tfeau = state.t;
    let rout = state.ry[nzon - 1];
    let rcore = if incnd > 0 {
        state.ry[incnd_u - 1]
    } else {
        if state.kmnick < 1 || state.kmnick > nzon_i32 {
            return Err(StellaError::UpstreamOutOfBounds {
                routine: "feau",
                index: i64::from(state.kmnick),
                issue: "#1759",
                detail: format!(
                    "Kmnick ({}) outside 1..={nzon} when incnd=0 (eddi.f:158)",
                    state.kmnick
                ),
            });
        }
        state.ry[usize::try_from(state.kmnick).expect("checked") - 1]
    };

    state.zerfr = log_rn(state.freqob[0]) + 1.0 / state.dlognu[0];
    let mut npe = 15 * (((rout - rcore) / rout).round() as i32);
    npe = npe.clamp(2, 15);
    let npc = 30 - npe;
    state.pray[0] = 0.0;
    state.pray[NP + 1] = rout;
    let dpe = (rout - rcore) / f64::from(npe + 1);
    let dpc = rcore / f64::from(npc);
    let npc_u = usize::try_from(npc).expect("15..=28");
    for i in 1..=npc_u {
        state.pray[i] = state.pray[i - 1] + dpc;
    }
    for i in (npc_u + 1)..=NP {
        state.pray[i] = state.pray[i - 1] + dpe;
    }

    let mut rm = vec![0.0_f64; nzon + 1];
    let mut umr = vec![0.0_f64; nzon + 1];
    let mut hapw = vec![0.0_f64; nzon * NFREQ];
    let mut hapabw = vec![0.0_f64; nzon * NFREQ];
    let mut fjlfr = vec![0.0_f64; nzon];
    let mut fradk = vec![0.0_f64; nzon];
    let mut amu = vec![0.0_f64; (NP + 2) * (nzon + 1)];
    let mut fsdir = vec![0.0_f64; (NP + 2) * nzon];
    let mut fddir = vec![0.0_f64; (NP + 1) * nzon];
    let mut kz = [0_usize; NP + 2];
    let mut nmu = vec![0_usize; nzon];
    let mut fdleft = [0.0_f64; NFREQ];
    let mut fspl = [0.0_f32; NP + 1];
    let mut ftst = [0.0_f32; NP + 1];

    let amu_idx = |ip: usize, k: usize| -> usize { ip + (NP + 2) * k };
    let fsdir_idx =
        |ip: usize, k1: usize| -> usize { ip + (NP + 2) * (k1 - 1) };
    let fddir_idx =
        |ip: usize, k1: usize| -> usize { ip + (NP + 1) * (k1 - 1) };
    let hw_idx = |k1: usize, l1: usize| -> usize { (k1 - 1) + nzon * (l1 - 1) };

    for k in (incnd_u + 1)..=nzon {
        if k > 1 {
            rm[k] = 0.5 * (state.ry[k - 1] + state.ry[k - 2]);
        }
        state.eos.pl = state.rho[k - 1];
        state.eos.tp = state.ty[k - 1];
        for i in 1..=NATOM {
            state.eos.yat[i - 1] = state.yabun[StradState::yabun_idx(i, k)];
        }
        state.eos.rad_p = false;
        ursos(&mut state.eos)?;
        state.kmhap = i32::try_from(k).expect("fits i32");
        happa(state)?;
        for lfr in 1..=nfrus {
            hapw[hw_idx(k, lfr)] = state.happal[lfr - 1];
            hapabw[hw_idx(k, lfr)] = state.hapabs[lfr - 1];
        }
    }
    if incnd > 1 {
        rm[incnd_u] = 0.5 * (state.ry[incnd_u - 1] + state.ry[incnd_u - 2]);
    } else {
        rm[1] = 0.5 * state.ry[0];
        rm[0] = RM0_FACTOR * state.ry[0];
    }
    for k in incnd_u..=nzon {
        if k > 1 {
            umr[k] = 0.5 * (state.uy[k - 1] + state.uy[k - 2]);
        }
    }
    umr[1] = 0.5 * state.uy[0];
    umr[0] = RM0_FACTOR * state.uy[0];
    state.needbr = true;

    for lfr in 1..=nfrus {
        let knth = incnd_u;
        let rleft: f64;
        if knth == 0 {
            fdleft[lfr - 1] = 0.0;
        } else {
            if i64::try_from(knth).expect("fits i64")
                > i64::try_from(nzon).expect("fits i64") - 3
            {
                tret_l = true;
                for k in (incnd_u + 1)..=nzon {
                    let blk = black_fn(state, lfr, state.ty[k - 1]);
                    fjlfr[k - 1] = blk;
                    fradk[k - 1] = TRET * blk;
                    state.fradh[StradState::km_freq_idx(k, lfr)] = 0.0;
                    state.fradj[StradState::km_freq_idx(k, lfr)] = blk;
                    state.eddn[StradState::km_freq_idx(k, lfr)] = TRET;
                }
                state.hedn[lfr - 1] = 0.5;
                continue;
            }
            rleft = if knth == incnd_u {
                rcore
            } else {
                state.ry[knth - 1]
            };
            state.eos.pl = state.rho[knth - 1];
            state.eos.tp = state.ty[knth - 1];
            for i in 1..=NATOM {
                state.eos.yat[i - 1] =
                    state.yabun[StradState::yabun_idx(i, knth)];
            }
            state.eos.rad_p = false;
            ursos(&mut state.eos)?;
            state.kmhap = i32::try_from(knth).expect("fits i32");
            oparon_opacit(state)?;
            let cap1 = state.eos.cappa;
            let tp1 = state.eos.tp;

            state.eos.pl = state.rho[knth];
            state.eos.tp = state.ty[knth];
            for i in 1..=NATOM {
                state.eos.yat[i - 1] =
                    state.yabun[StradState::yabun_idx(i, knth + 1)];
            }
            ursos(&mut state.eos)?;
            state.kmhap = i32::try_from(knth + 1).expect("fits i32");
            oparon_opacit(state)?;
            let cappa = state.eos.cappa;
            let tp = state.eos.tp;

            let r_k = state.ry[knth - 1];
            let a = r_k * tp1;
            let b = r_k * tp;
            let a2 = a * a;
            let b2 = b * b;
            let tp1_4 = (tp1 * tp1) * (tp1 * tp1);
            let tp_4 = (tp * tp) * (tp * tp);
            let dmsum = state.dm[knth - 1] + state.dm[knth];
            let flcor1 =
                (a2 * a2 - b2 * b2) * tp1_4 / (cap1 * dmsum * (tp1_4 + tp_4));
            let flcor2 =
                (a2 * a2 - b2 * b2) * tp_4 / (cappa * dmsum * (tp1_4 + tp_4));
            let fl1 = flcor1 + flcor2;
            let tavg = 0.5 * (tp + tp1);
            let tavg2 = tavg * tavg;
            fdleft[lfr - 1] = fl1 * blackd_fn(state, lfr, tavg) * cappa
                / ((tavg2 * tavg2)
                    * (rleft * rleft)
                    * hapw[hw_idx(knth + 1, lfr)]);
        }
        let _ = fdleft[lfr - 1];

        let mut klast_s = nzon;
        for ip in (0..=NP).rev() {
            let mut kzer = nzon;
            while state.pray[ip] < rm[kzer] && kzer > knth {
                kzer -= 1;
            }
            for k in (kzer + 1)..=nzon {
                let ratio = state.pray[ip] / rm[k];
                amu[amu_idx(ip, k)] = (1.0 - ratio * ratio).sqrt();
            }
            amu[amu_idx(ip, kzer)] = 0.0;
            let k = kzer;
            if k < klast_s {
                for ik in (k + 1)..=klast_s {
                    nmu[ik - 1] = ip;
                }
                klast_s = k;
            } else if k > 0 {
                nmu[k - 1] = npc_u;
            }
            kz[ip] = kzer;
        }
        if !state.scat && state.capture_diag {
            state.log_unit4(" notScat Eddi".to_string());
        }
        if state.knadap == 2 || state.knadap == 3 {
            return Err(StellaError::UpstreamStop {
                routine: "feau",
                code: 52,
                message: format!(
                    "freqs not geom. progr.!! (KNadap = {}, eddi.f:286-289)",
                    state.knadap
                ),
            });
        }

        for kpl in ((incnd_u + 1)..=nzon).rev() {
            let kpl_i32 = i32::try_from(kpl).expect("fits i32");
            for ip in (0..=nmu[kpl - 1]).rev() {
                let fr0 = state.freqob[lfr - 1];
                let chiab = hapabw[hw_idx(kpl, lfr)];
                let chiex = hapw[hw_idx(kpl, lfr)];
                let dt = (amu[amu_idx(ip, kpl)] * rm[kpl]
                    - amu[amu_idx(ip, kpl - 1)] * rm[kpl - 1])
                    * chiex
                    * state.rho[kpl - 1];
                let mut fdirsumm =
                    if state.scat && state.nstep > 1 && kpl_i32 > kntold {
                        (chiab * fblack_fn(fr0, state.ty[kpl - 1])
                            + (chiex - chiab) * fjr(state, kpl_i32, lfr)?)
                            / chiex
                            * (1.0 - exp_rn(-dt / 2.0))
                    } else {
                        fblack_fn(fr0, state.ty[kpl - 1])
                            * (1.0 - exp_rn(-dt / 2.0))
                    };
                let mut tauz = dt / 2.0;
                let mut k = kpl - 1;
                while k > kz[ip] {
                    let k_i32 = i32::try_from(k).expect("fits i32");
                    let duz = amu[amu_idx(ip, kpl)] * umr[kpl]
                        - amu[amu_idx(ip, k)] * umr[k];
                    let fr0_k =
                        state.freqob[lfr - 1] * (1.0 + duz / state.clight);
                    let xnu = (state.zerfr - log_rn(fr0_k)) * state.dlognu[0];
                    let lfr0 = (xnu as i32).max(1).min(state.nfrus);
                    let lfr0_u = usize::try_from(lfr0).expect("clamped >= 1");
                    let lfr0_p1 = (lfr0 + 1).min(state.nfrus);
                    let lfr0_p1_u =
                        usize::try_from(lfr0_p1).expect("clamped >= 1");
                    let wfr0 = xnu - f64::from(lfr0);
                    let chiab_k = hapabw[hw_idx(k, lfr0_u)] * (1.0 - wfr0)
                        + hapabw[hw_idx(k, lfr0_p1_u)] * wfr0;
                    let chiex_k = hapw[hw_idx(k, lfr0_u)] * (1.0 - wfr0)
                        + hapw[hw_idx(k, lfr0_p1_u)] * wfr0;
                    let dtk = (amu[amu_idx(ip, k)] * rm[k]
                        - amu[amu_idx(ip, k - 1)] * rm[k - 1])
                        * chiex_k
                        * state.rho[k - 1];
                    if state.scat && state.nstep > 1 && k_i32 > kntold {
                        let fj_interp = fjr(state, k_i32, lfr0_u)?
                            * (1.0 - wfr0)
                            + fjr(state, k_i32, lfr0_p1_u)? * wfr0;
                        fdirsumm += (chiab_k
                            * fblack_fn(fr0_k, state.ty[k - 1])
                            + (chiex_k - chiab_k) * fj_interp)
                            / chiex_k
                            * exp_rn(-tauz)
                            * (1.0 - exp_rn(-dtk));
                    } else {
                        fdirsumm += fblack_fn(fr0_k, state.ty[k - 1])
                            * exp_rn(-tauz)
                            * (1.0 - exp_rn(-dtk));
                    }
                    tauz += dtk;
                    k -= 1;
                }
                if k == kz[ip] && tauz < 1.0e2 {
                    while tauz < 1.0e2 && k < nzon {
                        k += 1;
                        let k_i32 = i32::try_from(k).expect("fits i32");
                        let duz = amu[amu_idx(ip, kpl)] * umr[kpl]
                            + amu[amu_idx(ip, k)] * umr[k];
                        let fr0_k =
                            state.freqob[lfr - 1] * (1.0 + duz / state.clight);
                        let xnu =
                            (state.zerfr - log_rn(fr0_k)) * state.dlognu[0];
                        let lfr0 = (xnu as i32).max(1).min(state.nfrus);
                        let lfr0_u =
                            usize::try_from(lfr0).expect("clamped >= 1");
                        let lfr0_p1 = (lfr0 + 1).min(state.nfrus);
                        let lfr0_p1_u =
                            usize::try_from(lfr0_p1).expect("clamped >= 1");
                        let wfr0 = xnu - f64::from(lfr0);
                        let chiab_k = hapabw[hw_idx(k, lfr0_u)] * (1.0 - wfr0)
                            + hapabw[hw_idx(k, lfr0_p1_u)] * wfr0;
                        let chiex_k = hapw[hw_idx(k, lfr0_u)] * (1.0 - wfr0)
                            + hapw[hw_idx(k, lfr0_p1_u)] * wfr0;
                        let dtk = (amu[amu_idx(ip, k)] * rm[k]
                            - amu[amu_idx(ip, k - 1)] * rm[k - 1])
                            * chiex_k
                            * state.rho[k - 1];
                        // Upstream updates tauz before exp(-tauz) here (eddi.f:336-341).
                        tauz += dtk;
                        if state.scat && state.nstep > 1 && k_i32 > kntold {
                            let fj_interp = fjr(state, k_i32, lfr0_u)?
                                * (1.0 - wfr0)
                                + fjr(state, k_i32, lfr0_p1_u)? * wfr0;
                            fdirsumm += (chiab_k
                                * fblack_fn(fr0_k, state.ty[k - 1])
                                + (chiex_k - chiab_k) * fj_interp)
                                / chiex_k
                                * exp_rn(-tauz)
                                * (1.0 - exp_rn(-dtk));
                        } else {
                            fdirsumm += fblack_fn(fr0_k, state.ty[k - 1])
                                * exp_rn(-tauz)
                                * (1.0 - exp_rn(-dtk));
                        }
                    }
                }
                if kpl > kz[ip] {
                    fsdir[fsdir_idx(ip, kpl)] = fdirsumm;
                }
            }
        }

        for kpl in (incnd_u + 1)..=nzon {
            for ip in (0..=nmu[kpl - 1]).rev() {
                let ki = kpl.max(kz[ip] + 1);
                let ki_i32 = i32::try_from(ki).expect("fits i32");
                let fr0 = state.freqob[lfr - 1];
                let chiab = hapabw[hw_idx(ki, lfr)];
                let chiex = hapw[hw_idx(ki, lfr)];
                let dt = (amu[amu_idx(ip, ki)] * rm[ki]
                    - amu[amu_idx(ip, ki - 1)] * rm[ki - 1])
                    * chiex
                    * state.rho[ki - 1];
                let mut fdirsumm =
                    if state.scat && state.nstep > 1 && ki_i32 > kntold {
                        (chiab * fblack_fn(fr0, state.ty[ki - 1])
                            + (chiex - chiab) * fjr(state, ki_i32, lfr)?)
                            / chiex
                            * (1.0 - exp_rn(-dt / 2.0))
                    } else {
                        fblack_fn(fr0, state.ty[ki - 1])
                            * (1.0 - exp_rn(-dt / 2.0))
                    };
                let mut tauz = dt / 2.0;
                let mut k = ki;
                while k < nzon {
                    k += 1;
                    let k_i32 = i32::try_from(k).expect("fits i32");
                    let duz = amu[amu_idx(ip, k)] * umr[k]
                        - amu[amu_idx(ip, ki)] * umr[ki];
                    let fr0_k =
                        state.freqob[lfr - 1] * (1.0 + duz / state.clight);
                    let xnu = (state.zerfr - log_rn(fr0_k)) * state.dlognu[0];
                    let lfr0 = (xnu as i32).max(1).min(state.nfrus);
                    let lfr0_u = usize::try_from(lfr0).expect("clamped >= 1");
                    let lfr0_p1 = (lfr0 + 1).min(state.nfrus);
                    let lfr0_p1_u =
                        usize::try_from(lfr0_p1).expect("clamped >= 1");
                    let wfr0 = xnu - f64::from(lfr0);
                    let chiab_k = hapabw[hw_idx(k, lfr0_u)] * (1.0 - wfr0)
                        + hapabw[hw_idx(k, lfr0_p1_u)] * wfr0;
                    let chiex_k = hapw[hw_idx(k, lfr0_u)] * (1.0 - wfr0)
                        + hapw[hw_idx(k, lfr0_p1_u)] * wfr0;
                    let dtk = (amu[amu_idx(ip, k)] * rm[k]
                        - amu[amu_idx(ip, k - 1)] * rm[k - 1])
                        * chiex_k
                        * state.rho[k - 1];
                    if state.scat && state.nstep > 1 && k_i32 > kntold {
                        let fj_interp = fjr(state, k_i32, lfr0_u)?
                            * (1.0 - wfr0)
                            + fjr(state, k_i32, lfr0_p1_u)? * wfr0;
                        fdirsumm += (chiab_k
                            * fblack_fn(fr0_k, state.ty[k - 1])
                            + (chiex_k - chiab_k) * fj_interp)
                            / chiex_k
                            * exp_rn(-tauz)
                            * (1.0 - exp_rn(-dtk));
                    } else {
                        fdirsumm += fblack_fn(fr0_k, state.ty[k - 1])
                            * exp_rn(-tauz)
                            * (1.0 - exp_rn(-dtk));
                    }
                    tauz += dtk;
                }
                if kpl > kz[ip] {
                    let s_idx = fsdir_idx(ip, kpl);
                    let s_old = fsdir[s_idx];
                    fddir[fddir_idx(ip, kpl)] = (s_old - fdirsumm) / 2.0;
                    fsdir[s_idx] = (s_old + fdirsumm) / 2.0;
                }
            }
            for ip in 0..=NP {
                if kpl <= kz[ip] {
                    let prev = ip.saturating_sub(1);
                    ftst[ip] = ftst[prev];
                    fspl[ip] = fspl[prev];
                }
            }
        }

        for ip in 0..=NP {
            state.fcom[StradState::ray_freq_idx(ip, lfr)] =
                2.0 * fsdir[fsdir_idx(ip, nzon)];
        }
        for k in (incnd_u + 1)..=nzon {
            let k_idx = StradState::km_freq_idx(k, lfr);
            if k <= knth {
                let blk = black_fn(state, lfr, state.ty[k - 1]);
                fjlfr[k - 1] = blk;
                fradk[k - 1] = TRET * blk;
                state.fradh[k_idx] = 0.0;
                state.eddn[k_idx] = TRET;
            } else {
                let mut fj_acc = 0.0_f64;
                let mut fh_acc = 0.0_f64;
                let mut fk_acc = 0.0_f64;
                let nmu_k = nmu[k - 1];
                let check_h = k < nzon
                    && hapw[hw_idx(k, lfr)]
                        * state.rho[k - 1]
                        * (state.ry[k] - state.ry[k - 1])
                        < state.fit_tau / state.tau_tol;
                for ipnmu in (0..nmu_k).rev() {
                    let a0 = amu[amu_idx(ipnmu, k)];
                    let a1 = amu[amu_idx(ipnmu + 1, k)];
                    let s_sum = fsdir[fsdir_idx(ipnmu, k)]
                        + fsdir[fsdir_idx(ipnmu + 1, k)];
                    fj_acc += s_sum * (a0 - a1);
                    if check_h {
                        let d_sum = fddir[fddir_idx(ipnmu, k)]
                            + fddir[fddir_idx(ipnmu + 1, k)];
                        fh_acc += d_sum * (a0 * a0 - a1 * a1);
                    }
                    fk_acc += s_sum * (a0 * a0 * a0 - a1 * a1 * a1);
                }
                let an = amu[amu_idx(nmu_k, k)];
                fj_acc += 2.0 * fsdir[fsdir_idx(nmu_k, k)] * an;
                if check_h {
                    fh_acc += 2.0 * fddir[fddir_idx(nmu_k, k)] * (an * an);
                }
                fk_acc += 2.0 * fsdir[fsdir_idx(nmu_k, k)] * (an * an * an);
                fj_acc *= 0.5;
                if k < nzon {
                    state.fradh[k_idx] = fh_acc / 4.0;
                }
                fk_acc /= 6.0;
                fjlfr[k - 1] = fj_acc;
                fradk[k - 1] = fk_acc;
                state.eddn[k_idx] = if fj_acc.abs() > 1.0e-50 {
                    fk_acc / fj_acc
                } else {
                    TRET
                };
            }
            state.fradj[k_idx] = fjlfr[k - 1];
        }

        let mut fh_nz = 0.0_f64;
        let nmu_nz = nmu[nzon - 1];
        for ipnmu in (0..nmu_nz).rev() {
            let a0 = amu[amu_idx(ipnmu, nzon)];
            let a1 = amu[amu_idx(ipnmu + 1, nzon)];
            fh_nz += (fsdir[fsdir_idx(ipnmu, nzon)]
                + fsdir[fsdir_idx(ipnmu + 1, nzon)])
                * (a0 * a0 - a1 * a1);
        }
        let anz = amu[amu_idx(nmu_nz, nzon)];
        let radh = fh_nz + 2.0 * fsdir[fsdir_idx(nmu_nz, nzon)] * (anz * anz);
        state.fradh[StradState::km_freq_idx(nzon, lfr)] = 0.25 * radh;
        state.hedn[lfr - 1] = if fjlfr[nzon - 1].abs() > 1.0e-50 {
            radh / (4.0 * fjlfr[nzon - 1])
        } else {
            0.5
        };
        if i32::try_from(lfr).expect("fits i32") == state.lubv_b {
            state.eddh[nzon - 1] = state.hedn[lfr - 1];
        }
    }

    if incnd == state.ncnd && !tret_l {
        let lfr_ref = 20_usize;
        let fr0 = state.freqob[lfr_ref - 1]
            * (1.0 - state.uy[nzon - 1] / state.clight);
        state.zerfr = log_rn(state.freqob[0]) + 1.0 / state.dlognu[0];
        let xnu = (state.zerfr - log_rn(fr0)) * state.dlognu[0];
        let dlfr_max = i32::try_from(lfr_ref).expect("fits i32") - (xnu as i32);
        state.dlfr_max = dlfr_max;
        let lfr_end = state.nfrus + dlfr_max;
        if lfr_end < 0 || usize::try_from(lfr_end).expect("checked") > MFREQ {
            return Err(StellaError::UpstreamOutOfBounds {
                routine: "feau",
                index: i64::from(lfr_end),
                issue: "#1759",
                detail: format!(
                    "Nfrus + dLfrMax ({lfr_end}) outside 0..={MFREQ} (eddi.f:469)"
                ),
            });
        }
        let lfr_end_u = usize::try_from(lfr_end).expect("checked");

        for lfr in 1..=lfr_end_u {
            let lfr_i32 = i32::try_from(lfr).expect("fits i32");
            for ipnmu in 0..=NP {
                let duz = -amu[amu_idx(ipnmu, nzon)] * state.uy[nzon - 1];
                let fr0_l = state.freqob[lfr - 1] * (1.0 + duz / state.clight);
                let xnu_l = (state.zerfr - log_rn(fr0_l)) * state.dlognu[0];
                let lfr0 = (xnu_l as i32).max(1);
                if lfr_i32 > dlfr_max && lfr0 < 1 {
                    return Err(StellaError::UpstreamOutOfBounds {
                        routine: "feau",
                        index: i64::from(lfr0),
                        issue: "#2172",
                        detail: "Lfr0 must be >= 1 in feau for Lfr > dLfrMax (eddi.f:477)"
                            .to_string(),
                    });
                }
                let lfr0_u = usize::try_from(lfr0).expect("max(1) >= 1");
                if lfr0_u + 1 > MFREQ {
                    return Err(StellaError::UpstreamOutOfBounds {
                        routine: "feau",
                        index: i64::from(lfr0 + 1),
                        issue: "#2172",
                        detail: format!(
                            "Lfr0 + 1 ({}) > MFREQ ({MFREQ}) (eddi.f:478)",
                            lfr0_u + 1
                        ),
                    });
                }
                let wfr0 = (state.freqob[lfr0_u] - fr0_l)
                    / (state.freqob[lfr0_u] - state.freqob[lfr0_u - 1]);
                let f0 = state.fcom[StradState::ray_freq_idx(ipnmu, lfr0_u)]
                    .max(1.0e-50);
                let f1 = state.fcom
                    [StradState::ray_freq_idx(ipnmu, (lfr0_u + 1).min(nfrus))]
                .max(1.0e-50);
                state.fout[StradState::ray_freq_idx(ipnmu, lfr)] =
                    exp_rn(log_rn(f0) * wfr0 + log_rn(f1) * (1.0 - wfr0));
            }
        }

        let u_over_c = state.uy[nzon - 1] / state.clight;
        for ip in 0..=NP {
            let a = amu[amu_idx(ip, nzon)];
            state.abermu[ip] = a + u_over_c * (1.0 - a * a);
        }

        let nmu_nz = nmu[nzon - 1];
        for lfr in 1..=lfr_end_u {
            let mut h_obs = 0.0_f64;
            for ipnmu in (0..nmu_nz).rev() {
                let ab0 = state.abermu[ipnmu];
                let ab1 = state.abermu[ipnmu + 1];
                h_obs += (state.fout[StradState::ray_freq_idx(ipnmu, lfr)]
                    + state.fout[StradState::ray_freq_idx(ipnmu + 1, lfr)])
                    * (ab0 * ab0 - ab1 * ab1);
            }
            let ab_nz = state.abermu[nmu_nz];
            state.hobs[lfr - 1] = 0.125
                * (h_obs
                    + state.fout[StradState::ray_freq_idx(nmu_nz, lfr)]
                        * (ab_nz * ab_nz));
        }

        let mut hnorm = 0.0_f64;
        let mut tlum = 0.0_f64;
        for l in 1..=lfr_end_u {
            hnorm += state.hobs[l - 1] * state.weight[l - 1];
            if l <= nfrus {
                let k_idx = StradState::km_freq_idx(nzon, l);
                tlum += state.fradh[k_idx]
                    * state.weight[l - 1]
                    * (1.0
                        + u_over_c * (1.0 + state.eddn[k_idx])
                            / state.hedn[l - 1]);
            }
        }
        for lfr in 1..=lfr_end_u {
            if hnorm > 0.0 {
                state.hobs[lfr - 1] *= tlum / hnorm;
            }
            let fr0_l = state.freqob[lfr - 1] * (1.0 - u_over_c);
            let fr0_log = log_rn(fr0_l);
            let xnu_l = (state.zerfr - fr0_log) * state.dlognu[0];
            // Upstream line 513 overwrites line 512 with raw `int(xnu)` (`#2172`).
            let lfr0 = xnu_l as i32;
            if lfr0 > 1 {
                let lfr0_u = usize::try_from(lfr0).expect("checked > 1");
                if lfr0_u >= MFREQ {
                    return Err(StellaError::UpstreamOutOfBounds {
                        routine: "feau",
                        index: i64::from(lfr0 + 1),
                        issue: "#2172",
                        detail: format!(
                            "Lfr0 + 1 ({}) > MFREQ ({MFREQ}) at eddi.f:516",
                            lfr0_u + 1
                        ),
                    });
                }
                let lfr0_p1 = (lfr0_u + 1).min(nfrus);
                if lfr0_u > nfrus {
                    return Err(StellaError::UpstreamOutOfBounds {
                        routine: "feau",
                        index: i64::from(lfr0),
                        issue: "#2172",
                        detail: format!(
                            "Lfr0 ({lfr0}) > Nfrus ({nfrus}) in FradH(Nzon, Lfr0) (eddi.f:518)"
                        ),
                    });
                }
                let wfrlog = (log_rn(state.freqob[lfr0_u]) - fr0_log)
                    * (-state.dlognu[0]);
                state.wh[lfr - 1] = wfrlog;
                let h0 = state.fradh[StradState::km_freq_idx(nzon, lfr0_u)];
                let h1 = state.fradh[StradState::km_freq_idx(nzon, lfr0_p1)];
                let ho = state.hobs[lfr - 1];
                let t150 = 1.0e-50_f64 * 1.0e-50_f64 * 1.0e-50_f64;
                if (h1 * ho * h0).abs() > t150 && h1 > 0.0 && h0 > 0.0 {
                    state.ch[lfr - 1] = ho
                        / exp_rn(
                            (1.0 - wfrlog) * log_rn(h1) + wfrlog * log_rn(h0),
                        );
                } else {
                    let prev = lfr.saturating_sub(2);
                    state.ch[lfr - 1] = state.ch[prev];
                }
            } else {
                if lfr <= nfrus
                    && state.fradh[StradState::km_freq_idx(nzon, lfr)] > 1.0e-50
                {
                    state.ch[lfr - 1] = state.hobs[lfr - 1]
                        / state.fradh[StradState::km_freq_idx(nzon, lfr)];
                } else {
                    state.ch[lfr - 1] = 1.0;
                }
                state.wh[lfr - 1] = 1.0;
            }
        }
    }
    Ok(())
}
