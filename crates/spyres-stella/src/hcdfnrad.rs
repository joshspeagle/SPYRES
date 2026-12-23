#![allow(
    clippy::comparison_chain,
    clippy::if_not_else,
    clippy::missing_panics_doc,
    clippy::too_many_lines
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Right-hand side evaluator (`DIFMAT`) from
//! `stella/strad/hcdfnrad.f:1-671` (`#172`). `-fno-automatic` carryover for
//! `FLX`/`FLX0` is tracked in `#2174`.

use spyres_math::glibc::exp as exp_rn;

use crate::constants::{MZON, NATOM, NFREQ, NVARS, NYDIM, PI, RADC, UTP};
use crate::error::StellaError;
use crate::hapsepnc::happa;
use crate::hcdfjrad::difjac;
use crate::hcdhaph::dhaph;
use crate::oparon::opacit as oparon_opacit;
use crate::sahaandd::ursos;
use crate::strad_state::{black_fn, blackd_fn, StradState, DELTA, RADC3};
use crate::traneq::traneq;
use crate::volenpumnoint::volen;

#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

#[inline]
fn harmonic_h(
    tp1_4: f64,
    tp2_4: f64,
    h1: f64,
    h2: f64,
    t1: f64,
    t2: f64,
) -> f64 {
    let e1 = exp_rn(-t1);
    let e2 = exp_rn(-t2);
    (tp1_4 + tp2_4)
        / ((tp2_4 / h2) * (1.0 + 1.5 * (e2 + t2 - 1.0) * e1)
            + (tp1_4 / h1) * (1.0 + 1.5 * (e1 + t1 - 1.0) * e2))
}

#[inline]
fn add_thick_rad_terms(
    state: &mut StradState,
    kmth: usize,
    nfrus: usize,
    ptth: &mut f64,
) {
    let mut tprad4 = 0.0_f64;
    let mut trd4 = 0.0_f64;
    for l in 1..=nfrus {
        if state.lthick[StradState::lthick_idx(l, kmth)] {
            tprad4 += black_fn(state, l, state.eos.tp) * state.weight[l - 1];
            trd4 += blackd_fn(state, l, state.eos.tp) * state.weight[l - 1];
        }
    }
    if tprad4 != 0.0 {
        // gfortran constant-folds `15.D0/PI**4` to `3FC3B5EF8356C19D` (`hcdfnrad.f:119`).
        let scale = 15.0 / (((PI * PI) * PI) * PI);
        tprad4 *= scale;
        trd4 *= scale;
        state.eos.epl -= RADC * (tprad4 / state.eos.pl);
        state.eos.et += RADC * (trd4 / state.eos.tp) / state.eos.pl;
        *ptth += RADC3 * trd4;
    }
}

#[inline]
fn fsave_rad_idx(
    state: &StradState,
    l_1based: usize,
    add: i32,
) -> Result<usize, StellaError> {
    let raw = i32::try_from(NVARS).expect("fits i32") * state.nzon - state.ncnd
        + (state.nzon - state.ncnd)
            * i32::try_from(l_1based - 1).expect("fits i32")
        + state.km
        + add;
    let idx =
        usize::try_from(raw).map_err(|_| StellaError::UpstreamOutOfBounds {
            routine: "difmat",
            index: i64::from(raw),
            issue: "#1759",
            detail: format!(
                "FSAVE index {raw} < 1 for L={l_1based} (hcdfnrad.f)"
            ),
        })?;
    if idx == 0 || idx > state.fsave.len() {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "difmat",
            index: i64::try_from(idx).expect("fits i64"),
            issue: "#1759",
            detail: format!(
                "FSAVE index {idx} out of bounds for L={l_1based} (hcdfnrad.f)"
            ),
        });
    }
    Ok(idx - 1)
}

/// Port of `SUBROUTINE DIFMAT` (`stella/strad/hcdfnrad.f:1-671`).
///
/// Preserves the `-fno-automatic` carryover of `FLX` across zone iterations
/// via `state.hcdfnrad_state.flx` (`hcdfnrad.f:598-599,637-638`).
///
/// # Errors
/// Propagates errors from [`dhaph`], [`ursos`], [`volen`], [`oparon_opacit`],
/// [`happa`], [`traneq`], and [`difjac`], and returns
/// [`StellaError::UpstreamOutOfBounds`] on out-of-range indices (including the
/// `LfrDebug = 56` debug branch at `hcdfnrad.f:654-662`, `#2175`).
#[allow(clippy::too_many_lines)]
pub fn difmat(state: &mut StradState) -> Result<(), StellaError> {
    let nzon_i32 = state.nzon;
    if !(1..=i32::try_from(MZON).expect("MZON fits i32")).contains(&nzon_i32) {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "difmat",
            index: i64::from(nzon_i32),
            issue: "#1759",
            detail: format!(
                "Nzon ({nzon_i32}) outside 1..={MZON} (hcdfnrad.f:129)"
            ),
        });
    }
    if !(0..=i32::try_from(NFREQ).expect("NFREQ fits i32"))
        .contains(&state.nfrus)
    {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "difmat",
            index: i64::from(state.nfrus),
            issue: "#1759",
            detail: format!(
                "Nfrus ({}) outside 0..={NFREQ} (hcdfnrad.f:151)",
                state.nfrus
            ),
        });
    }
    let nzon = usize::try_from(nzon_i32).expect("checked >= 1");
    let nfrus = usize::try_from(state.nfrus).expect("checked >= 0");
    let nydim_i32 = i32::try_from(NYDIM).expect("fits i32");

    state.nfun += 1;
    state.kbad = 0;

    let mut ry = vec![0.0_f64; nzon];
    let mut uy = vec![0.0_f64; nzon];
    let mut ty = vec![0.0_f64; nzon];
    for k in 0..nzon {
        ry[k] = state.fsave[k];
        if k > 0 && ry[k] <= ry[k - 1] {
            state.badste = true;
            state.kbad = i32::try_from(k + 1).expect("fits i32");
            return Ok(());
        }
        uy[k] = state.fsave[nzon + k];
        ty[k] = state.fsave[2 * nzon + k];
        if ty[k] <= 30.0 / UTP {
            state.badste = true;
            return Ok(());
        }
    }

    if state.evalja {
        dhaph(state)?;
    }
    let ncnd = state.ncnd;
    let ncnd_p1 = usize::try_from((ncnd + 1).max(1)).expect("max(1) >= 1");
    if state.edtm {
        let tw = ((state.t - state.tfeau) / state.trlx).min(1.0);
        let ww = tw * tw * (3.0 - 2.0 * tw);
        for l in 1..=nfrus {
            for ik in ncnd_p1..=nzon {
                let idx = StradState::km_freq_idx(ik, l);
                state.eddj[idx] =
                    (1.0 - ww) * state.eddo[idx] + ww * state.eddn[idx];
            }
            state.hedd[l - 1] =
                (1.0 - ww) * state.hedo[l - 1] + ww * state.hedn[l - 1];
        }
    } else {
        for l in 1..=nfrus {
            for ik in ncnd_p1..=nzon {
                let idx = StradState::km_freq_idx(ik, l);
                state.eddj[idx] = state.eddn[idx];
            }
            state.hedd[l - 1] = state.hedn[l - 1];
        }
    }

    state.km = 0;
    state.jac = 0;
    state.r1 = state.rce;
    state.u1 = 0.0;
    state.fl1 = 0.0;
    state.fc1 = 0.0;
    state.rs1 = state.r1 * state.r1;
    state.rc1 = state.rs1 * state.r1;
    state.dm1 = 0.0;
    state.tp1 = 0.0;
    state.tp1up4 = 0.0;
    state.rcinv1 = 0.0;
    state.fllf1 = 0.0;
    state.flrt1 = 0.0;
    state.cm1inv = 0.0;
    for ii in 1..=NATOM {
        state.eos.yat[ii - 1] = state.yabun[StradState::yabun_idx(ii, 1)];
    }

    state.r2 = ry[0];
    state.rs2 = state.r2 * state.r2;
    state.rc2 = state.rs2 * state.r2;
    state.u2 = uy[0];
    state.dm2 = state.dm[0];
    state.rcinv2 = 3.0 / (state.rc2 - state.rc1);
    state.pl2 = state.dm2 * state.rcinv2;
    state.tp2 = ty[0];
    state.eos.pl = state.pl2;
    state.eos.tp = state.tp2;
    state.tp2up4 = pow4(state.tp2);
    state.eos.rad_p = state.km <= ncnd && ncnd != 0;
    state.eos.chem = state.chem0[0];
    ursos(&mut state.eos)?;
    volen(state, 1)?;
    state.chem0[0] = state.eos.chem;
    let mut ptth = state.eos.tp * state.eos.pt;
    state.kmhap = 1;
    if ncnd >= 1 {
        oparon_opacit(state)?;
    } else {
        oparon_opacit(state)?;
        happa(state)?;
        state.hapl2[..nfrus].copy_from_slice(&state.happal[..nfrus]);
        state.haab2[..nfrus].copy_from_slice(&state.hapabs[..nfrus]);
        add_thick_rad_terms(state, 1, nfrus, &mut ptth);
    }
    state.chem0[0] = state.eos.chem;
    state.uu2 = state.u2 - state.u1 * (state.rs1 / state.rs2);
    state.uq2 = state.uu2 - state.eps_uq;
    state.aq2 = state.aq;
    state.quhalf = if state.uu2 < 0.0 {
        state.uu2 * (state.aq2 * state.pl2)
    } else {
        0.0
    };
    state.q2 = state.quhalf * state.uu2;
    state.pq2 = state.eos.p * state.upi + state.q2;
    state.eng2 = state.eos.eng;
    state.cap2 = state.eos.cappa;
    state.tptq2 = ptth * state.upi + state.q2;
    state.et2 = state.eos.et * state.uei;
    state.pt2 = state.eos.pt * state.upi;
    state.cp2 = state.eos.cp * state.uei / state.pl2;
    state.gra2 = state.eos.da;
    if state.evalja {
        state.b24[..nfrus].fill(0.0);
        state.pt2 = state.eos.pt * state.upi;
        state.engpl2 = state.eos.engpl;
        state.engt2 = state.eos.engt;
        state.pqpl2 = state.pl2
            * ((state.eos.ppl * state.upi)
                + state.uu2 * state.uu2.min(0.0) * state.aq2);
        state.cappl1 = 0.0;
        state.capt1 = 0.0;
        state.qu2 = 2.0 * state.quhalf;
        state.capt2 = state.eos.capt;
        state.cappl2 = state.eos.cappl;
        state.eos.pl = state.pl2 * (1.0 + DELTA);
        state.eos.tp = state.tp2;
        state.eos.chem = state.chem0[0];
        ursos(&mut state.eos)?;
        ptth = state.eos.tp * state.eos.pt;
        if 1 > ncnd {
            state.kmhap = 1;
            happa(state)?;
            state.hapl2d[..nfrus].copy_from_slice(&state.happal[..nfrus]);
            state.haab2d[..nfrus].copy_from_slice(&state.hapabs[..nfrus]);
            add_thick_rad_terms(state, 1, nfrus, &mut ptth);
        }
        state.ptpl2 = ptth * state.upi;
        state.etpl2 = state.eos.et * state.uei;
        state.eos.pl = state.pl2;
        state.eos.tp = state.tp2 * (1.0 + DELTA);
        state.eos.chem = state.chem0[0];
        ursos(&mut state.eos)?;
        ptth = state.eos.tp * state.eos.pt;
        if 1 > ncnd {
            state.kmhap = 1;
            happa(state)?;
            state.hapl2t[..nfrus].copy_from_slice(&state.happal[..nfrus]);
            state.haab2t[..nfrus].copy_from_slice(&state.hapabs[..nfrus]);
            add_thick_rad_terms(state, 1, nfrus, &mut ptth);
        }
        state.ptt2 = ptth * state.upi;
        state.ett2 = state.eos.et * state.uei;
        state.eos.tp = state.tp2;
    }

    while state.km < nzon_i32 {
        state.km += 1;
        let km = state.km;
        let km_u = usize::try_from(km).expect("checked >= 1");
        state.rsm1 = if km != 1 { state.rs0 } else { 0.0 };
        state.r0 = state.r1;
        state.r1 = state.r2;
        state.rs0 = state.rs1;
        state.rs1 = state.rs2;
        state.rc0 = state.rc1;
        state.rc1 = state.rc2;
        state.u0 = state.u1;
        state.u1 = state.u2;
        state.dm0 = state.dm1;
        state.dm1 = state.dm2;
        state.fl0 = state.fl1;
        state.uu1 = state.uu2;
        state.uq1 = state.uq2;
        state.tp0 = state.tp1;
        state.tp1 = state.tp2;
        state.q1 = state.q2;
        state.tp0up4 = state.tp1up4;
        state.tp1up4 = state.tp2up4;
        state.eng0 = state.eng1;
        state.eng1 = state.eng2;
        state.pl0 = state.pl1;
        state.pl1 = state.pl2;
        state.rcinv0 = state.rcinv1;
        state.rcinv1 = state.rcinv2;

        if km <= ncnd {
            state.et1 = state.et2;
            state.tptq1 = state.tptq2;
            state.cap0 = state.cap1;
            state.cap1 = state.cap2;
            state.pt1 = state.pt2;
            state.pq1 = state.pq2;
            state.pqpl1 = state.pqpl2;
        } else if km == ncnd + 1 {
            state.eos.rad_p = false;
            state.eos.pl = state.pl1;
            state.eos.tp = state.tp1;
            for i in 1..=NATOM {
                state.eos.yat[i - 1] =
                    state.yabun[StradState::yabun_idx(i, km_u)];
            }
            state.eos.chem = state.chem0[km_u - 1];
            ursos(&mut state.eos)?;
            state.kmhap = km;
            happa(state)?;
            ptth = state.eos.tp * state.eos.pt;
            add_thick_rad_terms(state, km_u, nfrus, &mut ptth);
            state.pq1 = state.eos.p * state.upi + state.q1;
            state.et1 = state.eos.et * state.uei;
            state.tptq1 = ptth * state.upi + state.q1;
            state.cap0 = state.cap1;
            state.cap1 = state.cap2;
            state.udivr = (state.rs0 * state.u0 + state.rs1 * state.u1)
                / (state.rc0 + state.rc1);
            let du_dr = (state.u1 - state.u0) / (state.r1 - state.r0);
            for l in 1..=nfrus {
                let e = state.eddj[StradState::km_freq_idx(km_u, l)];
                state.dur[l - 1] = du_dr * e + state.udivr * (1.0 - e);
                state.hapl1[l - 1] = state.happal[l - 1];
                state.haab1[l - 1] = state.hapabs[l - 1];
            }
        } else {
            state.et1 = state.et2;
            state.tptq1 = state.tptq2;
            state.pt1 = state.pt2;
            state.pq1 = state.pq2;
            state.pqpl1 = state.pqpl2;
            state.udivr = (state.rs0 * state.u0 + state.rs1 * state.u1)
                / (state.rc0 + state.rc1);
            let du_dr = (state.u1 - state.u0) / (state.r1 - state.r0);
            for l in 1..=nfrus {
                let e = state.eddj[StradState::km_freq_idx(km_u, l)];
                state.dur[l - 1] = du_dr * e + state.udivr * (1.0 - e);
                state.hapl1[l - 1] = state.hapl2[l - 1];
                state.haab1[l - 1] = state.haab2[l - 1];
            }
        }

        if state.evalja {
            state.capt0 = state.capt1;
            state.cappl0 = state.cappl1;
            state.qu1 = state.qu2;
            state.cm0inv = state.cm1inv;
            state.aq1 = state.aq2;
            state.capt1 = state.capt2;
            state.cappl1 = state.cappl2;
            state.fllf0 = state.fllf1;
            state.flrt0 = state.flrt1;
            state.engpl1 = state.engpl2;
            state.engt1 = state.engt2;
            if km <= ncnd {
                state.ptpl1 = state.ptpl2;
                state.ptt1 = state.ptt2;
                state.etpl1 = state.etpl2;
                state.ett1 = state.ett2;
            } else if km == ncnd + 1 {
                state.pt1 = state.eos.pt * state.upi;
                state.pqpl1 = state.eos.pl
                    * ((state.eos.ppl * state.upi)
                        + state.uu1 * state.uu1.min(0.0) * state.aq1);
                state.eos.rad_p = false;
                state.eos.pl = state.pl1 * (1.0 + DELTA);
                state.eos.tp = state.tp1;
                state.eos.chem = state.chem0[km_u - 1];
                ursos(&mut state.eos)?;
                state.kmhap = km;
                oparon_opacit(state)?;
                happa(state)?;
                state.hapl1d[..nfrus].copy_from_slice(&state.happal[..nfrus]);
                state.haab1d[..nfrus].copy_from_slice(&state.hapabs[..nfrus]);
                ptth = state.eos.tp * state.eos.pt;
                add_thick_rad_terms(state, km_u, nfrus, &mut ptth);
                state.ptpl1 = ptth * state.upi;
                state.etpl1 = state.eos.et * state.uei;
                state.cap1d = state.eos.cappa;

                state.eos.pl = state.pl1;
                state.eos.chem = state.chem0[km_u - 1];
                state.eos.tp = state.tp1 * (1.0 + DELTA);
                ursos(&mut state.eos)?;
                state.kmhap = km;
                oparon_opacit(state)?;
                happa(state)?;
                state.hapl1t[..nfrus].copy_from_slice(&state.happal[..nfrus]);
                state.haab1t[..nfrus].copy_from_slice(&state.hapabs[..nfrus]);
                ptth = state.eos.tp * state.eos.pt;
                add_thick_rad_terms(state, km_u, nfrus, &mut ptth);
                state.ptt1 = ptth * state.upi;
                state.ett1 = state.eos.et * state.uei;
                state.cap1t = state.eos.cappa;
            } else {
                state.ptpl1 = state.ptpl2;
                state.ptt1 = state.ptt2;
                state.etpl1 = state.etpl2;
                state.ett1 = state.ett2;
                state.hapl1t[..nfrus].copy_from_slice(&state.hapl2t[..nfrus]);
                state.haab1t[..nfrus].copy_from_slice(&state.haab2t[..nfrus]);
                state.hapl1d[..nfrus].copy_from_slice(&state.hapl2d[..nfrus]);
                state.haab1d[..nfrus].copy_from_slice(&state.haab2d[..nfrus]);
            }
        }

        if km != nzon_i32 {
            for i in 1..=NATOM {
                state.eos.yat[i - 1] =
                    state.yabun[StradState::yabun_idx(i, km_u + 1)];
            }
            state.r2 = ry[km_u];
            state.rs2 = state.r2 * state.r2;
            state.rc2 = state.rs2 * state.r2;
            state.u2 = uy[km_u];
            state.dm2 = state.dm[km_u];
            state.rcinv2 = 3.0 / (state.rc2 - state.rc1);
            state.pl2 = state.dm2 * state.rcinv2;
            state.tp2 = ty[km_u];
            state.eos.pl = state.pl2;
            state.eos.tp = state.tp2;
            state.tp2up4 = pow4(state.tp2);
            state.eos.rad_p = km <= ncnd && ncnd != 0;
            state.eos.chem = state.chem0[km_u];
            ursos(&mut state.eos)?;
            volen(state, km + 1)?;
            state.chem0[km_u] = state.eos.chem;
            ptth = state.eos.tp * state.eos.pt;
            state.kmhap = km + 1;
            if km < ncnd {
                oparon_opacit(state)?;
            } else {
                oparon_opacit(state)?;
                happa(state)?;
                state.hapl2[..nfrus].copy_from_slice(&state.happal[..nfrus]);
                state.haab2[..nfrus].copy_from_slice(&state.hapabs[..nfrus]);
                add_thick_rad_terms(state, km_u + 1, nfrus, &mut ptth);
            }
            state.uu2 = state.u2 - state.u1 * (state.rs1 / state.rs2);
            state.uq2 = state.uu2 - state.eps_uq;
            state.aq2 = state.aq;
            state.quhalf = if state.uu2 < 0.0 {
                state.uu2 * (state.aq2 * state.pl2)
            } else {
                0.0
            };
            state.q2 = state.quhalf * state.uu2;
            state.pq2 = state.eos.p * state.upi + state.q2;
            state.eng2 = state.eos.eng;
            state.cap2 = state.eos.cappa;
            state.tptq2 = ptth * state.upi + state.q2;
            state.et2 = state.eos.et * state.uei;
            state.pt2 = state.eos.pt * state.upi;
            if km < ncnd {
                let dmsum = state.dm1 + state.dm2;
                let num =
                    pow4(state.r1 * state.tp1) - pow4(state.r1 * state.tp2);
                let tsum = state.tp1up4 + state.tp2up4;
                state.fllf1 = num * state.tp1up4 / (state.cap1 * dmsum * tsum);
                state.flrt1 = num * state.tp2up4 / (state.cap2 * dmsum * tsum);
                state.cm1inv = (state.tp1up4 / (state.cap1 * dmsum)
                    + state.tp2up4 / (state.cap2 * dmsum))
                    / tsum;
                state.fl1 = state.fllf1 + state.flrt1;
            } else if km == ncnd {
                let dmsum = state.dm1 + state.dm2;
                let num =
                    pow4(state.r1 * state.tp1) - pow4(state.r1 * state.tp2);
                let tsum = state.tp1up4 + state.tp2up4;
                state.flcor1 = num * state.tp1up4 / (state.cap1 * dmsum * tsum);
                state.flcor2 = num * state.tp2up4 / (state.cap2 * dmsum * tsum);
                state.cm1inv = (state.tp1up4 / (state.cap1 * dmsum)
                    + state.tp2up4 / (state.cap2 * dmsum))
                    / tsum;
                state.fl1 = state.flcor1 + state.flcor2;
                state.flcore = state.fl1;
                state.capcor = state.cap2;
            } else {
                state.fl1 = 0.0;
            }
            if state.evalja {
                state.pt2 = state.eos.pt * state.upi;
                state.engpl2 = state.eos.engpl;
                state.engt2 = state.eos.engt;
                state.pqpl2 = state.pl2
                    * ((state.eos.ppl * state.upi)
                        + state.uu2 * state.uu2.min(0.0) * state.aq2);
                state.qu2 = 2.0 * state.quhalf;
                state.capt2 = state.eos.capt;
                state.cappl2 = state.eos.cappl;
                state.eos.pl = state.pl2 * (1.0 + DELTA);
                state.eos.chem = state.chem0[km_u];
                state.eos.tp = state.tp2;
                ursos(&mut state.eos)?;
                ptth = state.eos.tp * state.eos.pt;
                if km + 1 > ncnd {
                    state.kmhap = km + 1;
                    happa(state)?;
                    state.hapl2d[..nfrus]
                        .copy_from_slice(&state.happal[..nfrus]);
                    state.haab2d[..nfrus]
                        .copy_from_slice(&state.hapabs[..nfrus]);
                    add_thick_rad_terms(state, km_u + 1, nfrus, &mut ptth);
                }
                state.ptpl2 = ptth * state.upi;
                state.etpl2 = state.eos.et * state.uei;
                state.eos.pl = state.pl2;
                state.eos.chem = state.chem0[km_u];
                state.eos.tp = state.tp2 * (1.0 + DELTA);
                ursos(&mut state.eos)?;
                ptth = state.eos.tp * state.eos.pt;
                if km + 1 > ncnd {
                    state.kmhap = km + 1;
                    happa(state)?;
                    state.hapl2t[..nfrus]
                        .copy_from_slice(&state.happal[..nfrus]);
                    state.haab2t[..nfrus]
                        .copy_from_slice(&state.hapabs[..nfrus]);
                    add_thick_rad_terms(state, km_u + 1, nfrus, &mut ptth);
                }
                state.ptt2 = ptth * state.upi;
                state.ett2 = state.eos.et * state.uei;
                state.eos.tp = state.tp2;
            }
        } else {
            state.dm2 = state.dmout;
            state.r2 = state.r1 + (state.r1 - state.r0);
            state.q2 = 0.0;
            state.cm1inv = 1.0
                / (state.cap1 * (state.dm1 + state.dm2)
                    + state.rs1 * state.cfr);
            state.pq2 = 0.0;
            state.fc1 = 0.0;
            state.cfc1 = 0.0;
            if state.evalja {
                state.pqpl2 = 0.0;
                state.qu2 = 0.0;
                state.pt2 = 0.0;
                state.capt2 = 0.0;
                state.cappl2 = 0.0;
                state.pl2 = 0.0;
                state.tp2 = 0.0;
                state.engpl2 = 0.0;
                state.engt2 = 0.0;
            }
        }

        state.fsave[NYDIM + km_u - 1] = state.u1;
        state.rodm = 2.0 / (state.dm1 + state.dm2);
        state.rsodm = state.rs1 * state.rodm;
        state.fsave[NYDIM + nzon + km_u - 1] = state.rsodm
            * (state.pq1 - state.pq2)
            - state.am[km_u - 1] / state.rs1;
        state.dmetin = 1.0 / (state.dm1 * state.et1);
        state.cdmeti = state.ck1 * state.dmetin;
        state.ck2et1 = state.ck2 / state.et1;

        if km <= ncnd {
            state.heatra = (state.fl0 - state.fl1) * state.cdmeti;
            state.flum = state.clum * state.fl1;
            state.hcdfnrad_state.flx0 = state.fl0;
            state.hcdfnrad_state.flx = state.fl1;
            state.fimp = 0.0;
        } else {
            let p1 = spyres_math::glibc::pow(state.r1 - state.r0, state.nrt);
            let p2 = spyres_math::glibc::pow(state.r2 - state.r1, state.nrt);
            state.fsave[NYDIM + nzon + km_u - 1] += state.rodm
                * (state.rtphi[km_u] * state.u0 * (-state.uq1.min(0.0)) / p1
                    - state.rtphi[km_u + 1] * state.u2 * (-state.uq2.min(0.0))
                        / p2);
            state.eos.tp = state.tp1;
            state.eos.pl = state.pl1;
            let dmsum = state.dm1 + state.dm2;
            for l in 0..nfrus {
                state.hapl[l] = state.hapl1[l];
                state.haab[l] = state.haab1[l];
                state.tau1[l] = state.hapl1[l] * dmsum / state.rs1;
                state.tau2[l] = state.hapl2[l] * dmsum / state.rs1;
                let hh = harmonic_h(
                    state.tp1up4,
                    state.tp2up4,
                    state.hapl1[l],
                    state.hapl2[l],
                    state.tau1[l],
                    state.tau2[l],
                );
                state.haph[l] = hh;
                state.haph1[l] = hh;
            }
            state.frst = true;
            traneq(state)?;
            if state.badste {
                return Ok(());
            }
            state.frst = false;
            let mut fimp = 0.0_f64;
            let mut flum = 0.0_f64;
            if km < nzon_i32 {
                for l in 1..=nfrus {
                    let fh = state.fsave[fsave_rad_idx(state, l, state.krad)?];
                    fimp += fh * state.weight[l - 1] * state.haph1[l - 1];
                    flum += fh * state.weight[l - 1];
                }
            } else {
                for l in 1..=nfrus {
                    let fj = state.fsave[fsave_rad_idx(state, l, 0)?];
                    let fh = state.fsave[fsave_rad_idx(state, l, state.krad)?];
                    fimp += fj
                        * state.hedd[l - 1]
                        * state.weight[l - 1]
                        * state.hapl1[l - 1];
                    flum += fh * state.weight[l - 1] * state.hedd[l - 1];
                }
            }
            state.fimp = state.cimp * fimp;
            state.flum = state.clumf * flum * state.rs1;
            state.hcdfnrad_state.flx0 = state.hcdfnrad_state.flx;
            state.hcdfnrad_state.flx = state.flum / state.clum;
            state.fsave[NYDIM + nzon + km_u - 1] += state.fimp;
            for l in 1..=nfrus {
                let idx_j = fsave_rad_idx(state, l, nydim_i32)?;
                let idx_h = fsave_rad_idx(state, l, state.krad + nydim_i32)?;
                state.fsave[idx_j] = state.dfj[l - 1];
                state.fsave[idx_h] = state.dfh[l - 1];
            }
            state.heatra /= state.et1;
        }

        if state.knadap.abs() == 5 {
            state.fsave[NYDIM + nzon + km_u - 1] = 0.0;
        }
        state.dtpold = if state.tp1 > 10.0 / UTP {
            state.eng1 * state.ck2et1
                + (state.rs0 * state.u0 - state.rs1 * state.u1)
                    * (state.tptq1 * state.dmetin)
                + state.heatra
        } else {
            0.0
        };
        state.fsave[NYDIM + 2 * nzon + km_u - 1] = state.dtpold;

        if state.nstep >= state.ndebug && km > ncnd && km < ncnd + 4 {
            // Upstream hardcodes `LfrDebug = 56` (`hcdfnrad.f:654-662`),
            // exceeding `NFREQ = 40`.
            state.lfr_debug = 56;
            if 56 > NFREQ {
                return Err(StellaError::UpstreamOutOfBounds {
                    routine: "difmat",
                    index: 56,
                    issue: "#2175",
                    detail: format!(
                        "LfrDebug = 56 exceeds NFREQ ({NFREQ}) in debug print (hcdfnrad.f:654-662)"
                    ),
                });
            }
        }

        if state.evalja {
            difjac(state)?;
        }
    }
    Ok(())
}
