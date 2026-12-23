#![allow(
    clippy::comparison_chain,
    clippy::if_not_else,
    clippy::manual_midpoint,
    clippy::missing_panics_doc
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytical/finite-difference sparse Jacobian assembly (`DIFJAC`) from
//! `stella/strad/hcdfjrad.f:1-914` (`#172`). `-fno-automatic` carryover for
//! `DFLDTP`/`DFLDRR` is tracked in `#2174`.

use spyres_math::glibc::{exp as exp_rn, pow as pow_rn};

use crate::constants::{NFREQ, NVARS, NYDIM, PI, UTP};
use crate::error::StellaError;
use crate::strad_state::{blackd_fn, StradState, DELTA, NZ, ZERJ};
use crate::traneq::traneq;

#[inline]
fn theta(z: f64) -> f64 {
    0.5 * (1.0_f64.copysign(z) + 1.0)
}

#[inline]
fn fsave_at(
    state: &StradState,
    k_offset: i32,
    add: i32,
) -> Result<f64, StellaError> {
    let raw = i32::try_from(NVARS).expect("fits i32") * state.nzon - state.ncnd
        + (state.nzon - state.ncnd) * k_offset
        + state.km
        + add;
    let idx =
        usize::try_from(raw).map_err(|_| StellaError::UpstreamOutOfBounds {
            routine: "difjac",
            index: i64::from(raw),
            issue: "#1759",
            detail: format!("FSAVE index {raw} < 1 (hcdfjrad.f)"),
        })?;
    if idx == 0 || idx > state.fsave.len() {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "difjac",
            index: i64::try_from(idx).expect("fits i64"),
            issue: "#1759",
            detail: format!("FSAVE index {idx} out of bounds (hcdfjrad.f)"),
        });
    }
    Ok(state.fsave[idx - 1])
}

#[inline]
fn harmonic_h_parts(
    tp1_4: f64,
    tp2_4: f64,
    h1: f64,
    h2: f64,
    t1: f64,
    t2: f64,
) -> (f64, f64) {
    let e1 = exp_rn(-t1);
    let e2 = exp_rn(-t2);
    let num = tp1_4 + tp2_4;
    let den = (tp2_4 / h2) * (1.0 + 1.5 * (e2 + t2 - 1.0) * e1)
        + (tp1_4 / h1) * (1.0 + 1.5 * (e1 + t1 - 1.0) * e2);
    (num, den)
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
    let (num, den) = harmonic_h_parts(tp1_4, tp2_4, h1, h2, t1, t2);
    num / den
}

#[inline]
fn emit(state: &mut StradState, row: i32, col: i32, val: f64) {
    state.jac += 1;
    let j = usize::try_from(state.jac).expect("positive jac");
    state.set_jac_entry(j, row, col, val);
}

#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

#[inline]
fn pow3(x: f64) -> f64 {
    x * x * x
}

/// Port of `SUBROUTINE DIFJAC` (`stella/strad/hcdfjrad.f:1-914`).
///
/// Preserves upstream quirks verbatim:
/// - `DFLDTP` is persisted across consecutive calls via
///   `state.difjac_state.dfldtp` (`hcdfjrad.f:416,556`, `-fno-automatic`).
/// - For `DUR(1) <= 0` and `L == 1`, `A40(1)` uses `FREQMN(2)^4 * (1 - EDDJ(Km, 2))`
///   instead of index `1` (`hcdfjrad.f:705`, `#2173`).
/// - For `Ncnd < 0`, `FH0`/`FH1` clamping mirrors `traneq.f:153-175`
///   (`hcdfjrad.f:507-529`, `#2173`).
///
/// # Errors
/// Propagates errors from [`traneq`], returns [`StellaError::Convergence`] if
/// `NZMOD >= NZ - 1` (`hcdfjrad.f:908-912`), and returns
/// [`StellaError::UpstreamOutOfBounds`] on out-of-range indices (`#1759`).
#[allow(clippy::too_many_lines)]
pub fn difjac(state: &mut StradState) -> Result<(), StellaError> {
    let nfrus = usize::try_from(state.nfrus).map_err(|_| {
        StellaError::UpstreamOutOfBounds {
            routine: "difjac",
            index: i64::from(state.nfrus),
            issue: "#1759",
            detail: "Nfrus < 0 in DIFJAC".to_string(),
        }
    })?;
    if nfrus > NFREQ {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "difjac",
            index: i64::from(state.nfrus),
            issue: "#1759",
            detail: format!("Nfrus ({nfrus}) > NFREQ ({NFREQ}) in DIFJAC"),
        });
    }
    let km = state.km;
    if km < 1 || km > state.nzon {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "difjac",
            index: i64::from(km),
            issue: "#1759",
            detail: format!("Km ({km}) outside 1..={} in DIFJAC", state.nzon),
        });
    }
    let km_u = usize::try_from(km).expect("checked >= 1");
    let nzon = state.nzon;
    let ncnd = state.ncnd;
    let nvars_i32 = i32::try_from(NVARS).expect("fits i32");
    let nydim_i32 = i32::try_from(NYDIM).expect("fits i32");
    let hl = state.hl;

    let mut haph1d = [0.0_f64; NFREQ];
    let mut haph2d = [0.0_f64; NFREQ];
    let mut tau1d = [0.0_f64; NFREQ];
    let mut tau2d = [0.0_f64; NFREQ];
    let mut tau1t = [0.0_f64; NFREQ];
    let mut tau2t = [0.0_f64; NFREQ];
    let mut a40 = [0.0_f64; NFREQ];
    let mut b40 = [0.0_f64; NFREQ];
    let mut a41 = [0.0_f64; NFREQ];
    let mut b41 = [0.0_f64; NFREQ];
    let mut b51 = [0.0_f64; NFREQ];
    let mut a50 = [0.0_f64; NFREQ];
    let mut b50 = [0.0_f64; NFREQ];
    let mut c50 = [0.0_f64; NFREQ];
    let mut b42 = [0.0_f64; NFREQ];
    let mut b52 = [0.0_f64; NFREQ];
    let mut b55 = [0.0_f64; NFREQ];
    let mut b44 = [0.0_f64; NFREQ];
    let mut a45 = [0.0_f64; NFREQ];
    let mut b45 = [0.0_f64; NFREQ];
    let mut b54 = [0.0_f64; NFREQ];
    let mut a55 = [0.0_f64; NFREQ];
    let mut c55 = [0.0_f64; NFREQ];
    let mut b15 = [0.0_f64; NFREQ];
    let mut c52 = [0.0_f64; NFREQ];
    let mut c54 = [0.0_f64; NFREQ];
    let mut a42 = [0.0_f64; NFREQ];
    let mut z40 = [0.0_f64; NFREQ];
    let mut b25 = [0.0_f64; NFREQ];
    let mut a25 = [0.0_f64; NFREQ];
    let mut bc44 = [0.0_f64; NFREQ];
    let mut ba44 = [0.0_f64; NFREQ];

    let b01 = -hl;
    let hlrsdm = hl * state.rsodm;
    let mut b10 = -hl
        * 2.0
        * ((state.pq1 - state.pq2) * state.rodm * state.r1
            + state.am[km_u - 1] / state.rc1)
        + hlrsdm
            * (state.pqpl1 * (state.rcinv1 * state.rs1)
                + state.pqpl2 * (state.rcinv2 * state.rs1)
                - 2.0
                    * (state.qu1 * state.u0 * (state.rs0 / state.rc1)
                        + state.qu2 * state.u1 * (state.r1 / state.rs2)));
    let mut b11 =
        1.0 - hlrsdm * (state.qu1 + state.qu2 * (state.rs1 / state.rs2));
    let mut b12 = -state.pt1 * hlrsdm;
    let (mut a10, mut a11) = if km == 1 {
        (ZERJ, ZERJ)
    } else {
        (
            (2.0 * state.qu1 * state.r0 * state.u0 / state.rs1
                - state.pqpl1 * (state.rcinv1 * state.rs0))
                * hlrsdm,
            state.qu1 * (state.rs0 / state.rs1) * hlrsdm,
        )
    };

    let (mut c10, mut c11, mut c12);
    if km == nzon {
        c11 = ZERJ;
        c12 = ZERJ;
        c10 = ZERJ;
        let mut flumd1 = 0.0_f64;
        let mut flumt1 = 0.0_f64;
        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            let fj = fsave_at(state, l_i32 - 1, 0)?;
            b15[l - 1] = -hl
                * state.weight[l - 1]
                * state.haph1[l - 1]
                * state.cimp
                * state.hedd[l - 1];
            flumd1 += fj
                * state.weight[l - 1]
                * state.hapl1d[l - 1]
                * state.hedd[l - 1];
            flumt1 += fj
                * state.weight[l - 1]
                * state.hapl1t[l - 1]
                * state.hedd[l - 1];
        }
        flumd1 *= state.cimp;
        flumt1 *= state.cimp;
        b10 += hl * (flumd1 - state.fimp) / DELTA * (state.rcinv1 * state.rs1);
        a10 -= hl * (flumd1 - state.fimp) / DELTA * (state.rcinv1 * state.rs0);
        b12 -= hl * (flumt1 - state.fimp) / (DELTA * state.tp1);
    } else if km <= ncnd {
        c10 = (2.0 * state.qu2 * state.u1 * (state.rs1 / state.rc2)
            - state.pqpl2 * (state.rcinv2 * state.rs2))
            * hlrsdm;
        c11 = state.qu2 * hlrsdm;
        c12 = state.pt2 * hlrsdm;
    } else {
        c10 = (2.0 * state.qu2 * state.u1 * (state.rs1 / state.rc2)
            - state.pqpl2 * (state.rcinv2 * state.rs2))
            * hlrsdm;
        c11 = state.qu2 * hlrsdm;
        c12 = state.pt2 * hlrsdm;
        let mut flumd1 = 0.0_f64;
        let mut flumd2 = 0.0_f64;
        let mut flumt1 = 0.0_f64;
        let mut flumt2 = 0.0_f64;
        let dmsum = state.dm1 + state.dm2;
        let tp1_p4 = pow4(state.tp1 * (1.0 + DELTA));
        let tp2_p4 = pow4(state.tp2 * (1.0 + DELTA));
        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            let fh = fsave_at(state, l_i32 - 1, state.krad)?;
            b15[l - 1] =
                -hl * state.weight[l - 1] * state.haph1[l - 1] * state.cimp;
            tau1d[l - 1] = state.hapl1d[l - 1] * dmsum / state.rs1;
            tau2d[l - 1] = state.hapl2d[l - 1] * dmsum / state.rs1;
            tau1t[l - 1] = state.hapl1t[l - 1] * dmsum / state.rs1;
            tau2t[l - 1] = state.hapl2t[l - 1] * dmsum / state.rs1;
            let (h1d_num, h1d_den) = harmonic_h_parts(
                state.tp1up4,
                state.tp2up4,
                state.hapl1d[l - 1],
                state.hapl2[l - 1],
                tau1d[l - 1],
                state.tau2[l - 1],
            );
            let h1d = h1d_num / h1d_den;
            let h2d = harmonic_h(
                state.tp1up4,
                state.tp2up4,
                state.hapl1[l - 1],
                state.hapl2d[l - 1],
                state.tau1[l - 1],
                tau2d[l - 1],
            );
            haph1d[l - 1] = h1d;
            haph2d[l - 1] = h2d;
            // Matches inline left-to-right `fh * weight * num / den` (`hcdfjrad.f:162-174`).
            flumd1 += fh * state.weight[l - 1] * h1d_num / h1d_den;
            flumd2 += fh * state.weight[l - 1] * h2d;
            let (h1t_num, h1t_den) = harmonic_h_parts(
                tp1_p4,
                state.tp2up4,
                state.hapl1t[l - 1],
                state.hapl2[l - 1],
                tau1t[l - 1],
                state.tau2[l - 1],
            );
            let (h2t_num, h2t_den) = harmonic_h_parts(
                state.tp1up4,
                tp2_p4,
                state.hapl1[l - 1],
                state.hapl2t[l - 1],
                state.tau1[l - 1],
                tau2t[l - 1],
            );
            flumt1 += fh * state.weight[l - 1] * h1t_num / h1t_den;
            flumt2 += fh * state.weight[l - 1] * h2t_num / h2t_den;
        }
        flumd1 *= state.cimp;
        flumd2 *= state.cimp;
        flumt1 *= state.cimp;
        flumt2 *= state.cimp;
        b10 -= hl
            * (-(flumd1 - state.fimp) / DELTA * (state.rcinv1 * state.rs1)
                + (flumd2 - state.fimp) / DELTA * (state.rcinv2 * state.rs1));
        a10 +=
            hl * (-(flumd1 - state.fimp) / DELTA * (state.rcinv1 * state.rs0));
        c10 -=
            hl * (-(flumd2 - state.fimp) / DELTA * (state.rcinv2 * state.rs2));
        b12 -= hl * (flumt1 - state.fimp) / (DELTA * state.tp1);
        c12 -= hl * (flumt2 - state.fimp) / (DELTA * state.tp2);
        if km == 1 {
            a10 = ZERJ;
            a11 = ZERJ;
        }
    }

    if km > ncnd {
        let hlrodm = hl * state.rodm;
        let dr10 = state.r1 - state.r0;
        let dr21 = state.r2 - state.r1;
        let p1 = pow_rn(dr10, state.nrt);
        let p2 = pow_rn(dr21, state.nrt);
        let rt_k = state.rtphi[km_u];
        let rt_kp1 = state.rtphi[km_u + 1];
        let th1 = theta(-state.uq1);
        let th2 = theta(-state.uq2);
        let m_uq1 = state.uq1.min(0.0);
        let m_uq2 = state.uq2.min(0.0);
        b10 -= hlrodm
            * (rt_k * state.u0 / p1
                * (m_uq1 / dr10 * state.nrt
                    - 2.0 * th1 * state.u0 * (state.rs0 / state.rc1))
                + rt_kp1 * state.u2 / p2
                    * (m_uq2 / dr21 * state.nrt
                        - 2.0 * th2 * state.u1 * (state.r1 / state.rs2)));
        a10 -= hlrodm
            * (-rt_k * state.u1 / p1
                * (m_uq1 / dr10 * state.nrt
                    - 2.0 * th1 * state.u0 * (state.r0 / state.rs1)));
        c10 -= hlrodm
            * (rt_kp1 * state.u2 / p2
                * (-m_uq2 / dr21 * state.nrt
                    + 2.0 * th2 * state.u1 * (state.rs1 / state.rc2)));
        b11 -= hlrodm
            * (-rt_k / p1 * (state.u0 * th1)
                - rt_kp1 / p2 * (state.u2 * th2 * (state.rs1 / state.rs2)));
        a11 -= hlrodm
            * (rt_k / p1 * (-m_uq1 + state.u0 * th1 * (state.rs0 / state.rs1)));
        c11 -= hlrodm * (rt_kp1 / p2 * (m_uq2 + state.u2 * th2));
    }
    if km == 1 {
        a10 = ZERJ;
        a11 = ZERJ;
    }

    let mut krow = km;
    emit(state, krow, km, 1.0);
    emit(state, krow, km + nzon, b01);

    krow = nzon + km;
    if state.knadap.abs() == 5 {
        emit(state, krow, krow, 1.0);
    } else {
        if a10 != ZERJ {
            emit(state, krow, km - 1, a10);
        }
        emit(state, krow, km, b10);
        if c10 != ZERJ {
            emit(state, krow, km + 1, c10);
        }
        if a11 != ZERJ {
            emit(state, krow, krow - 1, a11);
        }
        emit(state, krow, krow, b11);
        if c11 != ZERJ {
            emit(state, krow, krow + 1, c11);
        }
        emit(state, krow, 2 * nzon + km, b12);
        if c12 != ZERJ {
            emit(state, krow, 2 * nzon + km + 1, c12);
        }
        if km > ncnd {
            for l in 1..=nfrus {
                let l_i32 = i32::try_from(l).expect("fits i32");
                let col = if km != nzon {
                    km + nvars_i32 * nzon
                        + (nzon - ncnd) * (l_i32 - 1 + state.nfrus)
                        - ncnd
                } else {
                    km + nvars_i32 * nzon + (nzon - ncnd) * (l_i32 - 1) - ncnd
                };
                emit(state, krow, col, b15[l - 1]);
            }
        }
    }

    if km > ncnd {
        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            a25[l - 1] = ZERJ;
            if state.lthick[StradState::lthick_idx(l, km_u)] {
                state.b24[l - 1] = ZERJ;
                if km > ncnd + 1 {
                    a25[l - 1] = -hl
                        * state.ckrad
                        * state.rs0
                        * state.dmetin
                        * state.weight[l - 1];
                }
                b25[l - 1] = hl
                    * state.ckrad
                    * state.rs1
                    * state.dmetin
                    * state.weight[l - 1];
            } else {
                let fj = fsave_at(state, l_i32 - 1, 0)?;
                state.b24[l - 1] = -hl * theta(fj) * state.ckrad / state.et1
                    * state.haab1[l - 1]
                    * state.weight[l - 1];
                b25[l - 1] = ZERJ;
            }
        }
    }

    let rcmet0 = state.cm0inv * state.cdmeti;
    let rcmet1 = state.cm1inv * state.cdmeti;
    state.eos.pl = state.pl1 * (1.0 + DELTA);
    state.eos.tp = state.tp1;
    let ptdist = state.ptpl1;
    let et11 = state.etpl1;
    if km > ncnd {
        let dmsum = state.dm1 + state.dm2;
        for l in 0..nfrus {
            state.hapl[l] = state.hapl1d[l];
            state.haab[l] = state.haab1d[l];
            state.haph[l] = harmonic_h(
                state.tp1up4,
                state.tp2up4,
                state.hapl1d[l],
                state.hapl2[l],
                tau1d[l],
                state.tau2[l],
            );
            let _ = dmsum;
        }
    }
    let tptq11 =
        ptdist + state.uu1 * state.uu1.min(0.0) * (state.aq1 * state.eos.pl);
    let dmetn1 = 1.0 / (state.dm1 * et11);
    let mut dtpnew = state.eng1 * (state.ck2 / et11)
        + (state.rs0 * state.u0 - state.rs1 * state.u1) * tptq11 * dmetn1;
    if km <= ncnd {
        dtpnew += (state.fl0 - state.fl1) * (state.ck1 * dmetn1);
    } else {
        if km == ncnd + 1 && km > 1 {
            state.flcore = state.flcor1
                + (pow4(state.r0 * state.tp0) - pow4(state.r0 * state.tp1))
                    * state.tp1up4
                    / (state.cap1d
                        * (state.dm0 + state.dm1)
                        * (state.tp0up4 + state.tp1up4));
            state.capcor = state.cap1d;
        } else {
            state.flcore = 0.0;
        }
        traneq(state)?;
        dtpnew += state.heatra / et11;
    }

    let mut tppl =
        (dtpnew - state.dtpold) / DELTA + state.ck2et1 * state.engpl1;
    if km < ncnd {
        tppl += (state.fllf1 - state.flrt0) * state.cappl1 / state.cap1
            * state.cdmeti;
    } else if km == ncnd {
        tppl += (state.flcor1 - state.flrt0) * state.cappl1 / state.cap1
            * state.cdmeti;
    } else {
        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            let f_j = fsave_at(state, l_i32 - 1, nydim_i32)?;
            let f_h = fsave_at(state, l_i32 - 1, state.krad + nydim_i32)?;
            state.dfjdpl[l - 1] = (state.dfj[l - 1] - f_j) / DELTA;
            state.dfhdpl[l - 1] = (state.dfh[l - 1] - f_h) / DELTA;
        }
    }

    let (mut z20, mut a20, a21, mut a22);
    if km != 1 {
        let tpu0 = state.rs0 * ((state.tptq1 + 2.0 * state.q1) * state.dmetin);
        let mut tpr0 = tppl * state.rcinv1 * state.rs0
            + 2.0
                * state.r0
                * state.u0
                * ((state.tptq1 + 2.0 * state.q1) * state.dmetin);
        if km <= ncnd {
            let tpt0 = (4.0 * state.r0 * pow3(state.r0 * state.tp0)) * rcmet0
                + (state.fllf0 * (4.0 / state.tp0 - state.capt0 / state.cap0)
                    - 4.0 * state.fl0 * pow3(state.tp0)
                        / (state.tp0up4 + state.tp1up4))
                    * state.cdmeti;
            let tprm1 = -state.fllf0 * state.cappl0 / state.cap0
                * state.rcinv0
                * state.cdmeti;
            // Left-to-right `(tpr0 + term) - tprm1 * rs0` matches Fortran (`hcdfjrad.f:335`).
            tpr0 = (tpr0
                + 4.0
                    * (state.tp0 * pow3(state.r0 * state.tp0)
                        - state.tp1 * pow3(state.r0 * state.tp1))
                    * rcmet0)
                - tprm1 * state.rs0;
            a20 = -tpr0 * hl;
            a22 = -hl * tpt0;
            z20 = if km > 2 {
                -hl * tprm1 * state.rsm1
            } else {
                ZERJ
            };
        } else {
            a20 = -tpr0 * hl;
            a22 = ZERJ;
            z20 = ZERJ;
        }
        a21 = -hl * tpu0;
    } else {
        a21 = ZERJ;
        a22 = ZERJ;
        z20 = ZERJ;
        a20 = ZERJ;
    }

    let (tpr2, tpr1, tpt2);
    if km < ncnd {
        tpr2 = -state.flrt1 * state.cappl2 / state.cap2
            * state.rcinv2
            * state.cdmeti;
        tpr1 = -tppl * state.rcinv1 * state.rs1
            - 4.0
                * ((state.r1
                    * (state.u1 * (0.5 * state.tptq1 + state.q1)
                        + state.q1
                            * ((state.rs0 / state.rs1) * state.u0
                                - state.u1)))
                    * state.dmetin
                    + (state.tp1 * pow3(state.r1 * state.tp1)
                        - state.tp2 * pow3(state.r1 * state.tp2))
                        * rcmet1)
            - tpr2 * state.rs1;
        tpt2 = (4.0 * state.r1 * pow3(state.r1 * state.tp2)) * rcmet1
            - (state.flrt1 * (4.0 / state.tp2 - state.capt2 / state.cap2)
                - 4.0 * state.fl1 * pow3(state.tp2)
                    / (state.tp1up4 + state.tp2up4))
                * state.cdmeti;
    } else if km == ncnd && km < nzon {
        let dmsum = state.dm1 + state.dm2;
        tpr2 = -state.flcor2 / (state.cap2 * dmsum)
            * state.cappl2
            * dmsum
            * state.rcinv2
            * state.cdmeti;
        let mut dfldrr = 4.0 * state.fl1 / state.r1;
        tpr1 = -tppl * state.rcinv1 * state.rs1
            - 4.0
                * (state.r1
                    * (state.u1 * (0.5 * state.tptq1 + state.q1)
                        + state.q1
                            * ((state.rs0 / state.rs1) * state.u0 - state.u1)))
                * state.dmetin
            - (dfldrr
                - state.flcor2 / (state.cap2 * dmsum)
                    * (state.cappl2 * dmsum * state.rcinv2 * state.rs1))
                * state.cdmeti;
        dfldrr +=
            state.flcor1 / state.cap1 * state.cappl1 * state.rcinv1 * state.rs1;
        // Persisted `-fno-automatic` local read on the subsequent `Km == Ncnd + 1` call (`hcdfjrad.f:366,369,567`).
        state.difjac_state.dfldrr = dfldrr;
        tpt2 = (4.0 * state.r1 * pow3(state.r1 * state.tp2)) * rcmet1
            + (4.0 * state.fl1 * pow3(state.tp2)
                / (state.tp1up4 + state.tp2up4)
                - 4.0 * state.flcor2 / state.tp2
                + state.flcor2 / (state.cap2 * dmsum) * state.capt2 * dmsum)
                * state.cdmeti;
    } else {
        tpr2 = 0.0;
        tpt2 = 0.0;
        tpr1 = -tppl * state.rcinv1 * state.rs1
            - 4.0
                * (state.r1
                    * (state.u1 * (0.5 * state.tptq1 + state.q1)
                        + state.q1
                            * ((state.rs0 / state.rs1) * state.u0 - state.u1)))
                * state.dmetin;
    }

    state.eos.pl = state.pl1;
    let dtp = state.tp1 * DELTA;
    state.eos.tp = state.tp1 + dtp;
    let tp_4 = pow4(state.eos.tp);
    let ptdist = state.ptt1;
    let et11 = state.ett1;
    if km > ncnd {
        for l in 0..nfrus {
            state.hapl[l] = state.hapl1t[l];
            state.haab[l] = state.haab1t[l];
            state.haph[l] = harmonic_h(
                tp_4,
                state.tp2up4,
                state.hapl1t[l],
                state.hapl2[l],
                tau1t[l],
                state.tau2[l],
            );
        }
    }
    let tptq11 =
        ptdist + state.uu1 * state.uu1.min(0.0) * (state.aq1 * state.eos.pl);
    let dmetn1 = 1.0 / (state.dm1 * et11);
    let mut dtpnew = state.eng1 * (state.ck2 / et11)
        + (state.rs0 * state.u0 - state.rs1 * state.u1) * tptq11 * dmetn1;
    if km <= ncnd {
        dtpnew += (state.fl0 - state.fl1) * (state.ck1 * dmetn1);
    } else {
        if km == ncnd + 1 && km > 1 {
            let dmsum01 = state.dm0 + state.dm1;
            state.flcore = (pow4(state.r0 * state.tp0)
                - pow4(state.r0 * state.eos.tp))
                * (state.tp0up4 / (state.cap0 * dmsum01)
                    + tp_4 / ((state.cap1 + state.capt1 * dtp) * dmsum01))
                / (state.tp0up4 + tp_4);
            state.capcor = state.cap1t;
        } else {
            state.flcore = 0.0;
        }
        traneq(state)?;
        dtpnew += state.heatra / et11;
        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            let f_j = fsave_at(state, l_i32 - 1, nydim_i32)?;
            let f_h = fsave_at(state, l_i32 - 1, state.krad + nydim_i32)?;
            b42[l - 1] = hl * (f_j - state.dfj[l - 1]) / dtp;
            b52[l - 1] = hl * (f_h - state.dfh[l - 1]) / dtp;
        }
    }

    let mut tpt1 = (dtpnew - state.dtpold) / dtp + state.ck2et1 * state.engt1;
    if km < ncnd {
        tpt1 = (tpt1
            + (state.flrt0 * (4.0 / state.tp1 - state.capt1 / state.cap1)
                - 4.0 * state.fl0 * pow3(state.tp1)
                    / (state.tp0up4 + state.tp1up4)
                - state.fllf1 * (4.0 / state.tp1 - state.capt1 / state.cap1)
                + 4.0 * state.fl1 * pow3(state.tp1)
                    / (state.tp1up4 + state.tp2up4))
                * state.cdmeti)
            - 4.0
                * (state.r1 * pow3(state.r1 * state.tp1) * rcmet1
                    + state.r0 * pow3(state.r0 * state.tp1) * rcmet0);
    } else if km == ncnd {
        let dfldtp = 4.0 * state.r1 * pow3(state.r1 * state.tp1) * state.cm1inv
            + (4.0 * state.flcor1 / state.tp1
                - 4.0 * state.fl1 * pow3(state.tp1)
                    / (state.tp1up4 + state.tp2up4)
                - state.flcor1 / state.cap1 * state.capt1);
        // Persisted `-fno-automatic` local read on the subsequent `Km == Ncnd + 1` call (`hcdfjrad.f:416,556`).
        state.difjac_state.dfldtp = dfldtp;
        tpt1 = (tpt1
            + (state.flrt0 * (4.0 / state.tp1 - state.capt1 / state.cap1)
                - 4.0 * state.fl0 * pow3(state.tp1)
                    / (state.tp0up4 + state.tp1up4)
                - dfldtp)
                * state.cdmeti)
            - 4.0 * state.r0 * pow3(state.r0 * state.tp1) * rcmet0;
    }

    let tpu1 = -state.rs1 * (state.tptq1 + 2.0 * state.q1) * state.dmetin;
    let mut b20 = -tpr1 * hl;
    let mut b21 = -hl * tpu1;
    let mut b22 = 1.0 - hl * tpt1;
    let (mut c20, mut c22) = if km <= ncnd {
        (-(hl * tpr2) * state.rs2, -hl * tpt2)
    } else {
        (ZERJ, ZERJ)
    };

    krow = 2 * nzon + km;
    let mut a21_eff = a21;
    if state.tp1 <= 10.0 / UTP {
        if km <= ncnd {
            b21 = 0.0;
            a21_eff = 0.0;
            c20 = 0.0;
            b22 = 1.0;
            a22 = 0.0;
            c22 = 0.0;
            a20 = 0.0;
            b20 = 0.0;
            z20 = ZERJ;
        } else {
            a22 = ZERJ;
            z20 = ZERJ;
            c20 = ZERJ;
            c22 = ZERJ;
            b21 = 0.0;
            a21_eff = 0.0;
            b22 = 1.0;
            a20 = 0.0;
            b20 = 0.0;
        }
    }
    if c20 != ZERJ {
        emit(state, krow, km + 1, c20);
    }
    if a21_eff != ZERJ {
        emit(state, krow, nzon + km - 1, a21_eff);
    }
    emit(state, krow, nzon + km, b21);
    emit(state, krow, krow, b22);
    if c22 != ZERJ {
        emit(state, krow, km + 1 + 2 * nzon, c22);
    }
    if km > ncnd {
        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            let base_col =
                km + nvars_i32 * nzon + (nzon - ncnd) * (l_i32 - 1) - ncnd;
            if state.b24[l - 1] != ZERJ {
                emit(state, krow, base_col, state.b24[l - 1]);
            }
            if b25[l - 1] != ZERJ {
                emit(state, krow, base_col + state.krad, b25[l - 1]);
            }
            if a25[l - 1] != ZERJ {
                emit(state, krow, base_col + state.krad - 1, a25[l - 1]);
            }
        }
    }

    if km > ncnd {
        let dfldtp_saved = state.difjac_state.dfldtp;
        let dfldrr_saved = state.difjac_state.dfldrr;
        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            let fj = fsave_at(state, l_i32 - 1, 0)?;
            let fh0 = if km == ncnd + 1 {
                state.fhcore[l - 1]
            } else {
                let raw_fh0 = fsave_at(state, l_i32 - 1, state.krad - 1)?;
                if raw_fh0.abs() > state.floor[NVARS] && ncnd < 0 {
                    let eddh_k = state.eddh[km_u - 1];
                    if raw_fh0 < 0.0 {
                        // Upstream quirk (`hcdfjrad.f:509`, `#2173`).
                        -raw_fh0.abs().min(fj.abs() * 2.0 * eddh_k)
                    } else {
                        // Upstream quirk (`hcdfjrad.f:512`, `#2173`).
                        let fj_m1 = fsave_at(state, l_i32 - 1, -1)?;
                        raw_fh0.abs().min(fj_m1.abs() * 2.0 * eddh_k)
                    }
                } else {
                    raw_fh0
                }
            };
            let raw_fh1_opt = if km < nzon {
                Some(fsave_at(state, l_i32 - 1, state.krad)?)
            } else {
                None
            };
            let fh1 = if let Some(raw_fh1) = raw_fh1_opt {
                if raw_fh1.abs() > state.floor[NVARS] && ncnd < 0 {
                    let eddh_k = state.eddh[km_u - 1];
                    if raw_fh1 < 0.0 {
                        // Upstream quirk (`hcdfjrad.f:522`, `#2173`).
                        let fj_p1 = fsave_at(state, l_i32 - 1, 1)?;
                        -raw_fh1.abs().min(fj_p1.abs() * 2.0 * eddh_k)
                    } else {
                        // Upstream quirk (`hcdfjrad.f:525`, `#2173`).
                        raw_fh1.abs().min(fj.abs() * 2.0 * eddh_k)
                    }
                } else {
                    raw_fh1
                }
            } else {
                state.hedd[l - 1] * fj
            };

            let eddj_k = state.eddj[StradState::km_freq_idx(km_u, l)];
            let dr10 = state.r1 - state.r0;
            let rc_sum = state.rc0 + state.rc1;
            b44[l - 1] = 1.0
                + hl * (state.clight * state.haab1[l - 1] * state.pl1
                    + (state.u1 - state.u0) / dr10 * (1.0 + eddj_k)
                    + (3.0 - eddj_k) * state.udivr);
            if km > 1 {
                if state.lthick[StradState::lthick_idx(l, km_u)] {
                    a20 -= 2.0
                        * hl
                        * state.r0
                        * fh0
                        * state.ckrad
                        * state.dmetin
                        * state.weight[l - 1];
                    b20 += 2.0
                        * hl
                        * state.r1
                        * fh1
                        * state.ckrad
                        * state.dmetin
                        * state.weight[l - 1];
                }
                a40[l - 1] = hl
                    * (-state.dfjdpl[l - 1] * state.rcinv1 * state.rs0
                        + fj * ((state.u1 - state.u0) / (dr10 * dr10)
                            * (1.0 + eddj_k)
                            + (3.0 - eddj_k) / rc_sum
                                * (2.0 * state.r0 * state.u0
                                    - 3.0 * state.rs0 * state.udivr))
                        + state.clight
                            * (state.rs0
                                * (fh1 * state.rs1 - fh0 * state.rs0)
                                * (state.rcinv1 * state.rcinv1)
                                - 2.0 * fh0 * state.r0 * state.rcinv1));
                a41[l - 1] = hl
                    * fj
                    * (-1.0 / dr10 * (1.0 + eddj_k)
                        + (3.0 - eddj_k) * state.rs0 / rc_sum);
            }
            b40[l - 1] = hl
                * (state.dfjdpl[l - 1] * state.rcinv1 * state.rs1
                    + fj * (-(state.u1 - state.u0) / (dr10 * dr10)
                        * (1.0 + eddj_k)
                        + (3.0 - eddj_k) / rc_sum
                            * (2.0 * state.r1 * state.u1
                                - 3.0 * state.rs1 * state.udivr))
                    + state.clight
                        * (-state.rs1
                            * (fh1 * state.rs1 - fh0 * state.rs0)
                            * (state.rcinv1 * state.rcinv1)
                            + 2.0 * fh1 * state.r1 * state.rcinv1));
            b41[l - 1] = hl
                * fj
                * (1.0 / dr10 * (1.0 + eddj_k)
                    + (3.0 - eddj_k) * state.rs1 / rc_sum);

            if km != ncnd + 1 && km != nzon {
                a45[l - 1] = -(hl * state.clight) * state.rs0 * state.rcinv1;
                b45[l - 1] = (hl * state.clight) * state.rs1 * state.rcinv1;
            } else if km == nzon {
                a45[l - 1] = -(hl * state.clight) * state.rs0 * state.rcinv1;
                b45[l - 1] = ZERJ;
                b44[l - 1] += state.hedd[l - 1]
                    * hl
                    * state.clight
                    * state.rs1
                    * state.rcinv1;
            } else {
                b45[l - 1] = (hl * state.clight) * state.rs1 * state.rcinv1;
                if km > 1 {
                    let t_pert = 0.5 * (state.tp1 + state.tp0 * (1.0 + DELTA));
                    let df0dt = ((state.fl0
                        + dfldtp_saved * state.tp0 * DELTA)
                        * blackd_fn(state, l, t_pert)
                        * state.cap1
                        / (6.0
                            * pow4(t_pert)
                            * state.rs0
                            * state.hapl1[l - 1])
                        - state.fhcore[l - 1])
                        / (state.tp0 * DELTA);
                    if state.lthick[StradState::lthick_idx(l, km_u)] {
                        let t_mid = 0.5 * (state.tp1 + state.tp0);
                        let pref_base = hl
                            * state.ckrad
                            * state.dmetin
                            * state.weight[l - 1]
                            * blackd_fn(state, l, t_mid)
                            * state.cap1
                            / (6.0 * pow4(t_mid) * state.hapl1[l - 1]);
                        z20 += pref_base
                            * (state.flcor1 / state.cap0
                                * state.cappl0
                                * state.rcinv0
                                * state.rsm1);
                        a20 -= pref_base
                            * (state.flcor1 / state.cap0
                                * state.cappl0
                                * state.rcinv0
                                * state.rs0);
                        a22 -= hl
                            * state.rs0
                            * state.ckrad
                            * state.dmetin
                            * state.weight[l - 1]
                            * df0dt;
                    }
                    a42[l - 1] =
                        -(hl * state.clight) * state.rs0 * state.rcinv1 * df0dt;
                    if state.fl0 != 0.0 {
                        let t_mid = 0.5 * (state.tp1 + state.tp0);
                        a40[l - 1] -= hl
                            * state.clight
                            * state.rs0
                            * state.rcinv1
                            * fh0
                            * (dfldrr_saved / state.fl0 - 2.0 / state.r0);
                        z40[l - 1] = hl
                            * state.clight
                            * state.rs0
                            * state.rcinv1
                            * (state.flcor1 / state.cap0
                                * state.cappl0
                                * state.rcinv0
                                * state.rsm1)
                            * state.blckd[l - 1]
                            * state.cap1
                            / (6.0
                                * pow4(t_mid)
                                * state.rs0
                                * state.hapl1[l - 1]);
                        b44[l - 1] += (hl * state.clight)
                            * state.rs0
                            * state.rcinv1
                            // gfortran constant-folds `15.D0/PI**4` to `3FC3B5EF8356C19D`.
                            * (15.0 / (((PI * PI) * PI) * PI))
                            * state.fhcore[l - 1]
                            / state.fl0
                            * state.rs0
                            * state.rs0
                            * state.cm0inv
                            * state.weight[l - 1];
                    }
                }
                a45[l - 1] = ZERJ;
            }

            if km != nzon {
                let eddj_kp1 = state.eddj[StradState::km_freq_idx(km_u + 1, l)];
                let dr20 = state.r2 - state.r0;
                let rc20 = state.rc2 - state.rc0;
                let dmsum = state.dm1 + state.dm2;
                b55[l - 1] = 1.0
                    + 4.0 * hl * state.u1 / state.r1
                    + (hl * state.clight) * state.haph1[l - 1] * 3.0 * dmsum
                        / rc20;
                b54[l - 1] = (hl * state.clight)
                    * (-eddj_k * 2.0 / dr20
                        + (1.5 * eddj_k - 0.5) * state.r0 / state.rs1);
                c54[l - 1] = (hl * state.clight)
                    * (eddj_kp1 * 2.0 / dr20
                        + (1.5 * eddj_kp1 - 0.5) * state.r2 / state.rs1);
                b55[l - 1] += (hl * state.clight) * state.rvis / dr10;
            } else {
                b55[l - 1] = 1.0;
                b54[l - 1] = ZERJ;
                c54[l - 1] = ZERJ;
                a55[l - 1] = ZERJ;
                c55[l - 1] = ZERJ;
            }

            if km < nzon - 1 {
                a55[l - 1] =
                    -(hl * state.clight) * state.rvis * (state.rs0 / state.rs1)
                        / (2.0 * dr10);
                c55[l - 1] =
                    -(hl * state.clight) * state.rvis * (state.rs2 / state.rs1)
                        / (2.0 * dr10);
            } else if km == nzon - 1 {
                a55[l - 1] =
                    -(hl * state.clight) * state.rvis * (state.rs0 / state.rs1)
                        / (2.0 * dr10);
                c55[l - 1] = ZERJ;
                c54[l - 1] -= (hl * state.clight)
                    * state.rvis
                    * state.hedd[l - 1]
                    * (state.rs2 / state.rs1)
                    / (2.0 * dr10);
            } else {
                a55[l - 1] = ZERJ;
                c55[l - 1] = ZERJ;
            }

            if let Some(raw_fh1) = raw_fh1_opt {
                let fj_p1 = fsave_at(state, l_i32 - 1, 1)?;
                let eddj_kp1 = state.eddj[StradState::km_freq_idx(km_u + 1, l)];
                let dr20 = state.r2 - state.r0;
                let rc20 = state.rc2 - state.rc0;
                let dmsum = state.dm1 + state.dm2;
                let grad_fj = eddj_kp1 * fj_p1 - eddj_k * fj;
                if km > 1 {
                    // Upstream uses raw `FSAVE` (`raw_fh1`) here, not clamped `FH1`
                    // (`hcdfjrad.f:600-601,619-628`, `#2173`).
                    a50[l - 1] = hl
                        * (-state.dfhdpl[l - 1] * state.rcinv1 * state.rs0
                            + state.clight
                                * (grad_fj * 2.0 / (dr20 * dr20)
                                    + state.haph1[l - 1]
                                        * 9.0
                                        * state.rs0
                                        * dmsum
                                        / (rc20 * rc20)
                                        * raw_fh1
                                    + (1.5 * eddj_k - 0.5) * fj / state.rs1));
                    if state.capture_diag
                        && state.nstep >= state.ndebug
                        && km > ncnd
                        && km < ncnd + 3
                        && l_i32 == state.lfr_debug
                    {
                        state
                            .log_unit4(format!(" computing A50 Km,L={km} {l}"));
                    }
                } else {
                    a50[l - 1] = ZERJ;
                }
                b50[l - 1] = hl
                    * (-4.0 * raw_fh1 * state.u1 / state.rs1
                        + state.clight
                            * (state.dhaphr[StradState::km_freq_idx(km_u, l)]
                                * 3.0
                                * dmsum
                                / rc20
                                * raw_fh1
                                - 2.0
                                    * ((1.5 * eddj_k - 0.5) * fj * state.r0
                                        + (1.5 * eddj_kp1 - 0.5)
                                            * fj_p1
                                            * state.r2)
                                    / state.rc1));
                c50[l - 1] = hl
                    * state.clight
                    * (-grad_fj * 2.0 / (dr20 * dr20)
                        - (haph2d[l - 1] - state.haph1[l - 1]) / DELTA
                            * state.rcinv2
                            * state.rs2
                            * 3.0
                            * dmsum
                            / rc20
                            * raw_fh1
                        - state.haph1[l - 1] * 9.0 * state.rs2 * dmsum
                            / (rc20 * rc20)
                            * raw_fh1
                        + (1.5 * eddj_kp1 - 0.5) * fj_p1 / state.rs1);
                b51[l - 1] = 4.0 * hl * raw_fh1 / state.r1;
                let denom_h =
                    state.hapl2[l - 1] + state.haplim * state.hapl1[l - 1];
                c52[l - 1] = (hl * state.clight)
                    * (((state.hapl2t[l - 1] - state.hapl2[l - 1])
                        / (DELTA * denom_h)
                        - 4.0)
                        * state.uplim
                        * state.haph1[l - 1]
                        / denom_h
                        + 4.0)
                    * state.haph1[l - 1]
                    * pow3(state.tp2)
                    / (state.tp1up4 + state.tp2up4)
                    * 3.0
                    * dmsum
                    / rc20
                    * raw_fh1;
                if km != nzon - 1 {
                    let fh_p1 = fsave_at(state, l_i32 - 1, state.krad + 1)?;
                    let diff_vis = (fh0 * (state.rs0 / state.rs1) - 2.0 * fh1
                        + fh_p1 * (state.rs2 / state.rs1))
                        / (2.0 * dr10 * dr10);
                    if km > 1 {
                        a50[l - 1] -= (hl * state.clight)
                            * state.rvis
                            * (diff_vis + fh0 * state.r0 / (state.rs1 * dr10));
                    }
                    b50[l - 1] += (hl * state.clight)
                        * state.rvis
                        * (diff_vis
                            + (fh0 * state.rs0 + fh_p1 * state.rs2)
                                / (state.rc1 * dr10));
                    c50[l - 1] -= (hl * state.clight)
                        * state.rvis
                        * (fh_p1 * state.r2 / (state.rs1 * dr10));
                } else {
                    let fh_bc = state.hedd[l - 1] * fj_p1;
                    let diff_vis = (fh0 * (state.rs0 / state.rs1) - 2.0 * fh1
                        + fh_bc * (state.rs2 / state.rs1))
                        / (2.0 * dr10 * dr10);
                    if km > 1 {
                        a50[l - 1] -= (hl * state.clight)
                            * state.rvis
                            * (diff_vis + fh0 * state.r0 / (state.rs1 * dr10));
                    }
                    b50[l - 1] += (hl * state.clight)
                        * state.rvis
                        * (diff_vis
                            + (fh0 * state.rs0 + fh_bc * state.rs2)
                                / (state.rc1 * dr10));
                    c50[l - 1] -= (hl * state.clight)
                        * state.rvis
                        * (fh_bc * state.r2 / (state.rs1 * dr10));
                }
            } else {
                a50[l - 1] = ZERJ;
                b50[l - 1] = ZERJ;
                c50[l - 1] = ZERJ;
                b51[l - 1] = ZERJ;
                c52[l - 1] = ZERJ;
            }

            if state.dur[l - 1] > 0.0 {
                ba44[l - 1] = 0.0;
                if l == 1 {
                    let f2_4 = pow4(state.freqmn[1]);
                    let e2 = state.eddj[StradState::km_freq_idx(km_u, 2)];
                    let fj_2 = fsave_at(state, 1, 0)?;
                    bc44[0] = -(hl * state.dur[1]) * f2_4 / state.weight[0];
                    ba44[0] = ZERJ;
                    if km > 1 {
                        a40[0] -= hl
                            * ((state.u1 - state.u0) / (dr10 * dr10)
                                * (fj_2 * f2_4 * e2)
                                + (2.0 * state.r0 * state.u0
                                    - 3.0 * state.rs0 * state.udivr)
                                    / rc_sum
                                    * (fj_2 * f2_4 * (1.0 - e2)))
                            / state.weight[0];
                        a41[0] -= hl
                            * (-(fj_2 * f2_4 * e2) / dr10
                                + state.rs0 / rc_sum
                                    * (fj_2 * f2_4 * (1.0 - e2)))
                            / state.weight[0];
                    }
                    b40[0] -= hl
                        * (-(state.u1 - state.u0) / (dr10 * dr10)
                            * (fj_2 * f2_4 * e2)
                            + (2.0 * state.r1 * state.u1
                                - 3.0 * state.rs1 * state.udivr)
                                / rc_sum
                                * (fj_2 * f2_4 * (1.0 - e2)))
                        / state.weight[0];
                    b41[0] -= hl
                        * ((fj_2 * f2_4 * e2) / dr10
                            + state.rs1 / rc_sum * (fj_2 * f2_4 * (1.0 - e2)))
                        / state.weight[0];
                } else if l == nfrus {
                    let fl_4 = pow4(state.freqmn[l - 1]);
                    b44[l - 1] +=
                        (hl * state.dur[l - 1]) * fl_4 / state.weight[l - 1];
                    bc44[l - 1] = ZERJ;
                    if km > 1 {
                        a40[l - 1] -= hl
                            * ((state.u1 - state.u0) / (dr10 * dr10)
                                * (-fj * fl_4 * eddj_k)
                                + (2.0 * state.r0 * state.u0
                                    - 3.0 * state.rs0 * state.udivr)
                                    / rc_sum
                                    * (-fj * fl_4 * (1.0 - eddj_k)))
                            / state.weight[l - 1];
                        a41[l - 1] -= hl
                            * (-(-fj * fl_4 * eddj_k) / dr10
                                + state.rs0 / rc_sum
                                    * (-fj * fl_4 * (1.0 - eddj_k)))
                            / state.weight[l - 1];
                    }
                    b40[l - 1] -= hl
                        * (-(state.u1 - state.u0) / (dr10 * dr10)
                            * (-fj * fl_4 * eddj_k)
                            + (2.0 * state.r1 * state.u1
                                - 3.0 * state.rs1 * state.udivr)
                                / rc_sum
                                * (-fj * fl_4 * (1.0 - eddj_k)))
                        / state.weight[l - 1];
                    b41[l - 1] -= hl
                        * ((-fj * fl_4 * eddj_k) / dr10
                            + state.rs1 / rc_sum
                                * (-fj * fl_4 * (1.0 - eddj_k)))
                        / state.weight[l - 1];
                } else {
                    let fl_4 = pow4(state.freqmn[l - 1]);
                    let fp_4 = pow4(state.freqmn[l]);
                    let ep = state.eddj[StradState::km_freq_idx(km_u, l + 1)];
                    let fj_p = fsave_at(state, l_i32, 0)?;
                    let t_e = fj_p * fp_4 * ep - fj * fl_4 * eddj_k;
                    let t_1e =
                        fj_p * fp_4 * (1.0 - ep) - fj * fl_4 * (1.0 - eddj_k);
                    b44[l - 1] +=
                        (hl * state.dur[l - 1]) * fl_4 / state.weight[l - 1];
                    bc44[l - 1] =
                        -(hl * state.dur[l]) * fp_4 / state.weight[l - 1];
                    if km > 1 {
                        a40[l - 1] -= hl
                            * ((state.u1 - state.u0) / (dr10 * dr10) * t_e
                                + (2.0 * state.r0 * state.u0
                                    - 3.0 * state.rs0 * state.udivr)
                                    / rc_sum
                                    * t_1e)
                            / state.weight[l - 1];
                        a41[l - 1] -= hl
                            * (-t_e / dr10 + state.rs0 / rc_sum * t_1e)
                            / state.weight[l - 1];
                    }
                    b40[l - 1] -= hl
                        * (-(state.u1 - state.u0) / (dr10 * dr10) * t_e
                            + (2.0 * state.r1 * state.u1
                                - 3.0 * state.rs1 * state.udivr)
                                / rc_sum
                                * t_1e)
                        / state.weight[l - 1];
                    b41[l - 1] -= hl * (t_e / dr10 + state.rs1 / rc_sum * t_1e)
                        / state.weight[l - 1];
                }
            } else {
                bc44[l - 1] = 0.0;
                if l == 1 {
                    let f1_4 = pow4(state.freqmn[0]);
                    let f2_4 = pow4(state.freqmn[1]);
                    let e2 = state.eddj[StradState::km_freq_idx(km_u, 2)];
                    b44[0] -= (hl * state.dur[0]) * f1_4 / state.weight[0];
                    ba44[0] = ZERJ;
                    if km > 1 {
                        // Upstream quirk (`hcdfjrad.f:705`, `#2173`): uses index 2
                        // (`FREQMN(2)**4 * (1 - EDDJ(Km, 2))`) instead of index 1.
                        a40[0] -= hl
                            * ((state.u1 - state.u0) / (dr10 * dr10)
                                * (fj * f1_4 * eddj_k)
                                + (2.0 * state.r0 * state.u0
                                    - 3.0 * state.rs0 * state.udivr)
                                    / rc_sum
                                    * (fj * f2_4 * (1.0 - e2)))
                            / state.weight[0];
                        a41[0] -= hl
                            * (-(fj * f1_4 * eddj_k) / dr10
                                + state.rs0 / rc_sum
                                    * (fj * f1_4 * (1.0 - eddj_k)))
                            / state.weight[0];
                    }
                    b40[0] -= hl
                        * (-(state.u1 - state.u0) / (dr10 * dr10)
                            * (fj * f1_4 * eddj_k)
                            + (2.0 * state.r1 * state.u1
                                - 3.0 * state.rs1 * state.udivr)
                                / rc_sum
                                * (fj * f1_4 * (1.0 - eddj_k)))
                        / state.weight[0];
                    b41[0] -= hl
                        * ((fj * f1_4 * eddj_k) / dr10
                            + state.rs1 / rc_sum
                                * (fj * f1_4 * (1.0 - eddj_k)))
                        / state.weight[0];
                } else if l == nfrus {
                    let fm_4 = pow4(state.freqmn[l - 2]);
                    let em = state.eddj[StradState::km_freq_idx(km_u, l - 1)];
                    let fj_m = fsave_at(state, l_i32 - 2, 0)?;
                    ba44[l - 1] =
                        (hl * state.dur[l - 2]) * fm_4 / state.weight[l - 1];
                    bc44[l - 1] = ZERJ;
                    if km > 1 {
                        a40[l - 1] -= hl
                            * ((state.u1 - state.u0) / (dr10 * dr10)
                                * (-fj_m * fm_4 * em)
                                + (2.0 * state.r0 * state.u0
                                    - 3.0 * state.rs0 * state.udivr)
                                    / rc_sum
                                    * (-fj_m * fm_4 * (1.0 - em)))
                            / state.weight[l - 1];
                        a41[l - 1] -= hl
                            * (-(-fj_m * fm_4 * em) / dr10
                                + state.rs0 / rc_sum
                                    * (-fj_m * fm_4 * (1.0 - em)))
                            / state.weight[l - 1];
                    }
                    b40[l - 1] -= hl
                        * (-(state.u1 - state.u0) / (dr10 * dr10)
                            * (-fj_m * fm_4 * em)
                            + (2.0 * state.r1 * state.u1
                                - 3.0 * state.rs1 * state.udivr)
                                / rc_sum
                                * (-fj_m * fm_4 * (1.0 - em)))
                        / state.weight[l - 1];
                    b41[l - 1] -= hl
                        * ((-fj_m * fm_4 * em) / dr10
                            + state.rs1 / rc_sum * (-fj_m * fm_4 * (1.0 - em)))
                        / state.weight[l - 1];
                } else {
                    let fl_4 = pow4(state.freqmn[l - 1]);
                    let fm_4 = pow4(state.freqmn[l - 2]);
                    let em = state.eddj[StradState::km_freq_idx(km_u, l - 1)];
                    let fj_m = fsave_at(state, l_i32 - 2, 0)?;
                    let t_e = fj * fl_4 * eddj_k - fj_m * fm_4 * em;
                    let t_1e =
                        fj * fl_4 * (1.0 - eddj_k) - fj_m * fm_4 * (1.0 - em);
                    b44[l - 1] -=
                        (hl * state.dur[l - 1]) * fl_4 / state.weight[l - 1];
                    ba44[l - 1] =
                        (hl * state.dur[l - 2]) * fm_4 / state.weight[l - 1];
                    if km > 1 {
                        a40[l - 1] -= hl
                            * ((state.u1 - state.u0) / (dr10 * dr10) * t_e
                                + (2.0 * state.r0 * state.u0
                                    - 3.0 * state.rs0 * state.udivr)
                                    / rc_sum
                                    * t_1e)
                            / state.weight[l - 1];
                        a41[l - 1] -= hl
                            * (-t_e / dr10 + state.rs0 / rc_sum * t_1e)
                            / state.weight[l - 1];
                    }
                    b40[l - 1] -= hl
                        * (-(state.u1 - state.u0) / (dr10 * dr10) * t_e
                            + (2.0 * state.r1 * state.u1
                                - 3.0 * state.rs1 * state.udivr)
                                / rc_sum
                                * t_1e)
                        / state.weight[l - 1];
                    b41[l - 1] -= hl * (t_e / dr10 + state.rs1 / rc_sum * t_1e)
                        / state.weight[l - 1];
                }
            }
        }

        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            let krow_j =
                km + nvars_i32 * nzon + (nzon - ncnd) * (l_i32 - 1) - ncnd;
            if km > 1 {
                emit(state, krow_j, km - 1, a40[l - 1]);
            }
            emit(state, krow_j, km, b40[l - 1]);
            if km > 1 {
                emit(state, krow_j, km + nzon - 1, a41[l - 1]);
            }
            emit(state, krow_j, km + nzon, b41[l - 1]);
            emit(state, krow_j, km + 2 * nzon, b42[l - 1]);
            if km == ncnd + 1 && km != 1 {
                emit(state, krow_j, km + 2 * nzon - 1, a42[l - 1]);
            }
            emit(state, krow_j, krow_j, b44[l - 1]);
            if km == ncnd + 1 && km != 1 {
                emit(state, krow_j, km - 2, z40[l - 1]);
            }
            if a45[l - 1] != ZERJ {
                emit(state, krow_j, krow_j - 1 + state.krad, a45[l - 1]);
            }
            if b45[l - 1] != ZERJ {
                emit(state, krow_j, krow_j + state.krad, b45[l - 1]);
            }
            if bc44[l - 1] != ZERJ {
                emit(state, krow_j, krow_j + (nzon - ncnd), bc44[l - 1]);
            }
            if ba44[l - 1] != ZERJ {
                emit(state, krow_j, krow_j - (nzon - ncnd), ba44[l - 1]);
            }
        }

        for l in 1..=nfrus {
            let l_i32 = i32::try_from(l).expect("fits i32");
            let krow_h = km + nvars_i32 * nzon + (nzon - ncnd) * (l_i32 - 1)
                - ncnd
                + state.krad;
            if a50[l - 1] != ZERJ {
                emit(state, krow_h, km - 1, a50[l - 1]);
            }
            if b50[l - 1] != ZERJ {
                emit(state, krow_h, km, b50[l - 1]);
            }
            if c50[l - 1] != ZERJ {
                emit(state, krow_h, km + 1, c50[l - 1]);
            }
            if b51[l - 1] != ZERJ {
                emit(state, krow_h, km + nzon, b51[l - 1]);
            }
            emit(state, krow_h, km + 2 * nzon, b52[l - 1]);
            if c52[l - 1] != ZERJ {
                emit(state, krow_h, km + 1 + 2 * nzon, c52[l - 1]);
            }
            if b54[l - 1] != ZERJ {
                emit(state, krow_h, krow_h - state.krad, b54[l - 1]);
            }
            if c54[l - 1] != ZERJ {
                emit(state, krow_h, krow_h + 1 - state.krad, c54[l - 1]);
            }
            if a55[l - 1] != ZERJ {
                emit(state, krow_h, krow_h - 1, a55[l - 1]);
            }
            emit(state, krow_h, krow_h, b55[l - 1]);
            if c55[l - 1] != ZERJ {
                emit(state, krow_h, krow_h + 1, c55[l - 1]);
            }
        }
    }

    krow = 2 * nzon + km;
    if z20 != ZERJ {
        emit(state, krow, km - 2, z20);
    }
    if a20 != ZERJ {
        emit(state, krow, km - 1, a20);
    }
    emit(state, krow, km, b20);
    if a22 != ZERJ {
        emit(state, krow, km - 1 + 2 * nzon, a22);
    }

    state.nzmod = state.jac;
    if usize::try_from(state.nzmod).expect("positive nzmod") >= NZ - 1 {
        state.log_unit4(" NZMOD>NZ".to_string());
        return Err(StellaError::Convergence(
            "NZMOD>NZ in DIFJAC (hcdfjrad.f:908-912)".to_string(),
        ));
    }
    Ok(())
}
