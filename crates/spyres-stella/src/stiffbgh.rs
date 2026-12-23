#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::range_plus_one,
    clippy::too_many_lines,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::if_not_else
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Backward-differentiation / Adams stiff ODE integrator `VTSTIF` from
//! `stella/strad/stiffbgh.f:1-1379` (`#172`).

use spyres_math::glibc::pow;
use spyres_math::pow2;

use crate::constants::{MAXDER, NYDIM};
use crate::cosetbgh::{coset, rescal};
use crate::error::StellaError;
use crate::hcdfnrad::difmat;
use crate::m28aux::{m28bys, m28cyn};
use crate::m28y12::m28y12;
use crate::nag_io::NagState;
use crate::strad_state::{StradState, LICN, LIRN};

const ANOISE: f64 = 1.0e-12;
const DFLTZR: f64 = 1.0e-75;
const MAXITE: i32 = 3;
const MAXFAI: i32 = 3;
const MAXIT: i32 = 15;
const RMXINI: f64 = 1.0e4;
const RMXNOR: f64 = 10.0;
const RMXFAI: f64 = 2.0;
const IDELAY: i32 = 10;
const ETA: f64 = 1.0e-4;
const RHCORR: f64 = 0.25;
const RHERR3: f64 = 0.1;
const RCTEST: f64 = 0.3;
const BIAS1: f64 = 1.3;
const BIAS2: f64 = 1.2;
const BIAS3: f64 = 1.4;
const LBLOCK: bool = true;
const GROW: bool = true;
const ABORT: [bool; 4] = [false, true, false, true];
const PIVOT: f64 = 1.0e-1;
const M28_THR: f64 = 1.0e-12;

/// Persistent `-fno-automatic` local state for `VTSTIF` (`stiffbgh.f:280-314`).
#[derive(Debug, Clone)]
pub struct StiffLocals {
    /// Last sparse-solver status (`Integer Ifail/0/`).
    pub ifail: i32,
    /// Last return code (`Integer RETCOD/0/`).
    pub retcod: i32,
    /// Previous corrector step norm `D1`.
    pub d1: f64,
    /// Last iterative-refinement residual norm `ERREST`.
    pub errest: f64,
    /// Previous iterative-refinement residual norm `ERROLD`.
    pub errold: f64,
    /// Output `RPMIN` from `M28BYS`.
    pub rpmin: f64,
    /// Last singular row indicator `IRW`.
    pub irw: i32,
    /// Output residual from `M28CYN`.
    pub resid: f64,
    /// Saved correction vector `ERROR(1..NYDIM)`.
    pub error: Vec<f64>,
    /// Saved RHS vector `DB(1..NYDIM)`.
    pub db: Vec<f64>,
    /// Accumulated Newton update `XSAVE(1..NYDIM)`.
    pub xsave: Vec<f64>,
    /// Saved `EL(1..13)`.
    pub el_work: [f64; 13],
    /// Saved `TQ(1..4)`.
    pub tq: [f64; 4],
    /// `EPSJ` local carried across steps under `-fno-automatic`.
    pub epsj: f64,
    /// `LMAX` local carried across steps under `-fno-automatic`.
    pub lmax: usize,
    /// `RH` local carried across steps under `-fno-automatic`.
    pub rh: f64,
}

impl Default for StiffLocals {
    fn default() -> Self {
        Self {
            ifail: 0,
            retcod: 0,
            d1: 0.0,
            errest: 0.0,
            errold: 0.0,
            rpmin: 0.0,
            irw: 0,
            resid: 0.0,
            error: vec![0.0; NYDIM],
            db: vec![0.0; NYDIM],
            xsave: vec![0.0; NYDIM],
            el_work: [0.0; 13],
            tq: [0.0; 4],
            epsj: 0.0,
            lmax: 0,
            rh: 0.0,
        }
    }
}

#[inline]
fn sync_el_to_state(state: &mut StradState, el_work: &[f64; 13]) {
    state.el.copy_from_slice(&el_work[..MAXDER + 1]);
}

#[inline]
fn update_error_thresholds(state: &mut StradState, loc: &StiffLocals) {
    state.edn = pow2(loc.tq[0] * loc.epsj);
    state.e_err = pow2(loc.tq[1] * loc.epsj);
    state.eup = pow2(loc.tq[2] * loc.epsj);
    state.bnd = pow2(loc.tq[3] * loc.epsj);
}

#[inline]
fn predict_y(state: &mut StradState, n: usize, nq: usize) {
    for j1 in 1..=nq {
        for j2 in j1..=nq {
            let j = nq - j2 + j1;
            let dst = NYDIM * (j - 1);
            let src = NYDIM * j;
            for i in 0..n {
                state.y[dst + i] += state.y[src + i];
            }
        }
    }
}

#[inline]
fn retract_y(state: &mut StradState, n: usize, nq: usize) {
    for j1 in 1..=nq {
        for j2 in j1..=nq {
            let j = nq - j2 + j1;
            let dst = NYDIM * (j - 1);
            let src = NYDIM * j;
            for i in 0..n {
                state.y[dst + i] -= state.y[src + i];
            }
        }
    }
}

/// Port of `SUBROUTINE VTSTIF` (`stella/strad/stiffbgh.f:1-1379`).
///
/// Reuses S1c-1 sparse LU routines (`m28y12`, `m28bys`, `m28cyn`) and S1c-2
/// `coset`, `rescal`, and `difmat`. The interactive Jacobian debugger branch
/// (`NSTEP >= NDebug && EVALJA`) is rejected explicitly with
/// [`StellaError::Unsupported`] because `xstella6_mesa` sets
/// `NDebug = 999999990`.
///
/// # Errors
/// Returns [`StellaError`] from `difmat`, `coset`, `rescal`, or the sparse LU
/// solver (`m28y12`/`m28bys`/`m28cyn`).
#[allow(clippy::too_many_lines)]
pub fn vtstif(
    state: &mut StradState,
    nag: &mut NagState,
    loc: &mut StiffLocals,
) -> Result<(), StellaError> {
    let n = state.n_eq as usize;
    state.kflag = 0;
    state.told = state.t;
    let mut numsing: bool;

    // Preparations depending on JSTART (`stiffbgh.f:328-401`).
    if state.jstart == 0 {
        state.hused = 0.0;
        state.nqused = 0;
        state.nold = state.n_eq;
        state.evalja = false;
        state.nq = 1;
        state.fsave[..n].copy_from_slice(&state.y[..n]);
        coset(
            &state.hnt,
            state.meth,
            state.nq,
            &mut loc.el_work,
            &mut loc.tq,
            state.maxord,
            state.idoub,
        )?;
        sync_el_to_state(state, &loc.el_work);
        state.hl = state.h * state.el[0];
        difmat(state)?;
        for i in 0..n {
            state.y[NYDIM + i] = state.fsave[NYDIM + i] * state.h;
        }
        state.lnq = 2;
        state.idoub = state.lnq + 1;
        state.rmax = RMXINI;
        // Upstream `EPS * SQRT(Real(N))` promotes `f32` `sqrt(Real(N))` to `f64` (`:349`).
        loc.epsj = state.eps * f64::from((state.n_eq as f32).sqrt());
        state.trend = 1.0;
        state.oldl0 = 1.0;
        state.rc = 0.0;
        state.hold = state.h;
        state.meo = state.meth;
        state.evalja = true;
        state.oldjac = false;
        state.needbr = true;
        loc.lmax = (state.maxord + 1) as usize;
        state.epsold = loc.epsj;
    } else if state.jstart < 0 {
        loc.epsj = state.eps * f64::from((state.n_eq as f32).sqrt());
        if state.meth == state.meo {
            if loc.epsj != state.epsold {
                state.epsold = loc.epsj;
            }
        } else {
            state.idoub = state.lnq + 1;
        }
        if state.n_eq != state.nold {
            state.idoub = state.lnq + 1;
            state.evalja = true;
            state.oldjac = false;
            state.nold = state.n_eq;
        }
        if state.h != state.hold {
            loc.rh = state.h / state.hold;
            state.h = state.hold;
            let mut rh = loc.rh;
            let mut rc = state.rc;
            rescal(state, NYDIM, &mut rh, state.rmax, &mut rc, state.lnq)?;
            loc.rh = rh;
            state.rc = rc;
            state.idoub = state.lnq + 1;
        }
        state.epsold = loc.epsj;
    }

    state.hnt[0] = state.h;
    coset(
        &state.hnt,
        state.meth,
        state.nq,
        &mut loc.el_work,
        &mut loc.tq,
        state.maxord,
        state.idoub,
    )?;
    sync_el_to_state(state, &loc.el_work);
    state.rc = state.rc * state.el[0] / state.oldl0;
    state.oldl0 = state.el[0];
    update_error_thresholds(state, loc);

    if state.nstep % state.mbatch == 0 {
        state.needbr = true;
    }
    loc.retcod = 0;

    // General step loop while RETCOD == 0 (`stiffbgh.f:430-1357`).
    while loc.retcod == 0 {
        if (state.rc - 1.0).abs() > RCTEST || state.nstep % state.mbatch == 0 {
            state.evalja = true;
        }
        if loc.ifail == 13 {
            state.needbr = true;
            state.evalja = true;
        }
        state.t += state.h;
        predict_y(state, n, state.nq as usize);

        // Repeat until !EVALJA || RETCOD != 0 (`stiffbgh.f:450-1355`).
        loop {
            let mut iter = 0_i32;
            loc.error[..n].fill(0.0);
            state.fsave[..n].copy_from_slice(&state.y[..n]);
            let mut corrco = false;

            while !corrco && iter < MAXITE {
                state.badste = false;
                state.hl = state.h * state.el[0];
                if state.nstep >= state.ndebug && state.evalja {
                    return Err(StellaError::Unsupported(
                        "VTSTIF Jacobian debugger (NSTEP >= NDebug) is outside S1c-3 scope (#2197)"
                            .to_string(),
                    ));
                }
                difmat(state)?;
                if state.badste {
                    iter = MAXITE;
                    state.evalja = false;
                    state.oldjac = false;
                    loc.ifail = 13;
                    continue;
                }
                loc.xsave[..n].fill(0.0);

                if state.evalja {
                    let nzmod = state.nzmod as usize;
                    state.asave[..nzmod].copy_from_slice(&state.ajac[..nzmod]);
                    if state.needbr {
                        loc.ifail = 111;
                        state.irn[..nzmod].copy_from_slice(&state.irs[..nzmod]);
                        state.icn[..nzmod].copy_from_slice(&state.ics[..nzmod]);
                        m28y12(
                            nag,
                            state.n_eq,
                            state.nzmod,
                            &mut state.ajac,
                            LICN as i32,
                            &mut state.irn,
                            LIRN as i32,
                            &mut state.icn,
                            PIVOT,
                            &mut state.ikeep,
                            &mut state.iw,
                            &mut state.wjac,
                            LBLOCK,
                            GROW,
                            ABORT,
                            &mut state.idisp,
                            &mut loc.ifail,
                            M28_THR,
                        )?;
                        state.needbr = false;
                        loc.irw = state.idisp[10];
                        if loc.ifail == 2 {
                            numsing = true;
                            state.needbr = true;
                            iter = MAXITE;
                            state.evalja = false;
                            state.oldjac = false;
                            loc.ifail = 13;
                        } else {
                            numsing = false;
                        }
                    } else {
                        loc.ifail = 11;
                        let idisp2 = [state.idisp[0], state.idisp[1]];
                        let mut rpmin = loc.rpmin;
                        m28bys(
                            nag,
                            state.n_eq,
                            state.nzmod,
                            &mut state.ajac,
                            LICN as i32,
                            &state.irs,
                            &state.ics,
                            &mut state.icn,
                            &state.ikeep,
                            &mut state.iw,
                            &mut state.wjac,
                            GROW,
                            ETA,
                            &mut rpmin,
                            ABORT[3],
                            &idisp2,
                            &mut loc.ifail,
                        )?;
                        loc.rpmin = rpmin;
                        if loc.ifail != 0 || state.wjac[0] > 1.0e50 {
                            loc.ifail = 111;
                            state.irn[..nzmod]
                                .copy_from_slice(&state.irs[..nzmod]);
                            state.icn[..nzmod]
                                .copy_from_slice(&state.ics[..nzmod]);
                            state.ajac[..nzmod]
                                .copy_from_slice(&state.asave[..nzmod]);
                            m28y12(
                                nag,
                                state.n_eq,
                                state.nzmod,
                                &mut state.ajac,
                                LICN as i32,
                                &mut state.irn,
                                LIRN as i32,
                                &mut state.icn,
                                PIVOT,
                                &mut state.ikeep,
                                &mut state.iw,
                                &mut state.wjac,
                                LBLOCK,
                                GROW,
                                ABORT,
                                &mut state.idisp,
                                &mut loc.ifail,
                                M28_THR,
                            )?;
                            state.needbr = false;
                        }
                        loc.irw = state.iw[0];
                        if loc.ifail == 6 {
                            numsing = true;
                            state.needbr = true;
                            iter = MAXITE;
                            state.evalja = false;
                            state.oldjac = false;
                            loc.ifail = 13;
                        } else {
                            numsing = false;
                            state.needbr = false;
                        }
                    }
                    let _ = numsing;
                    state.evalja = false;
                    state.oldjac = false;
                    state.rc = 1.0;
                    state.njac += 1;
                }

                // Back-substitution with iterative refinement (`stiffbgh.f:920-968`).
                for i in 0..n {
                    let v = state.fsave[NYDIM + i] * state.h
                        - state.y[NYDIM + i]
                        - loc.error[i];
                    state.fsave[NYDIM + i] = v;
                    loc.db[i] = v;
                }
                let mut itq = 0_i32;
                if loc.ifail != 13 {
                    loop {
                        let idisp2 = [state.idisp[0], state.idisp[1]];
                        let mut resid = loc.resid;
                        m28cyn(
                            state.n_eq,
                            &state.ajac,
                            LICN as i32,
                            &state.icn,
                            &mut state.ikeep,
                            &mut state.fsave[NYDIM..],
                            &mut state.wjac,
                            1,
                            &idisp2,
                            &mut resid,
                            &mut loc.ifail,
                        )?;
                        loc.resid = resid;
                        if loc.ifail != 13 {
                            loc.errold = loc.errest;
                            loc.errest = 0.0;
                            let mut xmod = 0.0_f64;
                            for id in 0..n {
                                let step = state.fsave[NYDIM + id];
                                loc.xsave[id] += step;
                                xmod += loc.xsave[id].abs();
                                loc.errest += step.abs();
                                state.fsave[id] = 0.0;
                            }
                            let nzmod = state.nzmod as usize;
                            for k in 0..nzmod {
                                let r = (state.irs[k] - 1) as usize;
                                let c = (state.ics[k] - 1) as usize;
                                state.fsave[r] += loc.xsave[c] * state.asave[k];
                            }
                            for il in 0..n {
                                state.fsave[NYDIM + il] =
                                    loc.db[il] - state.fsave[il];
                            }
                            itq += 1;
                            if loc.errest <= ANOISE * xmod
                                || loc.ifail == 13
                                || (itq > 2 && loc.errest > loc.errold)
                                || itq > MAXIT
                            {
                                if loc.errest > xmod * 0.1 * state.eps {
                                    state.needbr = true;
                                }
                                break;
                            }
                        } else {
                            let nzmod = state.nzmod as usize;
                            state.irn[..nzmod]
                                .copy_from_slice(&state.irs[..nzmod]);
                            state.icn[..nzmod]
                                .copy_from_slice(&state.ics[..nzmod]);
                            state.ajac[..nzmod]
                                .copy_from_slice(&state.asave[..nzmod]);
                            state.needbr = true;
                            state.evalja = true;
                            break;
                        }
                    }
                }

                if loc.ifail != 13 {
                    let mut d = 0.0_f64;
                    for i in 0..n {
                        loc.error[i] += loc.xsave[i];
                        let rel = loc.xsave[i] / state.ymax[i];
                        d += rel * rel;
                        state.fsave[i] =
                            state.y[i] + state.el[0] * loc.error[i];
                    }
                    if iter != 0 {
                        state.trend = (0.9 * state.trend).max(d / loc.d1);
                    }
                    corrco = d * (2.0 * state.trend).min(1.0) <= state.bnd;
                    loc.d1 = d;
                    iter += 1;
                } else {
                    iter = MAXITE;
                    state.evalja = false;
                    state.oldjac = false;
                }
            }

            if corrco {
                // Corrector converged; perform error test (`stiffbgh.f:1010-1287`).
                let mut d = 0.0_f64;
                let mut ermax = 0.0_f64;
                state.maxer = 0;
                for i in 0..n {
                    let rel = loc.error[i] / state.ymax[i];
                    let sq = rel * rel;
                    if sq > ermax {
                        ermax = sq;
                        state.maxer = (i + 1) as i32;
                    }
                    d += sq;
                }
                state.oldjac = true;
                if d <= state.e_err {
                    state.hused = state.h;
                    state.nqused = state.nq;
                    state.kflag = 0;
                    if state.meth == 3 {
                        for j in (3..=7).rev() {
                            state.hnt[j - 1] = state.hnt[j - 2] + state.h;
                        }
                        state.hnt[1] = state.h;
                    }
                    let lnq = state.lnq as usize;
                    for j in 0..lnq {
                        let el_j = state.el[j];
                        let col = NYDIM * j;
                        for i in 0..n {
                            state.y[col + i] += el_j * loc.error[i];
                        }
                    }
                    if state.idoub == 1 {
                        let mut pr3 = DFLTZR;
                        if state.nq != state.maxord {
                            let mut sum = 0.0_f64;
                            let lmax_col = NYDIM * (loc.lmax - 1);
                            if state.meth != 3 {
                                for i in 0..n {
                                    let rel = (loc.error[i]
                                        - state.y[lmax_col + i])
                                        / state.ymax[i];
                                    sum += rel * rel;
                                }
                                pr3 = 1.0
                                    / (pow(
                                        sum / state.eup,
                                        0.5 / ((state.lnq + 1) as f64),
                                    ) * BIAS3
                                        + DFLTZR);
                            } else {
                                for i in 0..n {
                                    let rel = (loc.error[i] * state.el[0]
                                        / ((state.nq + 2) as f64)
                                        - state.y[lmax_col + i] / loc.tq[2])
                                        / state.ymax[i];
                                    sum += rel * rel;
                                }
                                pr3 = 1.0
                                    / (pow(
                                        sum / (loc.epsj * loc.epsj),
                                        0.5 / ((state.lnq + 1) as f64),
                                    ) * BIAS3
                                        + DFLTZR);
                            }
                        }
                        let pr2 = 1.0
                            / (pow(d / state.e_err, 0.5 / (state.lnq as f64))
                                * BIAS2
                                + DFLTZR);
                        let mut pr1 = DFLTZR;
                        if state.nq != 1 {
                            let mut sum = 0.0_f64;
                            let lnq_col = NYDIM * (state.lnq as usize - 1);
                            for i in 0..n {
                                let rel = state.y[lnq_col + i] / state.ymax[i];
                                sum += rel * rel;
                            }
                            pr1 = 1.0
                                / (pow(
                                    sum / state.edn,
                                    0.5 / (state.nq as f64),
                                ) * BIAS1
                                    + DFLTZR);
                        }
                        if pr2 > pr1 && pr2 > pr3 {
                            loc.rh = pr2;
                        } else {
                            let newq;
                            if pr1 > pr3 {
                                newq = state.nq - 1;
                                loc.rh = pr1;
                            } else if state.nq != state.maxord {
                                newq = state.lnq;
                                loc.rh = pr3;
                                let dst = NYDIM * (newq as usize);
                                let el_lnq = state.el[state.lnq as usize - 1];
                                let lnq_d = state.lnq as f64;
                                for i in 0..n {
                                    state.y[dst + i] =
                                        loc.error[i] * el_lnq / lnq_d;
                                }
                            } else {
                                newq = state.nq;
                                loc.rh = pr3;
                            }
                            state.nq = newq;
                            state.lnq = state.nq + 1;
                        }
                        let mut rh = loc.rh;
                        let mut rc = state.rc;
                        rescal(
                            state, NYDIM, &mut rh, state.rmax, &mut rc,
                            state.lnq,
                        )?;
                        loc.rh = rh;
                        state.rc = rc;
                        state.idoub = state.lnq + 1;
                        loc.retcod = 3;
                    } else {
                        state.idoub -= 1;
                        if state.idoub == 1 && state.nq != state.maxord {
                            let lmax_col = NYDIM * (loc.lmax - 1);
                            state.y[lmax_col..lmax_col + n]
                                .copy_from_slice(&loc.error[..n]);
                        }
                        if state.meth == 3 {
                            let pr2 = 1.0
                                / (pow(
                                    d / state.e_err,
                                    0.5 / (state.lnq as f64),
                                ) * BIAS2
                                    + DFLTZR);
                            loc.rh = pr2;
                            let mut rh = loc.rh;
                            let mut rc = state.rc;
                            rescal(
                                state, NYDIM, &mut rh, state.rmax, &mut rc,
                                state.lnq,
                            )?;
                            loc.rh = rh;
                            state.rc = rc;
                        }
                        loc.retcod = 4;
                    }
                } else {
                    // Error test failed (`stiffbgh.f:1153-1285`).
                    state.nfail += 1;
                    state.kflag -= 1;
                    state.t = state.told;
                    retract_y(state, n, state.nq as usize);
                    state.rmax = RMXFAI;
                    if state.h.abs() <= state.hmin * 1.000_01 {
                        loc.retcod = 1;
                    } else if state.kflag <= -MAXFAI {
                        loc.rh = (state.hmin / state.h.abs()).max(RHERR3);
                        state.h *= loc.rh;
                        state.hl = state.h * state.el[0];
                        state.fsave[..n].copy_from_slice(&state.y[..n]);
                        difmat(state)?;
                        for i in 0..n {
                            state.y[NYDIM + i] =
                                state.fsave[NYDIM + i] * state.h;
                        }
                        state.evalja = false;
                        state.rc = 0.0;
                        state.idoub = IDELAY;
                        if state.nq != 1 {
                            state.nq = 1;
                            state.lnq = 2;
                            coset(
                                &state.hnt,
                                state.meth,
                                state.nq,
                                &mut loc.el_work,
                                &mut loc.tq,
                                state.maxord,
                                state.idoub,
                            )?;
                            sync_el_to_state(state, &loc.el_work);
                            state.oldl0 = state.el[0];
                            update_error_thresholds(state, loc);
                        }
                    } else {
                        let pr2 = 1.0
                            / (pow(d / state.e_err, 0.5 / (state.lnq as f64))
                                * BIAS2
                                + DFLTZR);
                        if state.nq == 1 {
                            loc.rh = pr2;
                            let mut rh = loc.rh;
                            let mut rc = state.rc;
                            rescal(
                                state, NYDIM, &mut rh, state.rmax, &mut rc,
                                state.lnq,
                            )?;
                            loc.rh = rh;
                            state.rc = rc;
                            state.idoub = state.lnq + 1;
                        } else {
                            let mut sum = 0.0_f64;
                            let lnq_col = NYDIM * (state.lnq as usize - 1);
                            for i in 0..n {
                                let rel = state.y[lnq_col + i] / state.ymax[i];
                                sum += rel * rel;
                            }
                            let pr1 = 1.0
                                / (pow(
                                    sum / state.edn,
                                    0.5 / (state.nq as f64),
                                ) * BIAS1
                                    + DFLTZR);
                            if pr1 <= pr2 {
                                loc.rh = pr2;
                                if state.meth == 3 {
                                    state.hnt[0] = state.h * loc.rh;
                                    coset(
                                        &state.hnt,
                                        state.meth,
                                        state.nq,
                                        &mut loc.el_work,
                                        &mut loc.tq,
                                        state.maxord,
                                        state.idoub,
                                    )?;
                                    sync_el_to_state(state, &loc.el_work);
                                    state.rc =
                                        state.rc * state.el[0] / state.oldl0;
                                    state.oldl0 = state.el[0];
                                    update_error_thresholds(state, loc);
                                    let mut rh = loc.rh;
                                    let mut rc = state.rc;
                                    rescal(
                                        state, NYDIM, &mut rh, state.rmax,
                                        &mut rc, state.lnq,
                                    )?;
                                    loc.rh = rh;
                                    state.rc = rc;
                                } else {
                                    let mut rh = loc.rh;
                                    let mut rc = state.rc;
                                    rescal(
                                        state, NYDIM, &mut rh, state.rmax,
                                        &mut rc, state.lnq,
                                    )?;
                                    loc.rh = rh;
                                    state.rc = rc;
                                    state.idoub = state.lnq + 1;
                                }
                            } else {
                                state.lnq = state.nq;
                                state.nq -= 1;
                                loc.rh = pr1;
                                state.hnt[0] = state.h * loc.rh;
                                coset(
                                    &state.hnt,
                                    state.meth,
                                    state.nq,
                                    &mut loc.el_work,
                                    &mut loc.tq,
                                    state.maxord,
                                    state.idoub,
                                )?;
                                sync_el_to_state(state, &loc.el_work);
                                state.rc = state.rc * state.el[0] / state.oldl0;
                                state.oldl0 = state.el[0];
                                update_error_thresholds(state, loc);
                                let mut rh = loc.rh;
                                let mut rc = state.rc;
                                rescal(
                                    state, NYDIM, &mut rh, state.rmax, &mut rc,
                                    state.lnq,
                                )?;
                                loc.rh = rh;
                                state.rc = rc;
                                state.idoub = state.lnq + 1;
                            }
                        }
                    }
                }
            } else {
                // Corrector failed to converge (`stiffbgh.f:1293-1353`).
                state.niter += 1;
                if state.oldjac {
                    state.evalja = true;
                } else {
                    state.t = state.told;
                    state.rmax = RMXFAI;
                    retract_y(state, n, state.nq as usize);
                    if state.h.abs() <= state.hmin * 1.000_01 {
                        loc.retcod = 2;
                    } else {
                        loc.rh = RHCORR;
                        if state.meth == 3 {
                            state.hnt[0] = state.h * loc.rh;
                            coset(
                                &state.hnt,
                                state.meth,
                                state.nq,
                                &mut loc.el_work,
                                &mut loc.tq,
                                state.maxord,
                                state.idoub,
                            )?;
                            sync_el_to_state(state, &loc.el_work);
                            update_error_thresholds(state, loc);
                            state.rc = state.rc * state.el[0] / state.oldl0;
                            state.oldl0 = state.el[0];
                            let mut rh = loc.rh;
                            let mut rc = state.rc;
                            rescal(
                                state, NYDIM, &mut rh, state.rmax, &mut rc,
                                state.lnq,
                            )?;
                            loc.rh = rh;
                            state.rc = rc;
                        } else {
                            let mut rh = loc.rh;
                            let mut rc = state.rc;
                            rescal(
                                state, NYDIM, &mut rh, state.rmax, &mut rc,
                                state.lnq,
                            )?;
                            loc.rh = rh;
                            state.rc = rc;
                            state.idoub = state.lnq + 1;
                        }
                    }
                }
            }

            if !state.evalja || loc.retcod != 0 {
                break;
            }
        }
    }

    // Exit (`stiffbgh.f:1363-1378`).
    match loc.retcod {
        1 => state.kflag = -1,
        2 => state.kflag = -2,
        3 => state.rmax = RMXNOR,
        _ => {}
    }
    state.hold = state.h;
    state.jstart = state.nq;
    Ok(())
}
