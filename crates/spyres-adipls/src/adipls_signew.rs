// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 ADIPLS `signew`, including the `|itrsig| >= 2`
//! modes that read trial frequencies from a summary file
//! (`adipls/adipack.c/adipls/signew.n.d.f:1-371`, `#171`, `#1301`).
//!
//! The summary file is a [`FrqStream`] and `rewind` sets its position to
//! zero. The `write` diagnostics are not reproduced. `save` makes every local
//! of `signew` static, so the values that survive between calls are held in
//! [`SignewState`].

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::needless_late_init,
    clippy::if_same_then_else,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::struct_excessive_bools
)]

use spyres_math::{f_sqrt_mesa, powi_f90};

use crate::adipls_rdfrqr::{rdfrqr_with_prev, FrqStream, RdfrqrState};
use crate::error::AdiplsError;
use crate::gensr::notwin;

/// Single-precision `1.e-10` promoted to double (`signew.n.d.f:99`).
const SP_1E_10: f64 = 1.0e-10_f32 as f64;
/// Single-precision `0.1` promoted to double (`signew.n.d.f:119`).
const SP_0P1: f64 = 0.1_f32 as f64;

/// Values `signew` keeps between calls (`save`, `data idsp, ninit /-1,
/// 10 000 000/`), with the state of the `rdfrqr` calls it makes.
#[derive(Debug, Clone, PartialEq)]
pub struct SignewState {
    /// Unit of the summary file read last (`idsp`).
    pub idsp: i64,
    /// Number of the mode read last (`ninit`).
    pub ninit: i64,
    /// Order of the mode read last (`ordn`).
    pub ordn: f64,
    /// Degree of the mode read last (`eln`).
    pub eln: f64,
    /// Frequency-to-`sigma**2` factor for `itr = 3` (`sigfct`).
    pub sigfct: f64,
    /// Last degree returned by `rdfrqr` (`elrn`).
    pub elrn: f64,
    /// Last order returned by `rdfrqr` (`nord`).
    pub nord: i64,
    /// Last `sigma**2` (`sign`).
    pub sign: f64,
    /// Last frequency returned by `rdfrqr` (`frqn`).
    pub frqn: f64,
    /// Whether `elrn`, `nord`, and `frqn` have been initialized by a prior
    /// successful `rdfrqr` read (upstream `save`d locals in `signew`).
    pub has_frq_prev: bool,
    /// Last `ierr` returned by `rdfrqr`.
    pub ierr: i32,
    /// Last summary record (`gs`).
    pub gs: [f64; 50],
    /// State kept by `rdfrqr`.
    pub rd: RdfrqrState,
}

impl Default for SignewState {
    fn default() -> Self {
        Self {
            idsp: -1,
            ninit: 10_000_000,
            ordn: 0.0,
            eln: 0.0,
            sigfct: 0.0,
            elrn: 0.0,
            nord: 0,
            sign: 0.0,
            frqn: 0.0,
            has_frq_prev: false,
            ierr: 0,
            gs: [0.0; 50],
            rd: RdfrqrState::default(),
        }
    }
}

/// Values `signew` reads from common blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignewCommon {
    /// `epsprc` of `common/cprcns/`.
    pub epsprc: f64,
    /// `epsofl` of `common/cprcns/`.
    pub epsofl: f64,
    /// `cgrav` of `common/ccgrav/`.
    pub cgrav: f64,
    /// `data(1)` of `common/rhsdat/`.
    pub data1: f64,
    /// `data(2)` of `common/rhsdat/`.
    pub data2: f64,
    /// `eltrw1`, `eltrw2` of `common/cwindw/`.
    pub eltrw: (f64, f64),
    /// `sgtrw1`, `sgtrw2` of `common/cwindw/`.
    pub sgtrw: (f64, f64),
}

/// Results of [`signew_full`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignewOutput {
    /// Function value; `None` where upstream leaves it unset.
    pub sig: Option<f64>,
    /// Status `icry`.
    pub icry: i32,
}

fn stuck(routine: &'static str) -> AdiplsError {
    AdiplsError::Solver {
        routine,
        message: "rdfrqr failed while elrn < 0, so upstream repeats the read \
                  forever (signew.n.d.f:191-195, :288-292, #1405)"
            .to_string(),
    }
}

/// Step the trial `sigma**2` (`signew`,
/// `adipls/adipack.c/adipls/signew.n.d.f:1-371`).
///
/// `el` is the degree (input for `imd = 1`, output for `imd = 0`); `iordtr`
/// receives `common/cmdtst/ iordtr`.
///
/// # Errors
///
/// [`AdiplsError::Solver`] for the endless re-read described by
/// `stuck`, and from `rdfrqr` (`icase` that upstream stops on).
pub fn signew_full(
    itrsig: i32,
    nsig: i32,
    iselct: i32,
    inomde: i64,
    sigp: f64,
    dfsig: f64,
    ids: i64,
    el: &mut f64,
    cm: &SignewCommon,
    st: &mut SignewState,
    stream: &mut FrqStream,
    iordtr: &mut i64,
) -> Result<SignewOutput, AdiplsError> {
    let itrsga = itrsig.abs();
    let mut icnrew = 0;
    let mut icry = 1;
    let (sgtrw1, sgtrw2) = cm.sgtrw;
    let (eltrw1, eltrw2) = cm.eltrw;
    let done = |sig: Option<f64>, icry: i32| Ok(SignewOutput { sig, icry });
    if itrsga == 1 {
        let sign;
        if nsig == 1 {
            sign = sigp + dfsig;
        } else if nsig == 2 || nsig == 3 {
            let isig = if sigp < 0.0 { -1 } else { 1 };
            let mut sig = f_sqrt_mesa(f64::from(isig) * sigp);
            if nsig == 2 {
                sig += dfsig;
            } else {
                sig /= 1.0_f64 + dfsig * sig;
            }
            sign = f64::from(isig) * sig * sig;
        } else {
            return done(None, -1);
        }
        // `sign` is the `save`d variable (`signew.n.d.f:68,97`): it is set
        // before the window test and outlives the call.
        st.sign = sign;
        if notwin(sgtrw1, sgtrw2, sign) {
            return done(None, -1);
        }
        return done(Some(sign), icry);
    }
    if itrsga > 7 {
        return done(None, -1);
    }
    let itr = itrsga / 2;
    let itrs = if itrsig < 0 { -itr } else { itr };
    let imd = itrsga % 2;
    if ids != st.idsp || (imd == 0 && inomde < st.ninit) {
        // `if(istdpr.gt.0) write(istdpr,*) 'Rewinding on entry'`
        // (`signew.n.d.f:167`).
        let pr = crate::print::istdpr();
        if pr > 0 {
            let _ = crate::print::wlist(
                pr,
                &[crate::print::fs("Rewinding on entry")],
            );
        }
        stream.pos = 0;
        icnrew = 1;
        st.ninit = 0;
        st.ordn = cm.epsofl;
        st.eln = -1.0;
        st.idsp = ids;
        if itr == 3 {
            st.sigfct = 3.947_842e-11_f64 * powi_f90(cm.data2, 3)
                / (cm.cgrav * cm.data1);
        }
    }
    let nstop = st.ninit - 1;
    let mut n = st.ninit;

    // One `rdfrqr` call; the outputs replace the saved values only when the
    // read succeeded, as upstream's dummy arguments are left untouched.
    let read = |st: &mut SignewState,
                stream: &mut FrqStream|
     -> Result<(), AdiplsError> {
        let mut gs = st.gs;
        let prev = st.has_frq_prev.then_some((st.elrn, st.nord, st.frqn));
        let o = rdfrqr_with_prev(itrs, ids, &mut gs, &mut st.rd, stream, prev)?;
        st.ierr = o.ierr;
        if o.ierr == 0 {
            st.gs = gs;
            st.elrn = o.el;
            st.nord = o.nord;
            st.sign = o.sig;
            st.frqn = o.frq;
            st.has_frq_prev = true;
        }
        Ok(())
    };
    let set_eln = |st: &mut SignewState| {
        if itr == 1 {
            st.eln = st.gs[17];
        } else if itr == 2 {
            st.eln = st.gs[0];
        } else {
            st.eln = st.elrn;
            st.sign = st.sigfct * st.frqn * st.frqn;
        }
    };

    'l40: loop {
        if n <= 0 || iselct == -1 {
            n += 1;
            loop {
                read(st, stream)?;
                if st.elrn < 0.0 {
                    if st.ierr != 0 {
                        // signew.n.d.f:195, #1405
                        return Err(stuck("signew"));
                    }
                    continue;
                }
                break;
            }
            st.ordn = st.nord as f64;
            set_eln(st);
        }
        if iselct == -1 {
            st.ninit = n;
            if imd == 1 && (st.eln - *el).abs() > SP_1E_10 {
                icry = -1;
            } else if notwin(sgtrw1, sgtrw2, st.sign) {
                icry = -1;
            } else if notwin(eltrw1, eltrw2, st.eln) {
                icry = -1;
            } else {
                *iordtr = st.ordn as i64;
                if imd == 0 {
                    *el = st.eln;
                }
                return done(Some(st.sign), icry);
            }
            return done(None, icry);
        }
        // label 50
        loop {
            let hit = (imd == 0 && n == inomde)
                || (imd == 1
                    && (*el - st.eln).abs() < cm.epsprc
                    && ((inomde as f64) - st.ordn).abs() < SP_0P1);
            if hit {
                let mut out = None;
                if notwin(sgtrw1, sgtrw2, st.sign) {
                    icry = -1;
                } else if notwin(eltrw1, eltrw2, st.eln) {
                    icry = -1;
                } else {
                    out = Some(st.sign);
                    *iordtr = st.ordn as i64;
                    if imd == 0 {
                        *el = st.eln;
                    }
                }
                st.ninit = n;
                return done(out, icry);
            } else if n == nstop {
                icry = if imd == 0 { -2 } else { -1 };
                st.ninit = n;
                return done(None, icry);
            }
            // label 55
            loop {
                read(st, stream)?;
                if st.elrn < 0.0 {
                    if st.ierr != 0 {
                        // signew.n.d.f:292, #1405
                        return Err(stuck("signew"));
                    }
                    continue;
                }
                break;
            }
            if st.ierr > 0 {
                // label 75
                if st.ierr == 2 {
                    return done(None, -3);
                } else if st.ninit <= 1 {
                    icry = if imd == 0 { -2 } else { -1 };
                    st.ninit = n;
                    return done(None, icry);
                } else if icnrew == 1 {
                    return done(None, -2);
                }
                stream.pos = 0;
                icnrew += 1;
                st.ninit = 0;
                n = 0;
                continue 'l40;
            }
            n += 1;
            st.ordn = st.nord as f64;
            set_eln(st);
        }
    }
}
