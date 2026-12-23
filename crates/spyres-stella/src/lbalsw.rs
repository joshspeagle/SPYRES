#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Energy loss, model/balance diagnostics, and magnitude output from
//! `stella/strad/lbalsw.f:1-1777` (`#172`).

use spyres_math::{pow2, pow3};

#[inline]
fn pow5_sq(x: f64) -> f64 {
    let x2 = x * x;
    (x2 * x2) * x
}
use std::io::Write;

use spyres_math::glibc::{exp, log, log10, pow};

use crate::burnc::burnc;
use crate::constants::{
    AVOGAR, CSIGM, MZON, NATOM, NFREQ, NVARS, PI, URHO, UTP,
};
use crate::error::StellaError;
use crate::fortran_fmt::{
    fmt_e, fmt_f, fmt_g, fmt_i, fmt_list_f64, fmt_list_i32,
};
use crate::hapsepnc::happa;
use crate::obsubvri::ubvnew;
use crate::oparon::opacit as oparon_opacit;
use crate::sahaandd::ursos;
use crate::strad_state::{StradState, RADC3};
use crate::ubv::ubv;
use crate::volenpumnoint::volen;

#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

/// `FJnois = 1.d-30` (`lbalsw.f:490`).
const FJNOIS: f64 = 1.0e-30;

/// Checked `LTHICK(lfr, km)` read for `PRIBAL` `%B:` output (`lbalsw.f:1016-1017`,
/// `#2178`).
///
/// Upstream declares `COMMON /THICK/ LTHICK(NFREQ, MZON)` (`40 x 400`), while
/// `lbalsw.trf:9` loops `lfr = 1..=75`. For `km = 1..=399` and `lfr = 41..=75`,
/// flat column-major indexing stays inside `COMMON /THICK/` and reads
/// `LTHICK(lfr - 40, km + 1)`. For `km = 400` and `lfr = 41..=75`, the index
/// walks past `COMMON /THICK/` and returns
/// [`StellaError::UpstreamOutOfBounds`] citing `#2178`.
///
/// # Errors
/// Returns [`StellaError::UpstreamOutOfBounds`] if `lfr_1based == 0`,
/// `km_1based == 0`, or the flat index lies past `state.lthick.len()`.
pub fn lthick_for_print_checked(
    state: &StradState,
    lfr_1based: usize,
    km_1based: usize,
) -> Result<bool, StellaError> {
    if lfr_1based == 0 || km_1based == 0 {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "PRIBAL",
            index: if lfr_1based == 0 { 0 } else { km_1based as i64 },
            issue: "#2178",
            detail:
                "1-based LTHICK subscript must be >= 1 (lbalsw.f:1016-1017)"
                    .to_string(),
        });
    }
    let flat = (lfr_1based - 1) + NFREQ * (km_1based - 1);
    if let Some(&val) = state.lthick.get(flat) {
        Ok(val)
    } else {
        Err(StellaError::UpstreamOutOfBounds {
            routine: "PRIBAL",
            index: lfr_1based as i64,
            issue: "#2178",
            detail: format!(
                "LTHICK({lfr_1based}, {km_1based}) reads past COMMON /THICK/ ({} elements; lbalsw.f:1016-1017)",
                state.lthick.len()
            ),
        })
    }
}

/// Output byte buffers written by `PRIBAL` and `PRIMAG` (`lbalsw.f`).
pub struct BalOutputs<'a> {
    /// Unit `4` (`<runname>.res`).
    pub res: &'a mut Vec<u8>,
    /// Unit `40` (`hapint.tst`, overwritten on every `PRIBAL` call).
    pub hapint: &'a mut Vec<u8>,
    /// Unit `76` (`<runname>.balance`).
    pub balance: &'a mut Vec<u8>,
    /// Unit `81` (`<runname>.swd`).
    pub swd: &'a mut Vec<u8>,
}

/// Port of `SUBROUTINE LOSSEN` (`stella/strad/lbalsw.f:8-256`).
///
/// # Errors
/// Returns [`StellaError`] from `volen` if zone indexing is invalid.
pub fn lossen(state: &mut StradState) -> Result<(), StellaError> {
    let nzon = state.nzon as usize;
    let ncnd = state.ncnd as usize;
    let krad = state.krad as usize;
    let nfrus = state.nfrus as usize;

    let mut elvol = 0.0_f64;
    for i in 1..=nzon {
        state.eos.pl = state.rho[i - 1];
        state.eos.tp = state.ty[i - 1];
        volen(state, i as i32)?;
        let eng_nuc = if state.nreg[i - 1] == 1 {
            let ycarb = 1.0 / state.y[(NVARS - 1) * nzon + i - 1];
            burnc();
            state.qnuc * state.ydot * ycarb * ycarb
        } else {
            0.0
        };
        state.eos.eng += eng_nuc;
        elvol += state.eos.eng * state.dm[i - 1];
    }
    state.elvol = state.ck2 * elvol;

    let mut flum = 0.0_f64;
    for l in 1..=nfrus {
        let idx = NVARS * nzon + (nzon - ncnd) * l - 1 + krad;
        flum += state.y[idx - 1] * state.weight[l - 1];
    }
    flum = (state.clumf * 1.0e-50) * flum * pow2(state.ry[nzon - 2]);
    state.elsurf = flum / (state.uepri / (state.utime * state.crap));
    state.eltot = state.elvol - state.elsurf;
    Ok(())
}

/// Port of `SUBROUTINE PRIBAL(IPOUT)` (`stella/strad/lbalsw.f:259-1287`).
///
/// # Errors
/// Returns [`StellaError`] from `ursos`, `happa`, `oparon_opacit`, or `volen`.
#[allow(clippy::too_many_lines)]
pub fn pribal(
    state: &mut StradState,
    ipout: i32,
    out: &mut BalOutputs<'_>,
) -> Result<(), StellaError> {
    let nzon = state.nzon as usize;
    let ncnd = state.ncnd as usize;
    let krad = state.krad as usize;
    let nfrus = state.nfrus as usize;
    let fullgp = ipout == 0;
    let fullp = ipout <= 0;
    let lpout = ipout.abs().max(1);

    let _ = writeln!(out.res, "%H:");
    let _ = writeln!(
        out.res,
        "   NSTEP   KFLAG  JSTART  NQUSED    NFUN    NJAC       N   NFrus    Ncnd   NITER   NFAIL   NZMOD"
    );
    for v in [
        state.nstep,
        state.kflag,
        state.jstart,
        state.nqused,
        state.nfun,
        state.njac,
        state.n_eq,
        state.nfrus,
        state.ncnd,
        state.niter,
        state.nfail,
        state.nzm,
    ] {
        let _ = write!(out.res, "{}", fmt_i(v, 8));
    }
    let _ = writeln!(out.res);
    let _ = writeln!(
        out.res,
        "  OBS.TIME={} D   PROPER T={} S  STEP USED={}  STEP TRIED={} S",
        fmt_f(
            (state.tout - state.tretard) * (state.utime * state.crap)
                / 86_400.0,
            15,
            5,
            0
        ),
        fmt_e(state.tout * (state.utime * state.crap), 15, 8, 1),
        fmt_e(state.hused * (state.utime * state.crap), 11, 5, 1),
        fmt_e(state.h * (state.utime * state.crap), 11, 5, 1),
    );
    if state.conv {
        let _ = writeln!(
            out.res,
            " ZON     AM/SOL      R{}          V{}          T{}     LG D{} LG P{} NREG   ENGNUC    XCARB     UCONV     ENTROP   FLCONV   ZON",
            fmt_f(crate::constants::ULGR, 3, 0, 0),
            fmt_f(crate::constants::ULGR - 6.0, 3, 0, 0),
            fmt_f(log10(UTP), 3, 0, 0),
            fmt_f(log10(URHO), 3, 0, 0),
            fmt_f(state.ulgp - log10(state.up), 3, 0, 0),
        );
    } else {
        let _ = writeln!(
            out.res,
            " ZON   AM/SOL      R{}      V{}     T{}    Trad5 lgD{} lgP{}  lgQv  lgQRT      XHI      ENG        LUM     CAPPA   ZON    n_bar     n_e          Fe        II        III",
            fmt_f(crate::constants::ULGR, 3, 0, 0),
            fmt_f(crate::constants::ULGR - 6.0, 3, 0, 0),
            fmt_f(log10(UTP), 3, 0, 0),
            fmt_f(log10(URHO), 3, 0, 0),
            fmt_f(state.ulgp - log10(state.up), 3, 0, 0),
        );
    }

    let mut kprint = lpout;
    state.eos.kentr = 1;
    let mut eterm = 0.0_f64;
    let mut ekin = 0.0_f64;
    let mut egrav = 0.0_f64;
    let mut evir = 0.0_f64;
    let mut visvir = 0.0_f64;
    let mut acvir = 0.0_f64;
    let mut eradd = 0.0_f64;
    let (rncnd2, rncnd) = if ncnd > 1 {
        (
            state.ry[ncnd.min(MZON - 1)],
            state.ry[(ncnd - 1).min(MZON - 2)],
        )
    } else {
        (0.0, 0.0)
    };

    // Photosphere search (`lbalsw.f:554-597`).
    let mut km = nzon;
    state.tau[km - 1] = 0.0;
    let mut irph = 0usize;
    let lubv_b = state.lubv_b as usize;
    let lubv_u = state.lubv_u as usize;
    let lubv_v = state.lubv_v as usize;
    let lubv_r = state.lubv_r as usize;
    let lubv_i = state.lubv_i as usize;
    loop {
        state.eos.pl = state.rho[km - 1];
        state.eos.tp = state.ty[km - 1];
        for ii in 1..=NATOM {
            state.eos.yat[ii - 1] = state.yabun[StradState::yabun_idx(ii, km)];
        }
        state.eos.rad_p = km <= ncnd;
        ursos(&mut state.eos)?;
        state.chem0[km - 1] = state.eos.chem;
        state.kmhap = km as i32;
        happa(state)?;
        oparon_opacit(state)?;
        state.press[km - 1] = state.eos.p;
        state.wrk[km - 1] = state.eos.xion[0][0] as f32;
        state.wrk[MZON + km - 1] = state.eos.egas as f32;
        state.wrkx[km - 1] = state.eos.cappa;
        for l in 1..=nfrus {
            state.work[(km - 1) + (MZON + 2) * (l - 1)] =
                state.happal[l - 1] as f32;
        }
        if km > 1 {
            state.tau[km - 2] = state.tau[km - 1]
                + (state.ry[km - 1] - state.ry[km - 2])
                    * state.happal[lubv_b - 1]
                    * state.eos.pl;
        }
        if state.tau[km - 1] >= 0.64 && irph == 0 {
            irph = km;
        }
        km -= 1;
        if km == 0 || state.tau[km] >= 0.64 {
            break;
        }
    }
    irph = irph.min(nzon - 2);
    state.jph = irph as i32;
    if ncnd > 0 {
        let denom = state.tau[irph - 1] - state.tau[irph];
        let frac = (0.64 - state.tau[irph]) / denom;
        state.rph = (state.ry[irph]
            + (state.ry[irph - 1] - state.ry[irph]) * frac)
            .max(state.ry[0]);
        state.vph =
            state.uy[irph] + (state.uy[irph - 1] - state.uy[irph]) * frac;
        // Persisted under `-fno-automatic`: left untouched when `Ncnd == 0` (`lbalsw.f:603,608-621`, `#2183`, `#1759`).
        state.pribal_xph = state.yabun[StradState::yabun_idx(1, irph + 1)]
            + (state.yabun[StradState::yabun_idx(1, irph)]
                - state.yabun[StradState::yabun_idx(1, irph + 1)])
                * frac;
        let tph4 = pow4(state.ty[irph + 1])
            + (pow4(state.ty[irph]) - pow4(state.ty[irph + 1]))
                / (0.5 * (state.tau[irph - 1] - state.tau[irph + 1]))
                * (0.64 - 0.5 * (state.tau[irph] + state.tau[irph + 1]));
        state.tph = pow(tph4.abs(), 0.25);
    } else {
        state.tph = state.ty[0];
        state.rph = (state.elsurf.abs()
            / (pow4(state.tph) * CSIGM * pow4(UTP) * pow3(state.utime)
                / (URHO * pow3(state.ur))))
        .sqrt();
        let mut i = 1usize;
        while i < nzon - 1 && state.ry[i] < state.rph {
            i += 1;
        }
        state.vph = state.uy[i]
            + (state.uy[i - 1] - state.uy[i]) / (state.ry[i - 1] - state.ry[i])
                * (state.rph - state.ry[i]);
    }
    state.tph *= UTP;
    state.teff = state.tph;
    ubv(state);
    state.tph /= UTP;

    // `hapint.tst` (`lbalsw.f:628-677`, overwrites unit 40 on every call!).
    out.hapint.clear();
    let _ = writeln!(
        out.hapint,
        " nstep={}    tday={}",
        fmt_list_i32(state.nstep),
        fmt_list_f64(state.tout * state.utime / 86_400.0),
    );
    state.tau_u[nzon - 1] = 0.0;
    state.tau_b[nzon - 1] = 0.0;
    state.tau_v[nzon - 1] = 0.0;
    state.tau_r[nzon - 1] = 0.0;
    state.tau_i[nzon - 1] = 0.0;
    state.tau[nzon - 1] = 0.0;
    for km in (1..=nzon).rev() {
        state.eos.pl = state.rho[km - 1];
        state.eos.tp = state.ty[km - 1];
        for ii in 1..=NATOM {
            state.eos.yat[ii - 1] = state.yabun[StradState::yabun_idx(ii, km)];
        }
        state.eos.rad_p = false;
        ursos(&mut state.eos)?;
        state.chem0[km - 1] = state.eos.chem;
        state.kmhap = km as i32;
        happa(state)?;

        let _ = write!(
            out.hapint,
            " {}{}{}",
            fmt_i(km as i32, 4),
            fmt_e(state.eos.pl * URHO, 10, 2, 1),
            fmt_e(state.eos.tp * UTP, 10, 2, 1),
        );
        for ll in 1..=nfrus {
            let v =
                log10((state.hapabs[ll - 1] / (state.ur * URHO)).max(1.0e-50));
            let _ = write!(out.hapint, "{}", fmt_f(v, 6, 2, 0));
            if ll % 20 == 0 && ll < nfrus {
                let _ = writeln!(out.hapint);
            }
        }
        let _ = writeln!(out.hapint);
        if state.scat {
            let _ = write!(out.hapint, " scat                    ");
            for ll in 1..=nfrus {
                let v = log10(
                    ((state.happal[ll - 1] - state.hapabs[ll - 1])
                        / (state.ur * URHO))
                        .max(1.0e-50),
                );
                let _ = write!(out.hapint, "{}", fmt_f(v, 6, 2, 0));
                if ll % 20 == 0 && ll < nfrus {
                    let _ = writeln!(out.hapint);
                }
            }
            let _ = writeln!(out.hapint);
        }

        oparon_opacit(state)?;
        state.press[km - 1] = state.eos.p;
        state.wrk[km - 1] = state.eos.xion[0][0] as f32;
        state.wrk[MZON + km - 1] = state.eos.egas as f32;
        state.wrkx[km - 1] = state.eos.cappa;
        for l in 1..=nfrus {
            state.work[(km - 1) + (MZON + 2) * (l - 1)] =
                state.happal[l - 1] as f32;
        }
        if km > 1 {
            let dr = (state.ry[km - 1] - state.ry[km - 2]) * state.eos.pl;
            state.tau[km - 2] =
                state.tau[km - 1] + dr * state.happal[lubv_b - 1];
            state.tau_u[km - 2] =
                state.tau_u[km - 1] + dr * state.happal[lubv_u - 1];
            state.tau_b[km - 2] =
                state.tau_b[km - 1] + dr * state.happal[lubv_b - 1];
            state.tau_v[km - 2] =
                state.tau_v[km - 1] + dr * state.happal[lubv_v - 1];
            state.tau_r[km - 2] =
                state.tau_r[km - 1] + dr * state.happal[lubv_r - 1];
            state.tau_i[km - 2] =
                state.tau_i[km - 1] + dr * state.happal[lubv_i - 1];
        }
    }

    // Pressure/opacity for `Km <= Ncnd` and `UUarr`/`QRTarr` (`lbalsw.f:684-735`).
    let mut prce = 0.0_f64;
    let mut pcnd2 = 0.0_f64;
    let mut tpcnd2 = 0.0_f64;
    for km in 1..=nzon {
        state.workx[km - 1] = f64::from(km as f32);
        let (u0, r0) = if km > 1 {
            (state.uy[km - 2], state.ry[km - 2])
        } else {
            (0.0, state.rce)
        };
        state.uu_arr[km - 1] =
            state.uy[km - 1] - u0 * pow2(r0 / state.ry[km - 1]);
        if km <= ncnd {
            state.eos.rad_p = true;
            state.eos.pl = state.rho[km - 1];
            state.eos.tp = state.ty[km - 1];
            for ii in 1..=NATOM {
                state.eos.yat[ii - 1] =
                    state.yabun[StradState::yabun_idx(ii, km)];
            }
            ursos(&mut state.eos)?;
            state.kmhap = km as i32;
            oparon_opacit(state)?;
            state.press[km - 1] = state.eos.p;
            state.wrk[km - 1] = state.eos.xion[0][0] as f32;
            state.wrk[MZON + km - 1] = state.eos.egas as f32;
            state.wrkx[km - 1] = state.eos.cappa;
        }
        state.qrt_arr[km - 1] = state.rtphi[km]
            * (-(state.uu_arr[km - 1] - state.eps_uq).min(0.0))
            / pow(state.ry[km - 1] - r0, state.nrt);
        if km == 1 {
            prce = state.eos.p * state.upi;
        }
        if km == ncnd + 1 {
            pcnd2 = state.eos.p * state.upi;
            tpcnd2 = state.eos.tp;
        }
    }

    // Energy balances and shock-wave detail (`lbalsw.f:736-997`).
    let mut cap2 = state.wrkx[0];
    let mut qrce = 0.0_f64;
    for km in 1..=nzon {
        let dm2 = if km < nzon { state.dm[km] } else { state.dmout };
        let rx = (state.dm[km - 1] + dm2) * 0.5;
        let u0 = if km > 1 { state.uy[km - 2] } else { 0.0 };
        let (pq2, u2) = if km < nzon {
            let p2 = state.press[km] * state.upi
                + state.aq
                    * state.rho[km]
                    * state.uu_arr[km]
                    * (-state.uu_arr[km].min(0.0));
            (p2, state.uy[km])
        } else {
            (0.0, 0.0)
        };
        let q1 = state.aq
            * state.rho[km - 1]
            * state.uu_arr[km - 1]
            * state.uu_arr[km - 1].min(0.0);
        if km == 1 {
            qrce = q1;
        }
        let pq1 = state.press[km - 1] * state.upi + q1;
        state.eos.pl = state.rho[km - 1];
        state.eos.tp = state.ty[km - 1];
        volen(state, km as i32)?;
        let rsodm = pow2(state.ry[km - 1]) / rx;
        let mut accel = rsodm * (pq1 - pq2)
            - state.am[km - 1] / pow2(state.ry[km - 1])
            + (state.qrt_arr[km - 1] * u0
                - state.qrt_arr[(km + 1).min(nzon) - 1] * u2)
                / rx;
        if km == ncnd {
            accel -= rsodm * RADC3 * state.upi * pow4(tpcnd2);
        }
        state.qrt_arr[km - 1] *= state.uy[km - 1];

        let tp1 = state.ty[km - 1];
        let cap1 = cap2;
        let tp2 = if km < nzon {
            cap2 = state.wrkx[km];
            state.ty[km]
        } else {
            0.0
        };
        let t1_4 = pow4(state.ry[km - 1] * tp1);
        let t2_4 = pow4(state.ry[km - 1] * tp2);
        let tp1_4 = pow4(tp1);
        let tp2_4 = pow4(tp2);
        let fllf1 = (t1_4 - t2_4) * tp1_4
            / (cap1 * (state.dm[km - 1] + dm2) * (tp1_4 + tp2_4));
        let flrt1 = (t1_4 - t2_4) * tp2_4
            / (cap2 * (state.dm[km - 1] + dm2) * (tp1_4 + tp2_4));
        state.flux[km - 1] = fllf1 + flrt1;

        let (flum, accrad, erad, tprad) = if km <= ncnd {
            (state.clum * state.flux[km - 1], 0.0, 0.0, 0.0)
        } else {
            let mut fl = 0.0_f64;
            let mut ar = 0.0_f64;
            let mut sumj = 0.0_f64;
            for l in 1..=nfrus {
                let w_km_l =
                    f64::from(state.work[(km - 1) + (MZON + 2) * (l - 1)]);
                let fj_idx = NVARS * nzon + (nzon - ncnd) * (l - 1) - ncnd + km;
                sumj += state.yout[fj_idx - 1] * state.weight[l - 1];
                if km < nzon {
                    let fh_idx = fj_idx + krad;
                    let w_k1_l =
                        f64::from(state.work[km + (MZON + 2) * (l - 1)]);
                    let tp_4 = pow4(state.eos.tp);
                    let tk1_4 = pow4(state.ty[km]);
                    let haphl = (tp_4 + tk1_4)
                        / (tk1_4 * state.uplim
                            / (w_k1_l + state.haplim * w_km_l)
                            + tp_4 / w_km_l);
                    let fh_val = state.yout[fh_idx - 1];
                    fl += fh_val * state.weight[l - 1];
                    ar += fh_val * state.weight[l - 1] * haphl;
                } else {
                    let fh_idx = fj_idx;
                    let fh_val = state.yout[fh_idx - 1];
                    fl += fh_val * state.weight[l - 1] * state.hedd[l - 1];
                    ar += fh_val
                        * state.weight[l - 1]
                        * w_km_l
                        * state.hedd[l - 1];
                }
            }
            // gfortran constant-folds `15.D0/PI**4` to `3FC3B5EF8356C19D` (`lbalsw.f`).
            sumj *= 15.0 / (((PI * PI) * PI) * PI);
            let mut tp_r = sumj.abs().sqrt().sqrt();
            tp_r = tp_r.copysign(sumj);
            let er = crate::constants::RADC * sumj / state.rho[km - 1];
            (
                state.clumf * fl * pow2(state.ry[km - 1]),
                state.cimp * ar,
                er,
                tp_r,
            )
        };
        state.acc[km - 1] = accel + accrad;
        state.arr_lum[km - 1] = flum;
        ekin += rx * pow2(state.uy[km - 1]);
        egrav -= rx * state.am[km - 1] / state.ry[km - 1];
        eterm +=
            f64::from(state.wrk[MZON + km - 1]) * state.dm[km - 1] * state.uei;
        eradd += erad * state.dm[km - 1] * state.uei;
        acvir += state.ry[km - 1] * (accel - accrad) * rx;
        if km != 1 && km != ncnd + 1 {
            evir += state.press[km - 1]
                * state.upi
                * (state.dm[km - 1] / state.rho[km - 1]);
        }
        if km != 1 {
            visvir += q1 * (state.dm[km - 1] / state.rho[km - 1]);
        }
        if km <= 20 || (ncnd >= 10 && km >= ncnd - 10) {
            kprint = lpout;
        }
        if fullgp || fullp {
            if kprint == lpout && !state.conv {
                let pllog = log10(state.rho[km - 1].max(1.0e-50));
                let plog = log10(state.press[km - 1].max(1.0e-50));
                let qvlog = log10((q1 * state.up).max(1.0e-50));
                let qrtlg =
                    log10((state.qrt_arr[km - 1] * state.up).max(1.0e-50));
                let mut ampr = state.am[km - 1] * state.um;
                if ampr < 1.01 * (state.amini * state.um) && km > 1 {
                    ampr -= state.amini * state.um;
                }
                state.eos.pl = state.rho[km - 1];
                state.eos.tp = state.ty[km - 1];
                for ii in 1..=NATOM {
                    state.eos.yat[ii - 1] =
                        state.yabun[StradState::yabun_idx(ii, km)];
                }
                state.eos.rad_p = false;
                ursos(&mut state.eos)?;
                state.chem0[km - 1] = state.eos.chem;
                let barionn = state.rho[km - 1] * URHO * AVOGAR;
                let fe_idx = 13; // atom 14 (Fe)
                let xion = |stage: usize, atom_1b: usize| {
                    state.eos.xion[atom_1b - 1][stage]
                };
                if ampr > 0.99 * (state.amout * state.um) && km > nzon / 3 {
                    let mut ampr_ext = state.dmout;
                    for ikm in km..=nzon {
                        ampr_ext += state.dm[ikm - 1];
                    }
                    ampr_ext *= state.um;
                    let _ = writeln!(
                        out.res,
                        " {}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}",
                        fmt_i(km as i32, 3),
                        fmt_e(-ampr_ext, 9, 2, 1),
                        fmt_f(state.ry[km - 1].min(999.99), 12, 7, 0),
                        fmt_f(
                            (state.uy[km - 1] * 1.0e6
                                / (state.utime * state.crap))
                                .min(99.9999),
                            8,
                            4,
                            0
                        ),
                        fmt_f(state.ty[km - 1], 10, 3, 0),
                        fmt_f(tprad, 8, 3, 0),
                        fmt_f(pllog, 7, 2, 0),
                        fmt_f(plog, 7, 2, 0),
                        fmt_f(qvlog, 7, 2, 0),
                        fmt_f(qrtlg, 7, 2, 0),
                        fmt_e(f64::from(state.wrk[km - 1]), 10, 2, 1),
                        fmt_e(state.eos.eng, 10, 2, 1),
                        fmt_e(flum, 10, 2, 1),
                        fmt_e(state.wrkx[km - 1], 10, 2, 1),
                        fmt_i(km as i32, 5),
                        fmt_e(barionn, 10, 2, 1),
                        fmt_e(state.eos.xe * barionn, 10, 2, 1),
                        fmt_e(state.eos.yat[fe_idx] * barionn, 10, 2, 1),
                        fmt_e(xion(1, 14), 10, 2, 1),
                        fmt_e(xion(2, 14), 10, 2, 1),
                    );
                } else {
                    let _ = writeln!(
                        out.res,
                        " {}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}",
                        fmt_i(km as i32, 3),
                        fmt_f(ampr, 9, 5, 0),
                        fmt_f(state.ry[km - 1].min(999.99), 12, 7, 0),
                        fmt_f(
                            (state.uy[km - 1] * 1.0e6
                                / (state.utime * state.crap))
                                .min(99.99),
                            8,
                            4,
                            0
                        ),
                        fmt_f(state.ty[km - 1], 10, 3, 0),
                        fmt_f(tprad, 8, 3, 0),
                        fmt_f(pllog, 7, 2, 0),
                        fmt_f(plog, 7, 2, 0),
                        fmt_f(qvlog, 7, 2, 0),
                        fmt_f(qrtlg, 7, 2, 0),
                        fmt_e(f64::from(state.wrk[km - 1]), 10, 2, 1),
                        fmt_e(state.eos.eng, 10, 2, 1),
                        fmt_e(flum, 10, 2, 1),
                        fmt_e(state.wrkx[km - 1], 10, 2, 1),
                        fmt_i(km as i32, 5),
                        fmt_e(barionn, 10, 2, 1),
                        fmt_e(state.eos.xe * barionn, 10, 2, 1),
                        fmt_e(state.eos.yat[fe_idx] * barionn, 10, 2, 1),
                        fmt_e(xion(1, 14), 10, 2, 1),
                        fmt_e(xion(2, 14), 10, 2, 1),
                    );
                }
                kprint = 0;
            }
        } else {
            // Shock wave details in unit 81 (`<runname>.swd`, `lbalsw.f:960-987`).
            let pllog = log10(state.rho[km - 1].max(1.0e-50));
            let plog = log10(state.press[km - 1].max(1.0e-50));
            let qvlog = log10((q1 * state.up).max(1.0e-50));
            let mut ampr = state.dmout;
            for ikm in km..=nzon {
                ampr += state.dm[ikm - 1];
            }
            ampr *= state.um;
            if km == 1 || km == nzon {
                let _ = write!(
                    out.swd,
                    " {}",
                    fmt_f(
                        (state.tout - state.tretard)
                            * (state.utime * state.crap)
                            / 86_400.0,
                        10,
                        6,
                        0
                    )
                );
            } else {
                let _ = write!(out.swd, "          {}", fmt_i(0, 1));
            }
            let _ = writeln!(
                out.swd,
                "{}{}{}{}{}{}{}{}{}{}{}{}",
                fmt_i(km as i32, 5),
                fmt_f(log10(ampr), 12, 6, 0),
                fmt_f(log10(state.ur * state.ry[km - 1]), 14, 7, 0),
                fmt_f(
                    state.uy[km - 1] * 1.0e6 / (state.utime * state.crap),
                    9,
                    4,
                    0
                ),
                fmt_f(log10((UTP * state.ty[km - 1]).max(1.0)), 9, 3, 0),
                fmt_f(log10((UTP * tprad).max(1.0)), 9, 3, 0),
                fmt_f(pllog, 9, 3, 0),
                fmt_f(plog, 9, 3, 0),
                fmt_f(qvlog, 9, 3, 0),
                fmt_f(log10(state.eos.eng.max(1.0e-50)), 9, 3, 0),
                fmt_e(flum * 1.0e-40, 11, 3, 1),
                fmt_e(state.wrkx[km - 1], 11, 3, 1),
            );
        }
        if fullgp {
            state.work[km - 1] = log10(state.ty[km - 1]) as f32;
            state.work[(km - 1) + (MZON + 2)] = log10(state.rho[km - 1]) as f32;
            state.work[(km - 1) + 2 * (MZON + 2)] =
                log10(state.press[km - 1]) as f32;
        }
        kprint += 1;
    }

    state.eos.kentr = 0;
    ekin *= 0.5;
    evir = 3.0 * evir + prce * pow3(state.ry[0])
        - (pcnd2 + RADC3 * state.upi * pow4(tpcnd2)) * pow3(rncnd)
        + pcnd2 * pow3(rncnd2);
    visvir = 3.0 * visvir + qrce * pow3(state.ry[0]);
    let etot = eterm + eradd + egrav + ekin;
    if state.nstep == 0 {
        state.etot0 = etot;
    }
    let baleng = etot - state.elost - state.etot0;
    let balvir = evir + visvir + egrav - acvir;

    // `%B:` optical-thickness map (`lbalsw.f:1013-1024`, ruling A1 / `#2178`).
    let _ = writeln!(out.res, "%B:");
    let _ = writeln!(
        out.res,
        "            10        20        30        40        50        60        70"
    );
    for km in 1..=nzon {
        let mut symb = [b'o'; 75];
        for lfr in 1..=75 {
            // `km=1..399, lfr=41..75` stays inside `COMMON /THICK/` and reads
            // `LTHICK(lfr - 40, km + 1)`. For `km=400, lfr=41..75`, the checked
            // helper returns `UpstreamOutOfBounds` (`#2178`), mapped here to
            // the fixed placeholder `'o'` (masked in `tests/xstella6.rs`).
            if matches!(lthick_for_print_checked(state, lfr, km), Ok(true)) {
                symb[lfr - 1] = b'*';
            }
        }
        let _ = writeln!(
            out.res,
            "{} {}",
            fmt_i(km as i32, 3),
            std::str::from_utf8(&symb).expect("ascii"),
        );
    }
    for (idx, chunk) in state.nthick.chunks(10).enumerate() {
        if idx == 0 {
            let _ = write!(out.res, "NTHICK: ");
        }
        for &v in chunk {
            let _ = write!(out.res, "{}", fmt_i(v, 6));
        }
        let _ = writeln!(out.res);
    }

    let write_tau_map = |buf: &mut Vec<u8>, label: &str, arr: &[f64]| {
        let _ = writeln!(buf, "{label}");
        let mut col = 0usize;
        for k in ((ncnd + 1)..=nzon).rev() {
            let _ = write!(
                buf,
                " {}->{}",
                fmt_i(k as i32, 3),
                fmt_e(arr[k - 1], 9, 2, 1)
            );
            col += 1;
            if col == 8 {
                let _ = writeln!(buf);
                col = 0;
            }
        }
        if col != 0 {
            let _ = writeln!(buf);
        }
    };
    write_tau_map(out.res, "  K/    tau: LubvB", &state.tau);
    write_tau_map(out.res, "  K/    tauU:", &state.tau_u);
    write_tau_map(out.res, "  K/    tauB:", &state.tau_b);
    write_tau_map(out.res, "  K/    tauV:", &state.tau_v);
    write_tau_map(out.res, "  K/    tauR:", &state.tau_r);
    write_tau_map(out.res, "  K/    tauI:", &state.tau_i);

    let u_pow = state.uepri / (state.utime * state.crap);
    let _ = writeln!(
        out.res,
        " EFFECTIVE TEMPERATURE(KELVINS) & LOG10 ={}{}",
        fmt_e(state.teff, 15, 5, 1),
        fmt_e(log10(state.teff), 15, 5, 1),
    );
    let _ = writeln!(
        out.res,
        " VOLUME GAINS POWER (1E+50 ERG/S) ={}",
        fmt_e(state.elvol * u_pow, 15, 5, 1),
    );
    let _ = writeln!(
        out.res,
        " SURFACE LUMINOSITY (1E+50 ERG/S) ={}",
        fmt_e(state.elsurf * u_pow, 15, 5, 1),
    );
    let _ = writeln!(
        out.res,
        " TOTAL  GAINS POWER (1E+50 ERG/S) ={}",
        fmt_e(state.eltot * u_pow, 15, 5, 1),
    );
    let _ = writeln!(
        out.res,
        " RADIAT.  ENERGY  (1E+50 ERG) ={}           TOTAL    ENERGY  (1E+50 ERG) ={}",
        fmt_e(eradd * state.uepri, 15, 5, 1),
        fmt_e(etot * state.uepri, 15, 5, 1),
    );
    let _ = writeln!(
        out.res,
        " KINETIC  ENERGY  (1E+50 ERG) ={}           GAINED   ENERGY  (1E+50 ERG) ={}",
        fmt_e(ekin * state.uepri, 15, 5, 1),
        fmt_e(state.elost * state.uepri, 15, 5, 1),
    );
    let _ = writeln!(
        out.res,
        " GRAVIT.  ENERGY  (1E+50 ERG) ={}           VISCOUS  VIRIAL  (1E+50 ERG) ={}",
        fmt_e(egrav * state.uepri, 15, 5, 1),
        fmt_e(visvir * state.uepri, 15, 5, 1),
    );
    let _ = writeln!(
        out.res,
        " VIRIAL   ENERGY  (1E+50 ERG) ={}           VIRIAL  BALANCE  (1E+50 ERG) ={}",
        fmt_e(evir * state.uepri, 15, 5, 1),
        fmt_e(balvir * state.uepri, 15, 5, 1),
    );
    let _ = writeln!(
        out.res,
        " THERMAL  ENERGY  (1E+50 ERG) ={}           TOTAL   BALANCE  (1E+50 ERG) ={}",
        fmt_e(eterm * state.uepri, 15, 5, 1),
        fmt_e(baleng * state.uepri, 15, 5, 1),
    );
    let _ = writeln!(
        out.balance,
        "ENERGY BALANCE AT OBS. TIME ={}  DAYS : {}",
        fmt_f(
            (state.tout - state.tretard) * (state.utime * state.crap)
                / 86_400.0
                / 10.0,
            15,
            5,
            1
        ),
        fmt_e(baleng * state.uepri / (etot * state.uepri), 15, 5, 1),
    );
    let _ =
        writeln!(out.res, " <======== PARAMETERS OF PHOTOSPHERE ========> ");
    let _ = writeln!(
        out.res,
        "   OB.T(D)         TEFF(10**3) RPH         VPH         Xph     HUSED     MBOL      -U-       -B-       -V-       -U-B-     -B-V-"
    );
    let _ = writeln!(
        out.res,
        " {} E{}{}{}{}{}{}{}{}{}{}{}",
        fmt_g(
            (state.tout - state.tretard) * (state.utime * state.crap) / 8.64e4,
            12,
            5,
            1
        ),
        fmt_f(state.teff * 1.0e-3, 9, 3, 0),
        fmt_f(state.rph, 12, 3, 0),
        fmt_f(state.vph * 1.0e6 / (state.utime * state.crap), 12, 3, 0),
        fmt_f(state.pribal_xph, 12, 3, 0),
        fmt_e(state.hused * state.utime * state.crap, 10, 2, 1),
        fmt_f(state.mbol, 10, 3, 0),
        fmt_f(state.mu, 10, 3, 0),
        fmt_f(state.mb, 10, 3, 0),
        fmt_f(state.mv, 10, 3, 0),
        fmt_f(state.mu - state.mb, 10, 3, 0),
        fmt_f(state.mb - state.mv, 10, 3, 0),
    );
    if fullgp {
        return Err(StellaError::Unsupported(
            "PRIBAL fullgp (IPOUT==0) branch is outside S1c-3 xstella6_mesa scope (#2197)"
                .to_string(),
        ));
    }
    Ok(())
}

/// Port of `SUBROUTINE PRIMAG` (`stella/strad/lbalsw.f:1289-1777`).
///
/// # Errors
/// Returns [`StellaError`] from `ursos`, `happa`, or `ubvnew`.
#[allow(clippy::too_many_lines)]
pub fn primag(
    state: &mut StradState,
    unit4_res: &mut Vec<u8>,
) -> Result<(), StellaError> {
    let nzon = state.nzon as usize;
    let ncnd = state.ncnd as usize;
    let krad = state.krad as usize;
    let nfrus = state.nfrus as usize;

    let mut ryp = vec![0.0_f64; nzon];
    let mut uyp = vec![0.0_f64; nzon];
    let mut typ = vec![0.0_f64; nzon];
    let mut rhop = vec![0.0_f64; nzon];
    for k in 0..nzon {
        ryp[k] = state.y[k];
        uyp[k] = state.y[nzon + k];
        typ[k] = state.y[2 * nzon + k];
    }
    rhop[0] = 3.0 * state.dm[0] / (pow3(ryp[0]) - pow3(state.rce));
    for i in 1..nzon {
        rhop[i] = 3.0 * state.dm[i] / (pow3(ryp[i]) - pow3(ryp[i - 1]));
    }

    let lubv_b = state.lubv_b as usize;
    let mut i = nzon;
    state.tau[i - 1] = 0.0;
    let mut tau_tp = 0.0_f64;
    let mut irph = 0usize;
    let mut kmrep = 0usize;
    while (i > 1 && (state.tau[i - 1] < 0.64 || tau_tp < 0.64)) || i > nzon - 5
    {
        state.eos.pl = rhop[i - 1];
        state.eos.tp = typ[i - 1];
        for ii in 1..=NATOM {
            state.eos.yat[ii - 1] = state.yabun[StradState::yabun_idx(ii, i)];
        }
        state.eos.rad_p = false;
        ursos(&mut state.eos)?;
        state.kmhap = i as i32;
        happa(state)?;
        state.tau[i - 2] = state.tau[i - 1]
            + (ryp[i - 1] - ryp[i - 2])
                * state.happal[lubv_b - 1]
                * state.eos.pl;
        i -= 1;
        if state.tau[i - 1] >= 0.1 && kmrep == 0 {
            kmrep = i.max(state.kmnick.max(0) as usize);
        }
        if state.tau[i - 1] >= 0.64 && irph == 0 {
            irph = i;
        }
        tau_tp = 0.5 * (state.tau[i - 1] + state.tau[i]);
    }
    let _ = kmrep;
    irph = irph.max(1);
    state.jph = irph as i32;
    let rphtau = ryp[irph]
        + (ryp[irph - 1] - ryp[irph]) / (state.tau[irph - 1] - state.tau[irph])
            * (0.64 - state.tau[irph]);

    let mut sumh = 0.0_f64;
    for l in 1..=nfrus {
        let fh_idx = NVARS * nzon + (nzon - ncnd) * l - 1 + krad;
        sumh += state.y[fh_idx - 1] * state.weight[l - 1]
            / (state.hedd[l - 1] * (1.0 - state.hedd[l - 1]));
    }
    // gfortran constant-folds `15.D0/PI**4` to `3FC3B5EF8356C19D` (`lbalsw.f`).
    sumh *= 15.0 / (((PI * PI) * PI) * PI);
    let tpho = pow(sumh.abs(), 0.25).max(1.0e-2);
    state.tph = tpho;
    state.rph = (state.elsurf.abs()
        / (pow4(tpho) * CSIGM * pow4(UTP) * pow3(state.utime)
            / (URHO * pow3(state.ur))))
    .sqrt();
    let mut ii = 1usize;
    while ii < nzon - 1 && ryp[ii] < state.rph {
        ii += 1;
    }
    state.vph = uyp[ii]
        + (uyp[ii - 1] - uyp[ii]) / (ryp[ii - 1] - ryp[ii])
            * (state.rph - ryp[ii]);
    let xph = state.yabun[StradState::yabun_idx(1, ii + 1)]
        + (state.yabun[StradState::yabun_idx(1, ii)]
            - state.yabun[StradState::yabun_idx(1, ii + 1)])
            / (ryp[ii - 1] - ryp[ii])
            * (state.rph - ryp[ii]);
    state.teff = state.tph * UTP;

    // Interpolate FH for U, B, V (`lbalsw.f:1641-1679`).
    let interp_fh = |l: usize, wl_ang: f64, clamp_min: bool| -> f64 {
        let fh_l = state.y[NVARS * nzon + (nzon - ncnd) * l - 1 + krad - 1];
        if l < nfrus {
            let fh_l1 =
                state.y[NVARS * nzon + (nzon - ncnd) * (l + 1) - 1 + krad - 1];
            if fh_l1.abs() > 1.0e-100 {
                let (a, b) = if clamp_min {
                    (
                        fh_l1.abs().max(1.0e-100),
                        (fh_l / fh_l1).abs().max(1.0e-100),
                    )
                } else {
                    (fh_l1.abs(), (fh_l / fh_l1).abs())
                };
                return exp(log(a)
                    + log(b)
                        * state.dlognu[l - 1]
                        * log((state.ccl / wl_ang) / state.freqmn[l]));
            }
        }
        fh_l.abs()
    };
    let fhu = interp_fh(state.lubv_u as usize, 3.65e3, false);
    let fhb = interp_fh(state.lubv_b as usize, 4.4e3, false);
    let fhv = interp_fh(state.lubv_v as usize, 5.5e3, true);
    let dist_fac = pow2(ryp[nzon - 2] * state.ur / 3.0857e19);
    state.mu = -2.5
        * (log10(
            (state.cflux * fhu * pow5_sq(state.ccl / 3.65e3) / state.ccl
                * dist_fac)
                .max(1.0e-10),
        ) + 8.37);
    state.mb = -2.5
        * (log10(
            (state.cflux * fhb * pow5_sq(state.ccl / 4.4e3) / state.ccl
                * dist_fac)
                .max(1.0e-10),
        ) + 8.18);
    state.mv = -2.5
        * (log10(
            (state.cflux * fhv * pow5_sq(state.ccl / 5.5e3) / state.ccl
                * dist_fac)
                .max(1.0e-10),
        ) + 8.42);

    let mut obslum = 0.0_f64;
    for l in 1..=nfrus {
        let fh_idx = NVARS * nzon + (nzon - ncnd) * l - 1 + krad;
        let edd_idx = StradState::km_freq_idx(nzon - 1, l);
        obslum += state.y[fh_idx - 1]
            * state.weight[l - 1]
            * (1.0
                + (uyp[nzon - 2] / state.clight) * (1.0 + state.eddj[edd_idx])
                    / state.hedd[l - 1]);
    }
    obslum = (state.clumf * obslum * pow2(ryp[nzon - 2])).max(3.86e31);
    state.mbol = 4.75 - 2.5 * log10(obslum.abs() / 3.86e33);
    let time = (state.t - ryp[nzon - 2] / state.clight)
        * (state.utime * state.crap)
        / 8.64e4;

    state.lsaved += 1;
    let ls = state.lsaved as usize;
    state.nfrused[ls - 1] = state.nfrus + state.dlfr_max;
    let mut hnorm = 0.0_f64;
    let lfr_end = (state.nfrus + state.dlfr_max) as usize;
    for lfr in 1..=lfr_end {
        let fr0 = state.freqob[lfr - 1] * (1.0 - uyp[nzon - 1] / state.clight);
        let fr0log = log(fr0);
        let xnu = (state.zerfr - fr0log) * state.dlognu[0];
        let lfr0 = xnu as i32;
        if lfr0 >= 1 {
            let l = lfr0 as usize;
            let hobsg = if lfr0 < state.nfrus {
                let idx_l1 = NVARS * nzon + (nzon - ncnd) * (l + 1) - 1 + krad;
                let idx_l = NVARS * nzon + (nzon - ncnd) * l - 1 + krad;
                state.ch[lfr - 1]
                    * exp((1.0 - state.wh[lfr - 1])
                        * log(state.y[idx_l1 - 1].max(1.0e-100))
                        + state.wh[lfr - 1]
                            * log(state.y[idx_l - 1].max(1.0e-100)))
            } else {
                let idx_l = NVARS * nzon + (nzon - ncnd) * l - 1 + krad;
                state.ch[lfr - 1] * state.y[idx_l - 1]
            };
            let val = hobsg * pow2(ryp[nzon - 2]);
            state.flsave[StradState::flsave_idx(lfr, ls)] = val;
            hnorm += val * state.weight[lfr - 1];
        } else {
            state.flsave[StradState::flsave_idx(lfr, ls)] =
                state.hobs[lfr - 1] * pow2(ryp[nzon - 2]);
        }
    }
    let obflum = state.clumf * hnorm;
    for l in 1..=nfrus {
        let idx = StradState::flsave_idx(l, ls);
        if obflum > 1.0e-100 {
            state.flsave[idx] = state.flsave[idx] * obslum / obflum;
        } else {
            state.flsave[idx] = FJNOIS;
        }
    }
    state.flsave[StradState::flsave_idx(crate::constants::MFREQ, ls)] = rphtau;

    ubvnew(state)?;
    let step_cad = (state.nout / 10).max(1);
    if state.nstep % step_cad == 0 {
        let _ = writeln!(
            unit4_res,
            " {}{}{}{}{}{}{}{}{}{}{}{}",
            fmt_g(time, 12, 5, 1),
            fmt_f(state.teff * 1.0e-3, 11, 3, 0),
            fmt_f(state.rph, 12, 3, 0),
            fmt_f(state.vph * 1.0e6 / (state.utime * state.crap), 12, 3, 0),
            fmt_f(xph, 12, 3, 0),
            fmt_e(state.hused * state.utime * state.crap, 10, 2, 1),
            fmt_f(state.mbol, 10, 3, 0),
            fmt_f(state.mu, 10, 3, 0),
            fmt_f(state.mb, 10, 3, 0),
            fmt_f(state.mv, 10, 3, 0),
            fmt_f(state.mu - state.mb, 10, 3, 0),
            fmt_f(state.mb - state.mv, 10, 3, 0),
        );
    }

    let base = 8 * (ls - 1);
    state.tcurv[base] = time as f32;
    state.tcurv[base + 1] = (state.teff * 1.0e-3) as f32;
    state.tcurv[base + 2] = state.rph as f32;
    state.tcurv[base + 3] =
        (state.vph * 1.0e6 / (state.utime * state.crap)) as f32;
    state.tcurv[base + 4] = state.mbol as f32;
    state.tcurv[base + 5] = state.mu as f32;
    state.tcurv[base + 6] = state.mb as f32;
    state.tcurv[base + 7] = state.mv as f32;
    state.depos[ls - 1] = state.elvol * state.uepri / state.utime;
    Ok(())
}
