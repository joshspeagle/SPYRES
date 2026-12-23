#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::items_after_statements
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Post-run `tt4strad` header initialization from
//! `stella/strad/begtt.f:1-493` (`#172`).

use spyres_math::glibc::{exp, log, pow};
use spyres_math::pow3;

use crate::begradsep::{
    apply_dat_params, apply_velocity_kick, write_freq_tables, write_run_header,
    StradDatParams,
};
use crate::constants::{
    BOLTZK, CS, CSIGM, H_PLANC, MFREQ, MZON, NATOM, NFREQ, NVARS, PI, ULGR, UTP,
};
use crate::error::StellaError;
use crate::fortran_fmt::fmt_i;
use crate::lbalsw::lossen;
use crate::ronfndec::parse_mesa_xni;
use crate::strad_state::StradState;
use crate::stradio::read_eve_model_bytes;

#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

/// Port of `SUBROUTINE BEGINTT` (`stella/strad/begtt.f:1-493`).
///
/// Mirrors `begradsep::begin` but prints `NRT` with `G15.3` (`begtt.f:358`),
/// does not reload opacity tables, does not extend `WEIGHT` past `NFREQ`,
/// and sets `YENTOT(2) = H * ELTOT` on `NSTEP == 0` (`begtt.f:373`).
///
/// # Errors
/// Returns [`StellaError`] on parse/mode errors or out-of-bounds indices.
#[allow(clippy::too_many_lines)]
pub fn begintt(
    state: &mut StradState,
    dat: &StradDatParams,
    mesa_mod: Option<&[u8]>,
    mesa_xni: &[u8],
    unit4_out: &mut Vec<u8>,
) -> Result<(), StellaError> {
    apply_dat_params(state, dat);

    if state.begrun && state.nstb.abs() == 1 {
        let mod_bytes = mesa_mod.ok_or_else(|| {
            StellaError::Io(
                "begintt requires mesa.mod when BEGRUN=.TRUE.".to_string(),
            )
        })?;
        let rec = read_eve_model_bytes(mod_bytes)?;
        state.t = rec.t;
        state.nstep = rec.nstep;
        state.ktail = rec.ktail;
        state.nzon = rec.nzon;
        state.nqused = rec.nqused;
        state.krad = rec.krad;
        state.ncnd = rec.ncnd;
        state.nfrus = rec.nfrus;
        state.nreg.copy_from_slice(&rec.nreg);
        state.xa = rec.xa;
        state.ya = rec.ya;
        state.eos.xyza = rec.xyza;
        state.eko = rec.eko + dat.ekob;
        state.radbeg = rec.radbeg;
        state.rce = rec.rce;
        state.elost = rec.elost;
        state.ulgcap = rec.ulg_cap;
        state.ulgeps = rec.ulg_eps;
        state.ulgp = rec.ulg_p;
        state.ulgv = rec.ulg_v;
        state.ulge = rec.ulg_e;
        state.uepri = rec.uepri;
        state.utime = rec.utime;
        state.up = rec.up;
        state.upi = rec.upi;
        state.ue = rec.ue;
        state.uei = rec.uei;
        state.ck1 = rec.ck1;
        state.ck2 = rec.ck2;
        state.cfr = rec.cfr;
        state.craold = rec.cra_old;
        state.um = rec.um;
        state.uv = rec.uv;
        state.urm = rec.urm;
        state.dm.copy_from_slice(&rec.dm);
        state.am.copy_from_slice(&rec.am);
        state.dmin = rec.dmin;
        state.amini = rec.amini;
        state.dmout = rec.dmout;
        state.amout = rec.amout;
        for k in 1..=MZON {
            for i in 1..=NATOM {
                state.yabun[StradState::yabun_idx(i, k)] =
                    rec.yabun[k - 1][i - 1];
            }
        }
        state.y[..rec.y.len()].copy_from_slice(&rec.y);
        if state.eko > 0.0 {
            apply_velocity_kick(
                state, dat.ai1, dat.ai2, dat.ai3, dat.us, false,
            );
        }
        state.ncnd = state.nzon;
        state.nfrus = NFREQ as i32;
        state.krad = (state.nzon - state.ncnd) * state.nfrus;
        state.tauold = 0.0;
    }
    // Note: in `xstella6_mesa`, `tt4strad` runs immediately after
    // `stradsep5tt` in the same process, so `state` already holds the final
    // `StradIO('cm', ...)` state (and `begtt.f:224` would reload the saved
    // `.prf` record!). The caller passes `prf_bytes` to `tt4strad`, which
    // loads the last snapshot if desired, matching `strad.1` `NSTA=-4500, NSTB=-1`.

    let nzon = state.nzon as usize;
    let mut z1 = 0.0_f64;
    let mut z2 = 0.0_f64;
    for k in 1..=nzon {
        state.ry[k - 1] = state.y[k - 1];
        state.uy[k - 1] = state.y[nzon + k - 1];
        if state.knadap.abs() == 5 {
            let dm2 = if k < nzon { state.dm[k] } else { state.dmout };
            z1 += state.uy[k - 1] * state.uy[k - 1] * (state.dm[k - 1] + dm2);
            z2 += state.ry[k - 1] * state.ry[k - 1] * (state.dm[k - 1] + dm2);
        }
        state.ty[k - 1] = state.y[2 * nzon + k - 1];
    }
    if state.knadap.abs() == 5 {
        let urout = (z1 / z2).sqrt();
        for k in 1..=nzon {
            state.uy[k - 1] = urout * state.ry[k - 1];
            state.y[nzon + k - 1] = state.uy[k - 1];
        }
    }

    let mut km = 1usize;
    while (state.am[km - 1] - state.amini) * state.um
        <= state.amni * 1.000_000_000_1
        && km < nzon
    {
        km += 1;
    }
    if km >= nzon {
        return Err(StellaError::Parse(format!(
            "Begrad: AMNI in error! km={km}>=nzon={nzon}"
        )));
    }
    state.kmnick = (km as i32) - 1;
    state.amni = (state.am[state.kmnick as usize - 1] - state.amini) * state.um;
    state.xni = state.xmni / state.amni;
    if state.xni >= 1.0 && state.knadap > 0 {
        return Err(StellaError::Parse(format!(
            "Begrad: AMNI too small! XNI={}",
            state.xni
        )));
    }
    if state.knadap > 0 {
        let mut iferrum = 1usize;
        while iferrum <= NATOM && state.azdat.zn[iferrum - 1] != 26 {
            iferrum += 1;
        }
        if iferrum > NATOM {
            return Err(StellaError::Parse(
                "Begrad: Ferrum not found!".to_string(),
            ));
        }
        for km_idx in 1..=state.kmnick as usize {
            state.yabun[StradState::yabun_idx(iferrum, km_idx)] =
                state.xni / state.azdat.az[iferrum - 1];
            let mut sum = 0.0_f64;
            for j in 1..=NATOM {
                if j != iferrum {
                    sum += state.yabun[StradState::yabun_idx(j, km_idx)]
                        * state.azdat.az[j - 1];
                }
            }
            if sum < 1.0e-5 {
                return Err(StellaError::Parse(format!(
                    "Begrad: Sum too small={sum}"
                )));
            }
            for j in 1..=NATOM {
                if j != iferrum {
                    let yi = StradState::yabun_idx(j, km_idx);
                    state.yabun[yi] = state.yabun[yi] * (1.0 - state.xni) / sum;
                }
            }
        }
    } else {
        let xni_vec = parse_mesa_xni(mesa_xni, MZON)?;
        state.xnifor.copy_from_slice(&xni_vec);
        let mut xmni = 0.0_f64;
        for km_idx in 1..=nzon {
            xmni += state.xnifor[km_idx - 1] * state.dm[km_idx - 1] * state.um;
        }
        state.xmni = xmni;
    }

    if state.conv {
        for i in 1..=nzon {
            state.y[i + (NVARS - 2) * nzon - 1] = state.uc[i - 1];
            state.y[i + (NVARS - 1) * nzon - 1] = state.yainv[i - 1];
        }
    }

    state.nstmax = state.nstep.wrapping_add(state.nstmax);
    if state.nstmax % state.mbatch != 0 {
        state.nstmax = (state.nstmax / state.mbatch + 1) * state.mbatch;
        use std::io::Write;
        let _ =
            writeln!(unit4_out, " NSTMAX CHANGED:{}", fmt_i(state.nstmax, 6));
    }

    state.jstart = 0;
    state.ur = pow(10.0, ULGR);
    state.clight = CS * state.utime / state.ur;
    if state.craold != state.crap {
        let ratio = state.craold / state.crap;
        state.t *= ratio;
        state.h *= ratio;
        state.ck1 *= ratio;
        state.ck2 *= ratio;
    }
    state.ufreq = BOLTZK * UTP / (2.0 * PI * H_PLANC);
    let pi4_fold = ((PI * PI) * PI) * PI;
    let utp4_fold = ((UTP * UTP) * UTP) * UTP;
    let utime3 = (state.utime * state.utime) * state.utime;
    // Matches gfortran's constant-folded `(60/PI**4)*CSIGM*UTP**4` (`4328D13EEFC43230`)
    // and `URHO*UR**3` (`476812F9CF7920E3`) (`begtt.f`).
    let urho_ur3 = ((crate::constants::URHO * state.ur) * state.ur) * state.ur;
    let cflux_fold = ((6.0e1 / pi4_fold) * CSIGM) * utp4_fold;
    state.ckrad = cflux_fold * utime3 / urho_ur3;
    state.ccl = CS * 1.0e8 / state.ufreq;
    state.cflux = 60.0 * CSIGM * pow4(UTP / PI);
    state.clum = 32.0 * PI / 3.0
        * (CSIGM * state.ur * pow4(UTP) / crate::constants::URHO);
    state.clumf = 4.0 * PI * state.ur * state.ur * state.cflux;
    // Matches gfortran's constant-folding reuse of `(60/PI**4)*CSIGM*UTP**4`
    // (`4328D13EEFC43230`) inside `CIMP` while `CFLUX` uses `4328D13EEFC4322F`
    // (`begtt.f:325-330`).
    state.cimp = cflux_fold * state.utime * state.utime
        / (CS * state.ur * state.ur * crate::constants::URHO);

    state.eos.as_ = state.acarb;
    state.eos.zs = state.zcarb;
    state.n_eq = state.nzon * NVARS as i32 + 2 * state.krad;
    state.hmin /= state.utime;
    state.hmax /= state.utime;
    state.meth = dat.methn;
    state.haplim = 1.0 / (3.0 * state.fit_tau);
    state.uplim = 1.0 + state.haplim;

    // `begtt.f:358` uses `G15.3` for `NRT` (vs `G10.3` in `begradsep.f:489`).
    write_run_header(state, unit4_out, 15);

    if state.nstep == 0 {
        state.h = 1.0e5 * state.hmin;
        state.holdbl = state.h;
        state.yentot[0] = state.elost;
        state.yentot[1] = state.h * state.eltot;
        for i in 0..=NFREQ {
            state.freq[i] = state.dum_freq[i] / state.ufreq;
        }
        for l in 0..NFREQ {
            state.freqmn[l] = state.dum_freqmn[l] / state.ufreq;
        }
        for l in 1..=NFREQ {
            state.weight[l - 1] =
                (state.freq[l] - state.freq[l - 1]) * pow3(state.freqmn[l - 1]);
            if l < NFREQ {
                state.dlognu[l - 1] =
                    1.0 / log(state.freqmn[l - 1] / state.freqmn[l]);
            } else {
                state.dlognu[l - 1] =
                    1.0 / log(state.freqmn[l - 1] / state.freq[l]);
            }
        }
        state.nfrus = NFREQ as i32;
        for l in 1..=NFREQ {
            state.nthick[l - 1] = state.ncnd;
        }
        for km_idx in (state.ncnd as usize + 1)..=nzon {
            for l in 1..=NFREQ {
                state.lthick[StradState::lthick_idx(l, km_idx)] = false;
            }
        }
    }

    for l in 0..NFREQ {
        state.freqob[l] = state.freqmn[l];
    }
    if MFREQ > NFREQ {
        for l in (NFREQ + 1)..=MFREQ {
            state.freqob[l - 1] = state.freqmn[NFREQ - 1]
                * exp(-((l - NFREQ) as f64) / state.dlognu[0]);
        }
    }
    state.toldg = -1.0;

    write_freq_tables(state, unit4_out);

    state.eos.lst = 2;
    state.eos.kentr = 0;
    state.rho[0] = 3.0 * state.dm[0] / (pow3(state.ry[0]) - pow3(state.rce));
    for i in 2..=nzon {
        state.rho[i - 1] = 3.0 * state.dm[i - 1]
            / (pow3(state.ry[i - 1]) - pow3(state.ry[i - 2]));
    }
    if state.nstep == 0 {
        lossen(state)?;
        state.holdbl = state.h;
        state.yentot[0] = state.elost;
        state.yentot[1] = state.h * state.eltot;
    }
    state.eos.chem = 0.5;
    Ok(())
}
