#![allow(
    clippy::assigning_clones,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::too_many_lines,
    clippy::unused_self
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Main STELLA radiation-hydrodynamics driver from
//! `stella/strad/stradsep5tt.f:1-1302` (`#172`).
//!
//! All 15 output files produced by `xstella6_mesa` are returned in memory;
//! `SYSTEM('mv ...')` and `SYSTEM('rm ...')` shell calls (`stradsep5tt.f:1286-1300`)
//! are omitted. The `'stop'` file control (`stradsep5tt.f:1208-1215`) is
//! supported via [`StellaRunOptions::run_dir`].

use spyres_math::{pow2, pow3};
use std::io::Write;
use std::path::Path;

use spyres_math::glibc::{exp, log, pow};

use crate::begradsep::{
    begin, init_stdata, parse_strad_dat, savem_prf_record, savem_wc_records,
};
use crate::constants::{
    AM_ELEC, BOLTZK, CS, KOMAX, MZON, NATOM, NFREQ, NVARS, NYDIM,
};
use crate::cosetbgh::coset;
use crate::eddi::feau;
use crate::error::StellaError;
use crate::fortran_fmt::{fmt_e, fmt_g, fmt_i, fmt_list_f64, fmt_list_i32};
use crate::gdepos6::gdepos;
use crate::hapsepnc::happa;
use crate::lbalsw::{lossen, pribal, primag, BalOutputs};
use crate::lbol::compute_lbol;
use crate::nag_io::NagState;
use crate::nthnew::nth;
use crate::oparon::opacit as oparon_opacit;
use crate::sahaandd::ursos;
use crate::stiffbgh::{vtstif, StiffLocals};
use crate::strad_state::{black_fn, blackd_fn, StradState, OP_SLICE_LEN};
use crate::tt4strad::tt4strad;
use crate::vtime::vtime;
use crate::words::words;

#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

const NFRMIN: usize = NFREQ / 2;
const NZMIN: usize = MZON * 5 / 6;
const NCNMIN: i32 = 5;
const TREZON: f64 = 3.0e18;
const TRET: f64 = 1.0 / 3.0;

/// Uninitialized `-fno-automatic` `CHARACTER*8 CT001` (`stradsep5tt.f:534,1187,1218,1262,1267`).
const CT001_NULS: [u8; 8] = [0; 8];
/// Uninitialized `-fno-automatic` `CHARACTER*10 D0001` (`stradsep5tt.f:534,1187,1218,1262,1267`).
const D0001_NULS: [u8; 10] = [0; 10];

/// All in-memory inputs required to run `xstella6_mesa` (`stradsep5tt.f`).
#[derive(Debug, Clone)]
pub struct StellaRunInputs<'a> {
    /// Contents of `strad.1`.
    pub strad_1: &'a str,
    /// Contents of `mesa.dat`.
    pub mesa_dat: &'a str,
    /// Contents of `eve2/mesa.mod`.
    pub mesa_mod: &'a [u8],
    /// Contents of `eve2/mesa.xni`.
    pub mesa_xni: &'a [u8],
    /// Contents of `xronfict/mesa.1`..`mesa.6`.
    pub opacity_tables: [&'a [u8]; 6],
    /// Contents of `xronfict/mesa.ab`.
    pub opacity_ab: &'a [u8],
}

/// Optional execution controls for `xstella6_mesa`.
#[derive(Debug, Clone, Default)]
pub struct StellaRunOptions<'a> {
    /// If `Some(n)`, cap the integration loop at `n` steps (for smoke tests).
    pub max_steps: Option<i32>,
    /// Optional run directory checked every 10 steps for a file named `stop`
    /// (`stradsep5tt.f:1208-1215`).
    pub run_dir: Option<&'a Path>,
    /// Whether to run `tt4strad` and `lbol` post-processing (`true` for full runs).
    pub run_postprocess: bool,
}

/// All 15 reference output file buffers produced by `xstella6_mesa`, plus
/// diagnostic stdout lines and step count.
#[derive(Debug, Clone)]
pub struct StellaRunOutputs {
    /// `mesa.res` (unit `4` during integration).
    pub res: Vec<u8>,
    /// `mesa.balance` (unit `76`).
    pub balance: Vec<u8>,
    /// `mesa.swd` (unit `81`).
    pub swd: Vec<u8>,
    /// `hapint.tst` (unit `40`, overwritten on each `PRIBAL` call).
    pub hapint: Vec<u8>,
    /// `mesa.prf` (unit `10`, concatenated unformatted sequential records).
    pub prf: Vec<u8>,
    /// `mesa.crv` (unit `11`, concatenated unformatted sequential records).
    pub crv: Vec<u8>,
    /// `mesa.dep` (unit `22`, concatenated unformatted sequential records).
    pub dep: Vec<u8>,
    /// `mesa.flx` (unit `23`, concatenated unformatted sequential records).
    pub flx: Vec<u8>,
    /// `mesa.tt` (unit `4` during `tt4strad`).
    pub tt: Vec<u8>,
    /// `mesa.ph` (unit `50`).
    pub ph: Vec<u8>,
    /// `mesa.av` (unit `52`).
    pub av: Vec<u8>,
    /// `mesa.lbol` (unit `51`).
    pub lbol: Vec<u8>,
    /// `Tbb1o.res` (unit `14`).
    pub tbb1o: Vec<u8>,
    /// `Tbba1o.res` (unit `71`).
    pub tbba1o: Vec<u8>,
    /// `log.res` (unit `18`).
    pub log_res: Vec<u8>,
    /// Captured stdout lines (including `'stop'`-file notice and `'elaspsed time (minutes)'`).
    pub stdout_lines: Vec<String>,
    /// Final step number `NSTEP`.
    pub final_step: i32,
    /// True if terminated early by the `'stop'` file control (`stradsep5tt.f:1208-1215`).
    pub terminated_by_stop_file: bool,
}

fn write_nul_banner(out: &mut Vec<u8>, label: &str, nstep: i32) {
    out.extend_from_slice(b"    ====> ");
    out.extend_from_slice(label.as_bytes());
    out.extend_from_slice(fmt_i(nstep, 6).as_bytes());
    out.extend_from_slice(b"  ");
    out.extend_from_slice(&CT001_NULS);
    out.extend_from_slice(b"   ON  ");
    out.extend_from_slice(&D0001_NULS);
    out.push(b'\n');
}

fn flush_diag_unit4(state: &mut StradState, res: &mut Vec<u8>) {
    for line in state.diag_unit4.drain(..) {
        res.extend_from_slice(line.as_bytes());
        res.push(b'\n');
    }
}

fn sync_ry_uy_ty_rho(state: &mut StradState, nzon: usize) {
    for k in 0..nzon {
        state.ry[k] = state.y[k];
        state.uy[k] = state.y[nzon + k];
        state.ty[k] = state.y[2 * nzon + k];
    }
    state.rho[0] = 3.0 * state.dm[0] / (pow3(state.ry[0]) - pow3(state.rce));
    for i in 1..nzon {
        state.rho[i] =
            3.0 * state.dm[i] / (pow3(state.ry[i]) - pow3(state.ry[i - 1]));
    }
}

fn copy_hpsavsc_swap(state: &mut StradState, ihp: usize) {
    let nzon = state.nzon as usize;
    let n_im = nzon / (MZON / 50);
    let base = OP_SLICE_LEN * (ihp - 1);
    for im in 1..=n_im {
        for iro in 1..=14 {
            for itp in 1..=14 {
                for l in 1..=NFREQ {
                    let idx = StradState::op_index(l, itp, iro, im, 1);
                    let old2 = state.hpbansc2()[idx];
                    state.hpbansc1_mut()[idx] = old2;
                    let new2 = state.hpsavsc[base + idx];
                    state.hpbansc2_mut()[idx] = new2;
                }
            }
        }
    }
}

fn compute_tau_and_ncnew(
    state: &mut StradState,
    nzon: usize,
) -> Result<i32, StellaError> {
    state.tau[nzon - 1] = 0.0;
    let mut ltau = 1usize;
    for i in (2..=nzon).rev() {
        state.eos.tp = state.ty[i - 1];
        let pl = 3.0 * state.dm[i - 1]
            / (pow3(state.ry[i - 1]) - pow3(state.ry[i - 2]));
        state.eos.pl = pl;
        for ii in 1..=NATOM {
            state.eos.yat[ii - 1] = state.yabun[StradState::yabun_idx(ii, i)];
        }
        state.eos.rad_p = false;
        ursos(&mut state.eos)?;
        state.rho[i - 1] = pl;
        state.press[i - 1] = state.eos.p * state.upi;
        state.kmhap = i as i32;
        happa(state)?;
        let mut hapmin = state.happal[0];
        ltau = 1;
        for l in 2..=(state.nfrus as usize) {
            if state.happal[l - 1] < hapmin {
                hapmin = state.happal[l - 1];
                ltau = l;
            }
        }
        let mut tauste =
            (state.ry[i - 1] - state.ry[i - 2]) * state.happal[ltau - 1] * pl;
        if state.scat {
            let tauabs = (state.ry[i - 1] - state.ry[i - 2])
                * state.hapabs[ltau - 1]
                * pl;
            let tausca = tauste - tauabs;
            tauste = if tausca > 1.0 {
                (tauabs * tausca).sqrt()
            } else {
                tauabs
            };
        }
        state.tau[i - 2] = state.tau[i - 1] + tauste;
    }
    let mut ncnew = state.nthick[ltau - 1];
    if ncnew >= 2 {
        let tau_nc = state.tau[ncnew as usize - 1];
        for k in (1..=(ncnew as usize - 1)).rev() {
            state.tau[k - 1] -= tau_nc;
        }
    }
    while state.tau[ncnew.max(1) as usize - 1] <= state.fit_tau
        && ncnew >= NCNMIN
    {
        ncnew -= 1;
    }
    if ncnew < NCNMIN {
        ncnew = 0;
    }
    Ok(ncnew.min(nzon as i32 - 3))
}

#[allow(clippy::too_many_lines)]
fn apply_ncnd_change(
    state: &mut StradState,
    ncnew: i32,
    nfruso: &mut i32,
    holdfr: &mut bool,
    flnois: f64,
    res: &mut Vec<u8>,
) -> Result<(), StellaError> {
    let nzon = state.nzon as usize;
    let ncnd = state.ncnd;
    let krad = state.krad as usize;
    let nfrus = state.nfrus;
    let tau_ncnd = state.tau[ncnd.max(1) as usize - 1];

    if !((tau_ncnd > state.tau_tol * state.fit_tau
        || tau_ncnd * state.tau_tol < state.fit_tau)
        && ncnew != ncnd
        && (state.chncnd || state.nstep == 0))
    {
        return Ok(());
    }

    if ncnew < ncnd {
        for l in 1..=(nfrus as usize) {
            for ik in (ncnd as usize + 1)..=nzon {
                let idx = StradState::km_freq_idx(ik, l);
                state.eddo[idx] = state.eddj[idx];
            }
            state.hedo[l - 1] = state.hedd[l - 1];
        }
        feau(state, ncnew, ncnd)?;
        flush_diag_unit4(state, res);

        let mut lfr = nfrus as usize;
        let mut tpcomp = state.ty[nzon - 1];
        for i in (ncnew as usize + 1)..=nzon {
            if state.ty[i - 1] > tpcomp {
                tpcomp = state.ty[i - 1];
            }
        }
        while lfr < NFREQ
            && black_fn(state, (lfr + 1).min(NFREQ), tpcomp)
                * pow3(state.freqmn[(lfr + 1).min(NFREQ) - 1])
                > flnois
        {
            lfr += 1;
        }
        lfr = lfr.min(NFREQ);
        if lfr != nfrus as usize {
            let _ = writeln!(res, " Tpcomp={}", fmt_list_f64(tpcomp));
            let _ = writeln!(
                res,
                "  NEW NFRUS -->{}  AT STEP={}",
                fmt_list_i32(lfr as i32),
                fmt_list_i32(state.nstep)
            );
        }
        let krad1 = (nzon - ncnew as usize) * lfr;
        for l in (1..=(nfrus as usize)).rev() {
            let ix = NVARS * nzon + (nzon - ncnd as usize) * (l - 1);
            for k in ((ncnd as usize + 1)..=(nzon - 1)).rev() {
                let src = ix + (k - ncnd as usize) + krad;
                let dst = ix
                    + (k - ncnd as usize)
                    + ((ncnd - ncnew) as usize) * l
                    + krad1;
                state.y[dst - 1] = state.y[src - 1];
            }
        }
        for l in (1..=(nfrus as usize)).rev() {
            let ix = NVARS * nzon + (nzon - ncnd as usize) * (l - 1);
            for k in ((ncnd as usize + 1)..=nzon).rev() {
                let src = ix + (k - ncnd as usize);
                let dst =
                    ix + (k - ncnd as usize) + ((ncnd - ncnew) as usize) * l;
                state.y[dst - 1] = state.y[src - 1];
            }
        }
        for k in (ncnd as usize + 1)..=nzon {
            for l in (nfrus as usize + 1)..=lfr {
                let ix = NVARS * nzon + (nzon - ncnew as usize) * (l - 1);
                state.y[ix + (k - ncnew as usize) - 1] = 0.0;
                state.y[ix + (k - ncnew as usize) + krad1 - 1] = 0.0;
            }
        }
        *nfruso = nfrus;
        state.nfrus = lfr as i32;
        nth(state, ncnew)?;
        flush_diag_unit4(state, res);
        for l in (*nfruso as usize + 1)..=(state.nfrus as usize) {
            for ik in (ncnd as usize + 1)..=nzon {
                let idx = StradState::km_freq_idx(ik, l);
                state.eddo[idx] = state.eddn[idx];
                state.eddj[idx] = state.eddn[idx];
            }
            state.hedo[l - 1] = state.hedd[l - 1];
        }
        state.trlx = 25.0 * state.h;
        gdepos(state)?;
        flush_diag_unit4(state, res);
        state.ktail = state.nstep;

        state.eos.tp = state.ty[ncnew as usize];
        state.eos.pl = if ncnew > 0 {
            3.0 * state.dm[ncnew as usize]
                / (pow3(state.ry[ncnew as usize])
                    - pow3(state.ry[ncnew as usize - 1]))
        } else {
            3.0 * state.dm[ncnew as usize]
                / (pow3(state.ry[ncnew as usize]) - pow3(state.rce))
        };
        state.eos.rad_p = false;
        for ii in 1..=NATOM {
            state.eos.yat[ii - 1] =
                state.yabun[StradState::yabun_idx(ii, ncnew as usize + 1)];
        }
        ursos(&mut state.eos)?;
        state.kmhap = ncnew + 1;
        oparon_opacit(state)?;
        let mut cap2 = state.eos.cappa;
        for k in (ncnew as usize + 1)..=(ncnd as usize) {
            let mut tp1 = state.eos.tp;
            let (flum, f_sum_base) = if k < nzon {
                tp1 = state.eos.tp;
                let cap1 = cap2;
                state.eos.tp = state.ty[k];
                state.eos.pl = 3.0 * state.dm[k]
                    / (pow3(state.ry[k]) - pow3(state.ry[k - 1]));
                for ii in 1..=NATOM {
                    state.eos.yat[ii - 1] =
                        state.yabun[StradState::yabun_idx(ii, k + 1)];
                }
                ursos(&mut state.eos)?;
                state.kmhap = (k + 1) as i32;
                oparon_opacit(state)?;
                happa(state)?;
                cap2 = state.eos.cappa;
                let tp_4 = pow4(state.eos.tp);
                let tp1_4 = pow4(tp1);
                let num = pow4(state.ry[k - 1] * tp1)
                    - pow4(state.ry[k - 1] * state.eos.tp);
                let dm_sum = state.dm[k - 1] + state.dm[k];
                let fllf1 = num * tp1_4 / (cap1 * dm_sum * (tp1_4 + tp_4));
                let flrt1 = num * tp_4 / (cap2 * dm_sum * (tp1_4 + tp_4));
                let fsum = fllf1 + flrt1;
                (state.clum * fsum, fsum)
            } else {
                (0.0, 0.0)
            };
            let mut flun = 0.0_f64;
            for l in 1..=(state.nfrus as usize) {
                let ix = NVARS * nzon + (nzon - ncnew as usize) * (l - 1);
                let fj_dst = ix + (k - ncnew as usize);
                if (k as i32) <= state.nthick[l - 1] {
                    state.y[fj_dst - 1] = black_fn(state, l, state.ty[k - 1]);
                } else {
                    state.y[fj_dst - 1] =
                        state.fradj[StradState::km_freq_idx(k, l)];
                }
                if k < nzon {
                    let fh_dst = fj_dst + krad1;
                    let fh_val = if state.nstep > 1
                        && (k as i32) > state.nthick[l - 1]
                    {
                        state.fradh[StradState::km_freq_idx(k, l)]
                    } else if state.nstep > 1 {
                        let tmid = 0.5 * (state.eos.tp + tp1);
                        f_sum_base * blackd_fn(state, l, tmid) * cap2
                            / (6.0
                                * pow4(tmid)
                                * pow2(state.ry[k - 1])
                                * state.happal[l - 1])
                    } else {
                        0.1 * state.fradh[StradState::km_freq_idx(k, l)]
                    };
                    state.y[fh_dst - 1] = fh_val;
                    flun += fh_val * state.weight[l - 1];
                }
            }
            if k < nzon {
                flun = state.clumf * flun * pow2(state.ry[k - 1]);
                let _ = writeln!(
                    res,
                    " Cond Lum={}      New  Lum={}   Km={}",
                    fmt_e(flum, 12, 5, 1),
                    fmt_e(flun, 12, 5, 1),
                    fmt_i(k as i32, 3),
                );
            }
        }
        state.ncnd = ncnew;
        state.krad = krad1 as i32;
        state.n_eq = state.nzon * NVARS as i32 + 2 * state.krad;
        let _ = writeln!(
            res,
            "  NEW Ncnd KRAD N:   {}{}{}  AT STEP={}",
            fmt_list_i32(state.ncnd),
            fmt_list_i32(state.krad),
            fmt_list_i32(state.n_eq),
            fmt_list_i32(state.nstep),
        );
        *holdfr = false;
    } else if ncnew > ncnd && ncnew <= nzon as i32 - 3 {
        for l in 1..=(nfrus as usize) {
            for ik in (ncnd as usize + 1)..=nzon {
                let idx = StradState::km_freq_idx(ik, l);
                state.eddo[idx] = state.eddj[idx];
            }
            state.hedo[l - 1] = state.hedd[l - 1];
        }
        feau(state, ncnew, ncnd)?;
        flush_diag_unit4(state, res);
        let krad1 = (nzon - ncnew as usize) * (nfrus as usize);
        for l in 1..=(nfrus as usize) {
            let ix = NVARS * nzon + (nzon - ncnd as usize) * (l - 1);
            let ix1 = NVARS * nzon + (nzon - ncnew as usize) * (l - 1);
            for k in (ncnew as usize + 1)..=nzon {
                state.y[ix1 + (k - ncnew as usize) - 1] =
                    state.y[ix + (k - ncnd as usize) - 1];
            }
        }
        for l in 1..=(nfrus as usize) {
            let ix = NVARS * nzon + (nzon - ncnd as usize) * (l - 1);
            let ix1 = NVARS * nzon + (nzon - ncnew as usize) * (l - 1);
            for k in (ncnew as usize + 1)..=(nzon - 1) {
                state.y[ix1 + (k - ncnew as usize) + krad1 - 1] =
                    state.y[ix + (k - ncnd as usize) + krad - 1];
            }
        }
        state.trlx = 25.0 * state.h;
        gdepos(state)?;
        flush_diag_unit4(state, res);
        state.ktail = state.nstep;
        state.ncnd = ncnew;
        state.krad = krad1 as i32;
        state.n_eq = state.nzon * NVARS as i32 + 2 * state.krad;
        let _ = writeln!(
            res,
            "  NEW Ncnd KRAD N:   {}{}{}  AT STEP={}",
            fmt_list_i32(state.ncnd),
            fmt_list_i32(state.krad),
            fmt_list_i32(state.n_eq),
            fmt_list_i32(state.nstep),
        );
        let _ = writeln!(
            res,
            " Ty(Ncnd+1)={}",
            fmt_list_f64(state.ty[state.ncnd as usize])
        );
    } else if ncnew > nzon as i32 - 3 {
        state.kflag = -3;
    }

    if state.kflag == 0 {
        state.jstart = 0;
        state.needbr = true;
    }
    Ok(())
}

fn adjust_nfrus(
    state: &mut StradState,
    nfruso: &mut i32,
    holdfr: bool,
    flnois: f64,
    tpcomp: f64,
    update_hmax: bool,
    res: &mut Vec<u8>,
) -> Result<(), StellaError> {
    let nzon = state.nzon as usize;
    let ncnd = state.ncnd as usize;
    let krad = state.krad as usize;
    let t_eff_cmp = tpcomp.max(state.floor[2]);
    let mut lfr = state.nfrus as usize;
    while !holdfr
        && lfr > NFRMIN
        && black_fn(state, lfr, t_eff_cmp) * pow3(state.freqmn[lfr - 1])
            < flnois / 1.6
    {
        lfr -= 1;
    }
    if lfr < NFRMIN {
        lfr = NFRMIN;
    }
    if lfr != state.nfrus as usize {
        state.nfrus = lfr as i32;
        let krad1 = (nzon - ncnd) * lfr;
        for l in 1..=lfr {
            let ix = NVARS * nzon + (nzon - ncnd) * (l - 1);
            for k in (ncnd + 1)..=(nzon - 1) {
                state.y[ix + (k - ncnd) + krad1 - 1] =
                    state.y[ix + (k - ncnd) + krad - 1];
            }
        }
        state.krad = krad1 as i32;
        state.n_eq = state.nzon * NVARS as i32 + 2 * state.krad;
        state.jstart = 0;
        if update_hmax {
            state.hmax = state.hmax.max(state.t * 1.0e-3);
        }
        state.needbr = true;
        let _ = writeln!(
            res,
            "  NEW NFRUS KRAD N-->{}{}{}  AT STEP={}",
            fmt_list_i32(state.nfrus),
            fmt_list_i32(state.krad),
            fmt_list_i32(state.n_eq),
            fmt_list_i32(state.nstep),
        );
        nth(state, state.ncnd)?;
        flush_diag_unit4(state, res);
        state.ktail = -50;
    } else if lfr < NFREQ {
        while lfr < NFREQ
            && black_fn(state, lfr + 1, t_eff_cmp) * pow3(state.freqmn[lfr])
                > flnois
        {
            lfr += 1;
        }
        if lfr != state.nfrus as usize {
            let _ = writeln!(res, " Tpcomp={}", fmt_list_f64(tpcomp));
            let krad1 = (nzon - ncnd) * lfr;
            let nfrus_old = state.nfrus as usize;
            for l in (1..=nfrus_old).rev() {
                let ix = NVARS * nzon + (nzon - ncnd) * (l - 1);
                for k in ((ncnd + 1)..=(nzon - 1)).rev() {
                    state.y[ix + (k - ncnd) + krad1 - 1] =
                        state.y[ix + (k - ncnd) + krad - 1];
                }
            }
            for k in (ncnd + 1)..=nzon {
                for l in (nfrus_old + 1)..=lfr {
                    let ix = NVARS * nzon + (nzon - ncnd) * (l - 1);
                    let src = ix + (k - ncnd) - (nzon - ncnd);
                    state.y[ix + (k - ncnd) - 1] = state.y[src - 1]
                        * exp((state.freqmn[l - 2] - state.freqmn[l - 1])
                            / tpcomp);
                    state.y[ix + (k - ncnd) + krad1 - 1] = 0.0;
                }
            }
            *nfruso = state.nfrus;
            state.nfrus = lfr as i32;
            state.krad = krad1 as i32;
            state.n_eq = state.nzon * NVARS as i32 + 2 * state.krad;
            state.jstart = 0;
            if update_hmax {
                state.hmax = state.hmax.max(state.t * 1.0e-3);
            }
            state.needbr = true;
            let _ = writeln!(
                res,
                "  NEW NFRUS KRAD N-->{}{}{}  AT STEP={}",
                fmt_list_i32(state.nfrus),
                fmt_list_i32(state.krad),
                fmt_list_i32(state.n_eq),
                fmt_list_i32(state.nstep),
            );
            nth(state, state.ncnd)?;
            flush_diag_unit4(state, res);
            state.ktail = -50;
        }
    }
    Ok(())
}

fn update_rtphi(state: &mut StradState, nzon: usize) {
    state.ryzer = state.ry[state.kmcor as usize - 1];
    state.rtphi[nzon + 1] = 0.0;
    state.eps_uq = 0.0;
    for k in 1..=nzon {
        state.eps_uq = state
            .eps_uq
            .max(state.drt * state.eps * state.uy[k - 1].abs());
        let tau_rt = (state.amout - state.am[k - 1])
            * (0.4 * crate::constants::URHO * state.ur)
            / pow2(state.ry[k - 1]);
        state.rtphi[k] =
            state.bq * state.dm[k - 1] * pow(state.ry[k - 1], state.nrt - 1.0)
                / (1.0 + 0.033 * tau_rt);
    }
}

/// Run the full `xstella6_mesa` pipeline with default options (full run +
/// `tt4strad` + `lbol`, returning all 15 output file buffers).
///
/// # Errors
/// Returns [`StellaError`] on parse errors, unsupported branches, solver errors,
/// or upstream out-of-bounds conditions.
pub fn run_xstella6_mesa(
    inputs: &StellaRunInputs<'_>,
) -> Result<StellaRunOutputs, StellaError> {
    run_xstella6_mesa_with_options(
        inputs,
        &StellaRunOptions {
            max_steps: None,
            run_dir: None,
            run_postprocess: true,
        },
    )
}

/// Run `xstella6_mesa` with optional step cap, `'stop'` file directory, and
/// post-processing toggle (`stradsep5tt.f:151-1302`).
///
/// # Errors
/// Returns [`StellaError`] on parse errors, unsupported branches, solver errors,
/// or upstream out-of-bounds conditions.
#[allow(clippy::too_many_lines)]
pub fn run_xstella6_mesa_with_options(
    inputs: &StellaRunInputs<'_>,
    opts: &StellaRunOptions<'_>,
) -> Result<StellaRunOutputs, StellaError> {
    let mut lines = inputs.strad_1.lines();
    let _hdr = lines
        .next()
        .ok_or_else(|| StellaError::Parse("empty strad.1 input".to_string()))?;
    let filestr = lines.next().ok_or_else(|| {
        StellaError::Parse("missing second line in strad.1".to_string())
    })?;
    let wordm = words(filestr);
    if wordm.len() < 5 {
        return Err(StellaError::Parse(
            "check your start file, something is missing!".to_string(),
        ));
    }

    let mut state = Box::new(StradState::default());
    let mut nag = NagState::default();
    let mut stiff = StiffLocals::default();
    state.capture_diag = true;
    state.alloc_sparse_buffers();
    init_stdata(&mut state);

    let runname = wordm[0].clone();
    state.model_file = format!("{}.mod", wordm[2]);
    state.sumprf_file = format!("{runname}.prf");
    state.sumcur_file = format!("{runname}.crv");
    state.depfile = format!("{runname}.dep");
    state.flxfile = format!("{runname}.flx");
    state.opafile = wordm[4].clone();
    state.begrun = true;

    let mut res = Vec::with_capacity(24 * 1024 * 1024);
    let mut balance = Vec::with_capacity(32 * 1024);
    let mut swd = Vec::with_capacity(4 * 1024 * 1024);
    let mut hapint = Vec::with_capacity(128 * 1024);
    let mut prf = Vec::with_capacity(1200 * 1024);
    let mut crv = Vec::with_capacity(256 * 1024);
    let mut dep = Vec::with_capacity(64 * 1024);
    let mut flx = Vec::with_capacity(6400 * 1024);
    let mut stdout_lines: Vec<String> = Vec::new();
    let mut terminated_by_stop_file = false;

    let b0001 = vtime();
    let dat = parse_strad_dat(inputs.mesa_dat)?;
    state.eit = 1.0e-5;
    state.dst = 1.0e-4;
    begin(
        &mut state,
        &dat,
        inputs.mesa_mod,
        inputs.mesa_xni,
        &inputs.opacity_tables,
        inputs.opacity_ab,
        &mut res,
    )?;
    flush_diag_unit4(&mut state, &mut res);
    if let Some(cap) = opts.max_steps {
        state.nstmax = state.nstmax.min(state.nstep + cap);
    }

    let flnois = state.floor[NVARS];
    state.needbr = true;
    let nzon = state.nzon as usize;
    sync_ry_uy_ty_rho(&mut state, nzon);
    lossen(&mut state)?;
    flush_diag_unit4(&mut state, &mut res);
    state.tday = state.t * state.utime / 8.64e4;
    if state.nstep == 0 {
        state.t_eve = state.tday;
    }

    let mut nfruso = state.nfrus;
    let mut holdfr = true;
    let ncnew0 = compute_tau_and_ncnew(&mut state, nzon)?;
    apply_ncnd_change(
        &mut state,
        ncnew0,
        &mut nfruso,
        &mut holdfr,
        flnois,
        &mut res,
    )?;
    state.rtphi[0] = 0.0;
    state.rtphi[nzon + 1] = 0.0;
    update_rtphi(&mut state, nzon);

    let mut tpcomp = state.ty[nzon - 1];
    for i in (state.ncnd as usize + 1)..=nzon {
        if state.ty[i - 1] > tpcomp {
            tpcomp = state.ty[i - 1];
        }
    }
    state.eos.ycomp =
        (BOLTZK * crate::constants::UTP * tpcomp) / (AM_ELEC * CS * CS);
    adjust_nfrus(
        &mut state,
        &mut nfruso,
        holdfr,
        flnois,
        tpcomp,
        true,
        &mut res,
    )?;

    for l in 0..NFREQ {
        for ik in 0..MZON {
            let idx = StradState::km_freq_idx(ik + 1, l + 1);
            state.eddn[idx] = TRET;
            state.eddo[idx] = TRET;
            state.eddj[idx] = TRET;
        }
        state.hedn[l] = 0.5;
        state.hedo[l] = 0.5;
        state.hedd[l] = 0.5;
    }
    write_nul_banner(&mut res, "STEP:", state.nstep);
    let ncnd_cur = state.ncnd;
    feau(&mut state, ncnd_cur, ncnd_cur)?;
    flush_diag_unit4(&mut state, &mut res);
    state.trlx = 25.0 * state.h;
    for l in 1..=(state.nfrus as usize) {
        for ik in (state.ncnd as usize + 1)..=nzon {
            let idx = StradState::km_freq_idx(ik, l);
            state.eddo[idx] = state.eddn[idx];
            state.eddj[idx] = state.eddn[idx];
        }
        state.hedo[l - 1] = state.hedn[l - 1];
        state.hedd[l - 1] = state.hedn[l - 1];
    }
    let hedn_last = state.hedn[state.nfrus as usize - 1];
    for l in (state.nfrus as usize)..NFREQ {
        state.hedo[l] = hedn_last;
        state.hedn[l] = hedn_last;
        state.hedd[l] = hedn_last;
    }
    gdepos(&mut state)?;
    flush_diag_unit4(&mut state, &mut res);
    state.needbr = true;

    if state.nstep == 0 || state.nout >= 200 {
        state.elost = state.yentot[0];
        sync_ry_uy_ty_rho(&mut state, nzon);
        state.tout = state.t;
        let n_eq = state.n_eq as usize;
        state.yout[..n_eq].copy_from_slice(&state.y[..n_eq]);
        state.tretard = state.ry[nzon - 2] / state.clight;
        let mut bal_out = BalOutputs {
            res: &mut res,
            hapint: &mut hapint,
            balance: &mut balance,
            swd: &mut swd,
        };
        let iout_cur = state.iout;
        pribal(&mut state, iout_cur, &mut bal_out)?;
    }

    // Recompute optical depth down to `Ncnd` (`stradsep5tt.f:571-596`).
    state.tau[nzon - 1] = 0.0;
    let lubv_b = state.lubv_b as usize;
    let mut i_tau = nzon;
    while i_tau > 1 && i_tau >= state.ncnd as usize {
        state.eos.tp = state.ty[i_tau - 1];
        let pl = 3.0 * state.dm[i_tau - 1]
            / (pow3(state.ry[i_tau - 1]) - pow3(state.ry[i_tau - 2]));
        state.eos.pl = pl;
        for ii in 1..=NATOM {
            state.eos.yat[ii - 1] =
                state.yabun[StradState::yabun_idx(ii, i_tau)];
        }
        state.eos.rad_p = false;
        ursos(&mut state.eos)?;
        state.kmhap = i_tau as i32;
        happa(&mut state)?;
        let mut tauste = (state.ry[i_tau - 1] - state.ry[i_tau - 2])
            * state.happal[lubv_b - 1]
            * pl;
        if state.scat {
            let tauabs = (state.ry[i_tau - 1] - state.ry[i_tau - 2])
                * state.hapabs[lubv_b - 1]
                * pl;
            let tausca = tauste - tauabs;
            tauste = if tausca > 1.0 {
                (tauabs * tausca).sqrt()
            } else {
                tauabs
            };
        }
        state.tau[i_tau - 2] = state.tau[i_tau - 1] + tauste;
        i_tau -= 1;
    }

    for kko in 0..KOMAX {
        state.to[kko] *= 8.64e4;
    }
    state.kflag = 0;
    state.knto = 1;
    state.too = state.to[0];
    state.ko = 1;
    let mut ysave = vec![0.0_f64; NYDIM];
    let mut tq = [0.0_f64; 4];
    let mut el_work = [0.0_f64; 13];

    // Main integration loop (`stradsep5tt.f:605-1223`).
    while state.kflag == 0 && state.nstep < state.nstmax {
        let n_eq = state.n_eq as usize;
        ysave[..n_eq].copy_from_slice(&state.y[..n_eq]);
        for ifl in 0..NVARS {
            let fl = state.floor[ifl];
            let wa = state.wacc[ifl];
            for i in 0..nzon {
                let idx = i + ifl * nzon;
                state.ymax[idx] = state.y[idx].abs().max(fl) * wa;
            }
        }
        let nfrus = state.nfrus as usize;
        let ncnd = state.ncnd as usize;
        let krad = state.krad as usize;
        for ifl in 1..=nfrus {
            let f_m = state.freqmn[ifl - 1];
            let fl_adj = if f_m < 1.0 {
                state.floor[NVARS]
            } else {
                state.floor[NVARS] / (5.0 * pow3(f_m))
            };
            for i in 1..=(nzon - ncnd) {
                let idx = i + NVARS * nzon + (ifl - 1) * (nzon - ncnd) - 1;
                state.ymax[idx] = state.y[idx].abs().max(fl_adj);
            }
        }
        for i in (nzon * NVARS + krad)..n_eq {
            state.ymax[i] = state.y[i].abs().max(state.floor[NVARS]);
        }

        state.tday = state.t * state.utime / 8.64e4;
        if state.nstep == 0 {
            state.t_eve = state.tday;
        }
        if state.knadap.abs() >= 4 {
            state.tdlog = log(state.tday.max(state.hmin));
            let istim: i32 = if state.tdlog
                <= state.stmlog[0] - (state.stmlog[1] - state.stmlog[0]) / 2.0
                || state.tdlog > state.stmlog[5]
                || state.knadap.abs() == 6
            {
                0
            } else if state.tdlog
                > state.stmlog[0] - (state.stmlog[1] - state.stmlog[0]) / 2.0
                && state.tdlog <= state.stmlog[0]
            {
                1
            } else {
                let mut s = 2usize;
                while s <= 6 && state.stmlog[s - 1] < state.tdlog {
                    s += 1;
                }
                s as i32
            };
            if istim != state.istold {
                state.istold = istim;
                let ihp = if istim == 0 {
                    state.thaplog1 = state.stmlog[0];
                    state.thaplog2 = state.stmlog[5];
                    6usize
                } else if istim == 1 {
                    state.thaplog1 = state.stmlog[0]
                        - (state.stmlog[1] - state.stmlog[0]) / 2.0;
                    state.thaplog2 = state.stmlog[0];
                    1usize
                } else if (2..=6).contains(&istim) {
                    state.thaplog1 = state.stmlog[(istim - 2) as usize];
                    state.thaplog2 = state.stmlog[(istim - 1) as usize];
                    istim as usize
                } else {
                    return Err(StellaError::UpstreamOutOfBounds {
                        routine: "STRAD",
                        index: istim as i64,
                        issue: "#1759",
                        detail: "istim outside 0..=6 (stradsep5tt.f:652-653)"
                            .to_string(),
                    });
                };
                copy_hpsavsc_swap(&mut state, ihp);
            }
        }

        vtstif(&mut state, &mut nag, &mut stiff)?;
        flush_diag_unit4(&mut state, &mut res);
        loop {
            let mut badste = false;
            for k in 1..=nzon {
                state.ry[k - 1] = state.y[k - 1];
                state.uy[k - 1] = state.y[nzon + k - 1];
                if k > 1 && state.ry[k - 1] <= state.ry[k - 2] {
                    badste = true;
                    break;
                }
                state.ty[k - 1] = state.y[2 * nzon + k - 1];
                if state.ty[k - 1] <= 0.0 {
                    badste = true;
                    break;
                }
            }
            if !badste {
                break;
            }
            state.t -= state.hused;
            state.y[..n_eq].copy_from_slice(&ysave[..n_eq]);
            state.h = state.hused * 0.1;
            state.jstart = 0;
            vtstif(&mut state, &mut nag, &mut stiff)?;
            flush_diag_unit4(&mut state, &mut res);
        }

        state.nstep += 1;
        state.nzm = state.nzmod;
        if state.tday > 2.0 {
            gdepos(&mut state)?;
            flush_diag_unit4(&mut state, &mut res);
        }
        state.rho[0] =
            3.0 * state.dm[0] / (pow3(state.ry[0]) - pow3(state.rce));
        for i in 1..nzon {
            state.rho[i] =
                3.0 * state.dm[i] / (pow3(state.ry[i]) - pow3(state.ry[i - 1]));
        }

        // Update `YENTOT` (`stradsep5tt.f:727-756`).
        let mut rx = 1.0_f64;
        if state.hused != state.holdbl {
            for j in 2..=(state.nqused as usize + 1) {
                rx *= state.hused / state.holdbl;
                state.yentot[j - 1] *= rx;
            }
        }
        let nqu = state.nqused as usize;
        for j1 in 1..=nqu {
            for j2 in j1..=nqu {
                let j = nqu - j2 + j1;
                state.yentot[j - 1] += state.yentot[j];
            }
        }
        sync_ry_uy_ty_rho(&mut state, nzon);
        lossen(&mut state)?;
        let erlum = state.hused * state.eltot - state.yentot[1];
        coset(
            &state.hnt,
            state.meth,
            state.nqused.max(1),
            &mut el_work,
            &mut tq,
            state.maxder_const(),
            state.idoub,
        )?;
        state.el.copy_from_slice(&el_work[..5]);
        for j in 1..=(nqu + 1) {
            state.yentot[j - 1] += state.el[j - 1] * erlum;
        }
        if state.jstart.abs() > state.nqused {
            state.yentot[nqu + 1] =
                erlum * state.el[nqu] / f64::from((nqu + 1) as f32);
        }
        state.holdbl = state.hused;

        let ncnd_cur = state.ncnd;
        nth(&mut state, ncnd_cur)?;
        flush_diag_unit4(&mut state, &mut res);
        let ncnew = compute_tau_and_ncnew(&mut state, nzon)?;
        if state.nstep % 50 == 0 {
            stdout_lines.push(format!(
                "step{}  day{}  v kms{}  R e14{}",
                fmt_i(state.nstep, 6),
                fmt_g(state.tday, 15, 5, 1),
                fmt_g(state.uy[nzon - 1] * 1.0e3, 15, 5, 1),
                fmt_g(state.ry[nzon - 1], 15, 5, 1),
            ));
        }
        holdfr = true;
        apply_ncnd_change(
            &mut state,
            ncnew,
            &mut nfruso,
            &mut holdfr,
            flnois,
            &mut res,
        )?;

        if state.kflag == 0 {
            let mut ntrans = nzon;
            while ntrans > state.ncnd as usize + 1
                && state.tau[ntrans - 1] < 3.0e-4
            {
                ntrans -= 1;
            }
            let ntrans_drop = nzon - ntrans;
            if nzon > NZMIN
                && ntrans_drop >= 20
                && state.t * state.utime > TREZON
            {
                return Err(StellaError::Unsupported(
                    "stradsep5tt.f:1019 zone-dropping branch (contains hCALLGDEPOS typo) is unreachable on xstella6_mesa (#2197, #1759)"
                        .to_string(),
                ));
            }
        }

        tpcomp = state.ty[nzon - 1];
        for i in (state.ncnd as usize + 1)..=nzon {
            if state.ty[i - 1] > tpcomp {
                tpcomp = state.ty[i - 1];
            }
        }
        adjust_nfrus(
            &mut state,
            &mut nfruso,
            holdfr,
            flnois,
            tpcomp,
            true,
            &mut res,
        )?;
        if (state.n_eq as usize) > NYDIM {
            return Err(StellaError::UpstreamOutOfBounds {
                routine: "STRAD",
                index: state.n_eq as i64,
                issue: "#1759",
                detail: format!(
                    "N={} > NYDIM={NYDIM} (stradsep5tt.f:1083-1085)",
                    state.n_eq
                ),
            });
        }
        let rad_start = nzon * NVARS;
        let rad_end = rad_start + state.krad as usize;
        for v in &mut state.y[rad_start..rad_end] {
            *v = v.max(0.0);
        }

        if state.nstep - state.ktail >= 50
            || state.nstep % state.mbatch == 0
            || state.nstep % 50 == 0
        {
            update_rtphi(&mut state, nzon);
            if state.nstep > 0 {
                for l in 1..=(nfruso as usize) {
                    for ik in (state.ncnd as usize + 1)..=nzon {
                        let idx = StradState::km_freq_idx(ik, l);
                        state.eddo[idx] = state.eddj[idx];
                    }
                    state.hedo[l - 1] = state.hedd[l - 1];
                }
            }
            let ncnd_cur = state.ncnd;
            feau(&mut state, ncnd_cur, ncnd_cur)?;
            flush_diag_unit4(&mut state, &mut res);
            for l in (nfruso as usize + 1)..=(state.nfrus as usize) {
                for ik in (state.ncnd as usize + 1)..=nzon {
                    let idx = StradState::km_freq_idx(ik, l);
                    state.eddo[idx] = state.eddn[idx];
                    state.eddj[idx] = state.eddn[idx];
                }
                state.hedo[l - 1] = state.hedn[l - 1];
                state.hedd[l - 1] = state.hedn[l - 1];
            }
            state.trlx = 25.0 * state.h;
            gdepos(&mut state)?;
            flush_diag_unit4(&mut state, &mut res);
            state.ktail = state.nstep;
            state.eos.ycomp =
                (BOLTZK * crate::constants::UTP * tpcomp) / (AM_ELEC * CS * CS);
            state.needbr = true;
            state.evalja = true;
        }

        if state.jstart == 0 {
            sync_ry_uy_ty_rho(&mut state, nzon);
            lossen(&mut state)?;
            state.yentot[1] = state.h * state.eltot;
            state.holdbl = state.h;
        }

        state.tretard = state.ry[nzon - 2] / state.clight;
        let mut t_ob = (state.t - state.tretard) * state.utime;
        while t_ob >= state.too
            && (state.ko as usize) <= KOMAX
            && state.nstep > 10
        {
            state.tout = state.too / state.utime + state.tretard;
            let n_cur = state.n_eq as usize;
            let ratio =
                (state.too / state.utime + state.tretard - state.t) / state.h;
            for i in 0..n_cur {
                let mut acc = 0.0_f64;
                let mut rx_k = 1.0_f64;
                for k in 0..=(state.jstart as usize) {
                    acc += state.y[i + NYDIM * k] * rx_k;
                    rx_k *= ratio;
                }
                state.yout[i] = acc;
            }
            for i in 0..nzon {
                state.ry[i] = state.yout[i];
                state.uy[i] = state.yout[nzon + i];
                state.ty[i] = state.yout[2 * nzon + i];
                if state.ty[i] < 0.0 {
                    return Err(StellaError::Convergence(format!(
                        "strad %ALOF: Ty<0 at I={}, Ty={}",
                        i + 1,
                        state.ty[i]
                    )));
                }
            }
            let mut rx_e = 1.0_f64;
            let mut elost = 0.0_f64;
            let e_ratio = (state.too / state.utime - state.t) / state.h;
            for k in 0..=(state.jstart as usize) {
                elost += state.yentot[k] * rx_e;
                rx_e *= e_ratio;
            }
            state.elost = elost;
            state.rho[0] =
                3.0 * state.dm[0] / (pow3(state.ry[0]) - pow3(state.rce));
            for i in 1..nzon {
                state.rho[i] = 3.0 * state.dm[i]
                    / (pow3(state.ry[i]) - pow3(state.ry[i - 1]));
            }
            let mut bal_out = BalOutputs {
                res: &mut res,
                hapint: &mut hapint,
                balance: &mut balance,
                swd: &mut swd,
            };
            let iout_cur = state.iout;
            pribal(&mut state, iout_cur, &mut bal_out)?;
            pribal(&mut state, 100, &mut bal_out)?;
            let ko_idx = state.ko as usize - 1;
            if state.nto[ko_idx] != 0 {
                if state.knto <= state.nto[ko_idx] {
                    state.too += state.sto[ko_idx];
                    state.knto += 1;
                } else {
                    state.knto = 1;
                    state.ko += 1;
                    if (state.ko as usize) <= KOMAX {
                        state.too = state.to[state.ko as usize - 1];
                    }
                }
            } else {
                state.ko += 1;
                if (state.ko as usize) <= KOMAX {
                    state.too = state.to[state.ko as usize - 1];
                }
            }
            t_ob = (state.t - state.tretard) * state.utime;
        }

        state.elost = state.yentot[0];
        if state.nstep % state.nout == 0 {
            write_nul_banner(&mut res, "STEP:", state.nstep);
            state.tout = state.t;
            let n_cur = state.n_eq as usize;
            state.yout[..n_cur].copy_from_slice(&state.y[..n_cur]);
            sync_ry_uy_ty_rho(&mut state, nzon);
            let mut bal_out = BalOutputs {
                res: &mut res,
                hapint: &mut hapint,
                balance: &mut balance,
                swd: &mut swd,
            };
            let iout_cur = state.iout;
            pribal(&mut state, iout_cur, &mut bal_out)?;
            primag(&mut state, &mut res)?;
        } else if state.nstep > 1 {
            primag(&mut state, &mut res)?;
        }

        if state.kflag == 0 {
            if state.t * state.utime >= 8.64e4 * state.tcur_b {
                state.nstmax = state.nstep;
            }
            if state.nstep % 10 == 0 {
                if let Some(dir) = opts.run_dir {
                    if dir.join("stop").is_file() {
                        state.nstmax = state.nstep;
                        terminated_by_stop_file = true;
                        stdout_lines.push(
                            "found file named stop, so terminating run now"
                                .to_string(),
                        );
                    }
                }
            }
            if (state.nstep % state.mbatch == 0 || state.nstep == state.nstmax)
                && !state.givdtl
            {
                prf.extend_from_slice(&savem_prf_record(&mut state, 0)?);
                let (c, d, f) = savem_wc_records(&mut state)?;
                crv.extend_from_slice(&c);
                dep.extend_from_slice(&d);
                flx.extend_from_slice(&f);
                write_nul_banner(&mut res, "SAVED:", state.nstep);
            }
        }
    }

    // Final output and save (`stradsep5tt.f:1241-1285`).
    state.tretard = state.ry[nzon - 2] / state.clight;
    state.tout = state.t;
    sync_ry_uy_ty_rho(&mut state, nzon);
    let n_cur = state.n_eq as usize;
    state.yout[..n_cur].copy_from_slice(&state.y[..n_cur]);
    let ipout_final = if state.kflag < 0 { 0 } else { state.iout };
    {
        let mut bal_out = BalOutputs {
            res: &mut res,
            hapint: &mut hapint,
            balance: &mut balance,
            swd: &mut swd,
        };
        pribal(&mut state, ipout_final, &mut bal_out)?;
    }
    prf.extend_from_slice(&savem_prf_record(&mut state, 0)?);
    let (c, d, f) = savem_wc_records(&mut state)?;
    crv.extend_from_slice(&c);
    dep.extend_from_slice(&d);
    flx.extend_from_slice(&f);
    write_nul_banner(&mut res, "SAVED:", state.nstep);
    let timend = vtime() - b0001;
    let _ =
        writeln!(res, " RUN_TIME(s):{}", fmt_g(f64::from(timend), 12, 3, 1));
    stdout_lines.push(format!(
        "elaspsed time (minutes){}",
        fmt_f_minutes(f64::from(timend / 60.0))
    ));
    write_nul_banner(&mut res, "STEP:", state.nstep);

    let (tt, ph, av, tbb1o, tbba1o, log_res, lbol) =
        if opts.run_postprocess && state.kflag == 0 {
            let post =
                tt4strad(&mut state, &dat, inputs.mesa_xni, &crv, &dep, &flx)?;
            let lbol = compute_lbol(&state, &post.ph)?;
            (
                post.tt,
                post.ph,
                post.av,
                post.tbb1o,
                post.tbba1o,
                post.log_res,
                lbol,
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

    Ok(StellaRunOutputs {
        res,
        balance,
        swd,
        hapint,
        prf,
        crv,
        dep,
        flx,
        tt,
        ph,
        av,
        lbol,
        tbb1o,
        tbba1o,
        log_res,
        stdout_lines,
        final_step: state.nstep,
        terminated_by_stop_file,
    })
}

fn fmt_f_minutes(v: f64) -> String {
    crate::fortran_fmt::fmt_f(v, 8, 1, 0)
}

impl StradState {
    #[inline]
    fn maxder_const(&self) -> i32 {
        crate::constants::MAXDER as i32
    }
}
