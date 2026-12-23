#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::no_effect_underscore_binding,
    clippy::range_minus_one,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::items_after_statements,
    clippy::too_many_arguments,
    clippy::type_complexity
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Post-processing light-curve, spectra, and blackbody-fit driver from
//! `stella/strad/tt4strad.f:1-1694` (`#172`).
//!
//! Unreachable interactive plotting and console-input blocks (`I6R001`/`I6R002`
//! at `tt4strad.f:556-569`) and dead NAG `C05NCF` setup variables
//! (`tt4strad.f:1354-1370`) are omitted.

use spyres_math::{pow2, pow3, powi_f90};

#[inline]
fn pow5_sq(x: f64) -> f64 {
    let x2 = x * x;
    (x2 * x2) * x
}
use std::io::Write;

use spyres_math::glibc::{exp, log, log10, pow};

use crate::begradsep::StradDatParams;
use crate::begtt::begintt;
use crate::constants::{BOLTZK, CS, H_PLANC, MFREQ, NFREQ, PI, UPC, UTP};
use crate::error::StellaError;
use crate::fortran_fmt::{fmt_e, fmt_f, fmt_g, fmt_i};
use crate::obsubvri::{TB, TI, TR, TU, TV, WLB, WLI, WLR, WLU, WLV};
use crate::strad_state::{
    black_fn, blackd_fn, StradState, NPTSB, NPTSI, NPTSR, NPTSU, NPTSV,
};
use crate::stradio::decode_fortran_record;

const FJNOIS: f64 = 1.0e-30;
const MAXIT: i32 = 15;
const EPS_TBB: f64 = 1.0e-4;
const TBBA: f64 = 1.0e4;

#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

/// Outputs produced by `tt4strad` (`tt4strad.f:624-1410`).
#[derive(Debug, Clone)]
pub struct Tt4StradOutputs {
    /// `<runname>.tt` (unit `4`).
    pub tt: Vec<u8>,
    /// `<runname>.ph` (unit `50`).
    pub ph: Vec<u8>,
    /// `<runname>.av` (unit `52`, written using `l3run = lrun + 3`).
    pub av: Vec<u8>,
    /// `Tbb1o.res` (unit `14`, opened empty on the `xstella6_mesa` path).
    pub tbb1o: Vec<u8>,
    /// `Tbba1o.res` (unit `71`, opened empty on the `xstella6_mesa` path).
    pub tbba1o: Vec<u8>,
    /// `log.res` (unit `18`, opened empty on the `xstella6_mesa` path).
    pub log_res: Vec<u8>,
}

/// Split concatenated gfortran sequential unformatted records into payloads.
fn iter_fortran_records(mut bytes: &[u8]) -> Result<Vec<&[u8]>, StellaError> {
    let mut records = Vec::new();
    while !bytes.is_empty() {
        if bytes.len() < 8 {
            return Err(StellaError::Io(
                "truncated Fortran sequential record marker".to_string(),
            ));
        }
        let head = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if head < 0 {
            return Err(StellaError::Io(format!(
                "negative Fortran record marker: {head}"
            )));
        }
        let len = head as usize;
        let total = 8 + len;
        if bytes.len() < total {
            return Err(StellaError::Io(format!(
                "truncated Fortran record body: need {total}, have {}",
                bytes.len()
            )));
        }
        records.push(decode_fortran_record(&bytes[..total])?);
        bytes = &bytes[total..];
    }
    Ok(records)
}

fn read_i32_le(slice: &[u8], pos: &mut usize) -> Result<i32, StellaError> {
    let end = *pos + 4;
    let b = slice
        .get(*pos..end)
        .ok_or_else(|| StellaError::Io("truncated i32".to_string()))?;
    *pos = end;
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_f32_le(slice: &[u8], pos: &mut usize) -> Result<f32, StellaError> {
    let end = *pos + 4;
    let b = slice
        .get(*pos..end)
        .ok_or_else(|| StellaError::Io("truncated f32".to_string()))?;
    *pos = end;
    Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_f64_le(slice: &[u8], pos: &mut usize) -> Result<f64, StellaError> {
    let end = *pos + 8;
    let b = slice
        .get(*pos..end)
        .ok_or_else(|| StellaError::Io("truncated f64".to_string()))?;
    *pos = end;
    Ok(f64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn find_ob_indices(state: &StradState, wl: &[f64]) -> Vec<i32> {
    wl.iter()
        .map(|&w| {
            let mut lubv = NFREQ;
            while lubv > 1 && state.freqob[lubv - 1] > state.ccl / w {
                lubv -= 1;
            }
            lubv as i32
        })
        .collect()
}

fn integrate_tt_band(
    state: &StradState,
    wl: &[f64],
    tr: &[f64],
    ind: &[i32],
    flsave_rec: &[f64; MFREQ],
    nfrus: usize,
    f0: f64,
    scale: f64,
) -> f64 {
    let mut flxavg = 0.0_f64;
    let mut wlstep = (wl[1] - wl[0]) / state.ccl;
    let mut sumfhx = 0.0_f64;
    let npts = wl.len();
    for i in 1..(npts - 1) {
        let lfr = ind[i] as usize;
        let fhobs = flsave_rec[lfr - 1].max(1.0e-100);
        let fhobs1 = flsave_rec[lfr].max(1.0e-100);
        let mut fhx = if lfr < nfrus {
            exp(log(fhobs1.abs())
                + log((fhobs / fhobs1).abs())
                    * state.dlognu[lfr - 1]
                    * log((state.ccl / wl[i]) / state.freqob[lfr]))
        } else {
            fhobs.abs()
        };
        fhx *= tr[i] * pow5_sq(state.ccl / wl[i]);
        let stepn = (wl[i + 1] - wl[i]) / state.ccl;
        if ((wlstep - stepn) / wlstep).abs() < 1.0e-4 && i != npts - 2 {
            sumfhx += fhx;
        } else {
            flxavg += sumfhx * wlstep + fhx * (wlstep + stepn) * 0.5;
            wlstep = stepn;
            sumfhx = 0.0;
        }
    }
    -2.5 * log10(flxavg) + f0 + scale
}

/// Port of `SUBROUTINE TT4STRAD(runname)` (`stella/strad/tt4strad.f:10-1410`).
///
/// Reuses `state` left immediately after `stradsep5tt` finishes (matching the
/// in-process `call tt4strad(runname)` invocation at `stradsep5tt.f:1284`).
///
/// # Errors
/// Returns [`StellaError`] on malformed binary records or `begintt` errors.
#[allow(clippy::too_many_lines)]
pub fn tt4strad(
    state: &mut StradState,
    dat: &StradDatParams,
    mesa_xni: &[u8],
    crv_bytes: &[u8],
    dep_bytes: &[u8],
    flx_bytes: &[u8],
) -> Result<Tt4StradOutputs, StellaError> {
    let mut tt_out = Vec::with_capacity(256 * 1024);
    let mut ph_out = Vec::with_capacity(1600 * 1024);
    let mut av_out = Vec::with_capacity(1600 * 1024);

    // Note: in `stradsep5tt.f:1284`, `tt4strad` runs after `stradsep5tt` has
    // saved `.prf` with `NSTA = -4500`, `NSTB = -1`, so `BEGRUN = .FALSE.` and
    // `state` already carries the final saved model record (`begtt.f:224`).
    state.begrun = false;
    state.eit = 1.0e-5;
    state.dst = 1.0e-4;
    begintt(state, dat, None, mesa_xni, &mut tt_out)?;

    let clumnu = log10(
        8.0 * state.ur * state.ur * pow3(BOLTZK * UTP) / pow2(CS * H_PLANC),
    );
    let mut ttt = [0.0_f64; MFREQ];
    let mut avglum = [0.0_f64; MFREQ];
    for l in 0..NFREQ {
        ttt[l] = log10(FJNOIS) + clumnu;
        avglum[l] = log10(FJNOIS) + clumnu;
    }
    if MFREQ - 1 > NFREQ {
        for l in NFREQ..(MFREQ - 1) {
            ttt[l] = clumnu + log10(FJNOIS);
            avglum[l] = clumnu + log10(FJNOIS);
        }
    }
    state.nu[0] = state.freq[0] * state.ufreq;
    for j in 2..=MFREQ {
        state.nu[j - 1] =
            (state.freqob[j - 2] * state.freqob[j - 1]).sqrt() * state.ufreq;
    }
    for j in 1..=(MFREQ - 1) {
        state.numn[j - 1] = state.freqob[j - 1] * state.ufreq;
    }

    let _ = writeln!(
        tt_out,
        "  time           Tbb         vFe        Teff      Rlast_sc   R(tau2/3)    Mbol     MU      MB      MV      MI      MR   Mbolavg  gdepos"
    );

    // Read `.crv` records (`tt4strad.f:712-737`).
    let mut workxx: Vec<f32> = Vec::new();
    let mut worky: Vec<[f32; 8]> = Vec::new();
    for payload in iter_fortran_records(crv_bytes)? {
        let mut pos = 0usize;
        let lsaved = read_i32_le(payload, &mut pos)? as usize;
        for _ in 0..lsaved {
            let t1 = read_f32_le(payload, &mut pos)?;
            let mut row = [0.0_f32; 8];
            for slot in &mut row[..7] {
                *slot = read_f32_le(payload, &mut pos)?;
            }
            workxx.push(t1);
            worky.push(row);
        }
    }

    // Read `.dep` records (`tt4strad.f:743-758`).
    let mut nnd = 0usize;
    for payload in iter_fortran_records(dep_bytes)? {
        let mut pos = 0usize;
        let lsaved = read_i32_le(payload, &mut pos)? as usize;
        for _ in 0..lsaved {
            let dep_val = read_f64_le(payload, &mut pos)?;
            if nnd >= worky.len() {
                worky.push([0.0; 8]);
            }
            worky[nnd][7] = dep_val as f32;
            nnd += 1;
        }
    }

    // Header of `.ph` and `.av` (`tt4strad.f:823-825`).
    for l in 1..=(MFREQ - 1) {
        let v = f64::from(log10(state.freqob[l - 1] * state.ufreq) as f32);
        let s = fmt_f(v, 8, 4, 0);
        let _ = write!(ph_out, "{s}");
        let _ = write!(av_out, "{s}");
    }
    let _ = writeln!(ph_out);
    let _ = writeln!(av_out);

    let mut nnx = 0usize;
    let mut nrec = 0usize;
    let mut sumold = 0.0_f64;
    let mut time_n = 0.0_f64;
    let mut rphtau0 = 0.0_f64;
    let mut nrec0 = 0usize;
    let mut timeph: Vec<f64> = Vec::new();
    let mut rphsav: Vec<f64> = Vec::new();
    let mut sumlum: Vec<[f64; MFREQ - 1]> = vec![[0.0; MFREQ - 1]];
    let mut indfreq_cached: Option<(
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
    )> = None;

    // `UF0..IF0` omit `D0` in `tt4strad.f:1154-1158` -> REAL*4 widened to f64.
    const UF0: f64 = -13.90_f32 as f64;
    const BF0: f64 = -13.00_f32 as f64;
    const VF0: f64 = -13.72_f32 as f64;
    const RF0: f64 = -13.66_f32 as f64;
    const IF0: f64 = -14.42_f32 as f64;
    let scale = -2.5 * log10(state.cflux * pow2(state.ur / (10.0 * UPC)));

    let flx_records = iter_fortran_records(flx_bytes)?;
    for payload in flx_records {
        let mut pos = 0usize;
        let lsaved = read_i32_le(payload, &mut pos)? as usize;
        for jsave in 1..=lsaved {
            let t_curv = read_f32_le(payload, &mut pos)?;
            let nfrus_i = read_i32_le(payload, &mut pos)?;
            let mut flsave_rec = [0.0_f64; MFREQ];
            for slot in &mut flsave_rec {
                *slot = read_f64_le(payload, &mut pos)?;
            }
            nnx += 1;
            let nfrus = nfrus_i as usize;
            state.nfrus = nfrus_i;
            let rphtau = state.ur * flsave_rec[MFREQ - 1];

            let mut sum = 0.0_f64;
            for l in 1..=nfrus {
                let v = log10(
                    (flsave_rec[l - 1] * pow3(state.freqob[l - 1]))
                        .abs()
                        .max(FJNOIS),
                ) + clumnu;
                ttt[l - 1] = v;
                sum += v;
            }
            for l in (nfrus + 1)..=(MFREQ - 1) {
                let v = clumnu + log10(FJNOIS);
                ttt[l - 1] = v;
                sum += v;
            }
            let t_curv_d = f64::from(t_curv);
            if nrec == 0 {
                time_n = t_curv_d;
                if timeph.is_empty() {
                    timeph.push(t_curv_d);
                    rphsav.push(rphtau);
                } else {
                    timeph[0] = t_curv_d;
                    rphsav[0] = rphtau;
                }
                rphtau0 = rphtau;
            }
            sum += t_curv_d + f64::from(nfrus_i) + 0.1 * (nnx as f64);

            if (sumold - sum).abs() > 0.001 * sum
                || jsave == lsaved
                || t_curv_d - time_n > 1.0
            {
                let _ = write!(
                    ph_out,
                    "{} {} {}",
                    fmt_f(t_curv_d, 15, 10, 0),
                    fmt_i(nfrus_i, 4),
                    fmt_g(flsave_rec[MFREQ - 1], 10, 3, 0),
                );
                for &v in &ttt[..MFREQ - 1] {
                    let _ = write!(ph_out, "{}", fmt_f(v, 8, 3, 0));
                }
                let _ = writeln!(ph_out);

                nrec += 1;
                let dt = (t_curv_d - time_n).max(0.0);
                let mut cur_sumlum = sumlum[nrec - 1];
                for l in 1..=nfrus {
                    cur_sumlum[l - 1] += pow(10.0, ttt[l - 1]) * 8.64e4 * dt;
                }
                sumlum.push(cur_sumlum);
                timeph.push(t_curv_d);
                rphsav.push(rphtau);

                if 8.64e4 * timeph[nrec] > rphtau0 / CS {
                    while nrec0 + 1 < timeph.len()
                        && 8.64e4 * (timeph[nrec] - timeph[nrec0 + 1])
                            > rphtau0 / CS
                    {
                        nrec0 += 1;
                    }
                } else {
                    nrec0 = 0;
                }
                let tdelay = 8.64e4 * (timeph[nrec] - timeph[nrec0]);
                if nrec > 1 && tdelay > 0.0 {
                    for l in 1..=(MFREQ - 1) {
                        let avg = pow(10.0, -clumnu)
                            * (sumlum[nrec][l - 1] - sumlum[nrec0][l - 1])
                            / tdelay;
                        avglum[l - 1] = log10(avg.max(FJNOIS)) + clumnu;
                    }
                } else {
                    avglum[..MFREQ - 1].copy_from_slice(&ttt[..MFREQ - 1]);
                }

                let _ = write!(
                    av_out,
                    "{} {} {}",
                    fmt_f(t_curv_d, 15, 10, 0),
                    fmt_i(nfrus_i, 4),
                    fmt_g(rphtau / state.ur, 10, 3, 0),
                );
                for &v in &avglum[..MFREQ - 1] {
                    let _ = write!(av_out, "{}", fmt_f(v, 8, 3, 0));
                }
                let _ = writeln!(av_out);

                let mut lbolavg = 0.0_f64;
                for l in 1..=nfrus.min(NFREQ) {
                    lbolavg += pow(10.0, avglum[l - 1])
                        * (state.freq[l] - state.freq[l - 1])
                        * state.ufreq;
                }
                let mbolavg = 4.75 - 2.5 * log10(lbolavg.abs() / 3.86e33);
                sumold = sum;
                time_n = t_curv_d;

                for j in 0..NFREQ {
                    state.alumnu[j] = pow(10.0, ttt[j] - clumnu);
                }
                let mut lfrmax = 10usize;
                for l in 11..=nfrus {
                    if state.alumnu[l - 1] > state.alumnu[lfrmax - 1] {
                        lfrmax = l;
                    }
                }
                let twien = state.freqob[lfrmax - 1] / 2.821_44;
                let mut tbbfit;
                if lfrmax < nfrus {
                    let mut wbb = [0.0_f64; MFREQ];
                    if twien > 0.0 {
                        for l in 1..=nfrus {
                            wbb[l - 1] = pow4(state.freqob[l - 1])
                                * black_fn(state, l, twien);
                        }
                        tbbfit = twien;
                    } else {
                        for l in 1..=nfrus {
                            wbb[l - 1] = 1.0;
                        }
                        tbbfit = TBBA / UTP;
                    }
                    let eval_dfsum = |state: &StradState, tb: f64| -> f64 {
                        let mut lb = 0.0_f64;
                        let mut bb = 0.0_f64;
                        for l in 1..=nfrus {
                            let f3b = pow3(state.freqob[l - 1])
                                * black_fn(state, l, tb);
                            lb += wbb[l - 1] * state.alumnu[l - 1] * f3b;
                            bb += wbb[l - 1] * f3b * f3b;
                        }
                        let ar2 = lb / bb;
                        let mut dfsum = 0.0_f64;
                        for l in 1..=nfrus {
                            let f3 = pow3(state.freqob[l - 1]);
                            dfsum += wbb[l - 1]
                                * (state.alumnu[l - 1]
                                    - ar2 * f3 * black_fn(state, l, tb))
                                * f3
                                * blackd_fn(state, l, tb)
                                / tb;
                        }
                        dfsum
                    };
                    let mut dfsum = eval_dfsum(state, tbbfit);
                    let mut ian = 0_i32;
                    let mut ifail = 1_i32;
                    let mut ast = 0.0_f64;
                    if dfsum < 0.0 {
                        while dfsum < 0.0 {
                            ast = powi_f90(10.0, (-12 + ian).min(-1)) * tbbfit;
                            tbbfit -= ast;
                            dfsum = eval_dfsum(state, tbbfit);
                            ian += 1;
                        }
                    } else if dfsum > 0.0 {
                        while dfsum > 0.0 {
                            ast = powi_f90(10.0, (-12 + ian).min(-1)) * tbbfit;
                            tbbfit += ast;
                            dfsum = eval_dfsum(state, tbbfit);
                            ian += 1;
                        }
                    } else {
                        ifail = 0;
                    }
                    let mut itq = 0_i32;
                    while ast.abs() > EPS_TBB * tbbfit.abs()
                        && itq < MAXIT
                        && ifail != 0
                    {
                        ast = 0.5 * ast.copysign(dfsum);
                        tbbfit += ast;
                        dfsum = eval_dfsum(state, tbbfit);
                        itq += 1;
                    }
                } else {
                    tbbfit = twien;
                }
                let tbb = tbbfit * UTP;

                // `frbb` computation (`tt4strad.f:1122-1131`, `rbb = 0` at `:1133`).
                let hplanck1 = 2.0 * PI * H_PLANC;
                let mut lb = 0.0_f64;
                let mut bb = 0.0_f64;
                for j in 1..=(MFREQ - 1) {
                    let xpl = hplanck1 * state.numn[j - 1] / (BOLTZK * tbb);
                    let ex = exp(-xpl);
                    let bblack = 2.0 * hplanck1 * pow3(state.numn[j - 1]) * ex
                        / (CS * CS * (1.0 - ex));
                    lb += state.alumnu[j - 1] * bblack;
                    bb += bblack * bblack;
                }
                let _frbb = lb / bb;

                // `tt4strad.f:1162` resets `freqfind = .false.` unconditionally.
                let _ = indfreq_cached.take();
                let iu = find_ob_indices(state, &WLU[..NPTSU]);
                let ib = find_ob_indices(state, &WLB[..NPTSB]);
                let iv = find_ob_indices(state, &WLV[..NPTSV]);
                let ir = find_ob_indices(state, &WLR[..NPTSR]);
                let ii = find_ob_indices(state, &WLI[..NPTSI]);
                let mu = integrate_tt_band(
                    state,
                    &WLU,
                    &TU,
                    &iu,
                    &flsave_rec,
                    nfrus,
                    UF0,
                    scale,
                );
                let mb = integrate_tt_band(
                    state,
                    &WLB,
                    &TB,
                    &ib,
                    &flsave_rec,
                    nfrus,
                    BF0,
                    scale,
                );
                let mv = integrate_tt_band(
                    state,
                    &WLV,
                    &TV,
                    &iv,
                    &flsave_rec,
                    nfrus,
                    VF0,
                    scale,
                );
                let mr = integrate_tt_band(
                    state,
                    &WLR,
                    &TR,
                    &ir,
                    &flsave_rec,
                    nfrus,
                    RF0,
                    scale,
                );
                let mi = integrate_tt_band(
                    state,
                    &WLI,
                    &TI,
                    &ii,
                    &flsave_rec,
                    nfrus,
                    IF0,
                    scale,
                );
                indfreq_cached = Some((iu, ib, iv, ir, ii));

                let wy = worky[nnx - 1];
                let mbol = f64::from(wy[3]);
                let deptt = f64::from(wy[7]);
                let vfe = state.uy[state.nthick[20] as usize - 1];
                let _ = writeln!(
                    tt_out,
                    "{}{}{}{}{}{}{}{}{}{}{}{}{}{}",
                    fmt_f(time_n, 15, 10, 0),
                    fmt_e(tbb, 11, 3, 1),
                    fmt_e(vfe, 11, 3, 1),
                    // Upstream `1e3*worky(1,nnx)` multiplies two `REAL*4` values (`tt4strad.f:1345`).
                    fmt_e(f64::from(1.0e3_f32 * wy[0]), 11, 3, 1),
                    fmt_e(state.ur * f64::from(wy[1]), 11, 3, 1),
                    fmt_e(state.ur * flsave_rec[MFREQ - 1], 11, 3, 1),
                    fmt_f(mbol, 8, 3, 0),
                    fmt_f(mu, 8, 3, 0),
                    fmt_f(mb, 8, 3, 0),
                    fmt_f(mv, 8, 3, 0),
                    fmt_f(mi, 8, 3, 0),
                    fmt_f(mr, 8, 3, 0),
                    fmt_f(mbolavg, 8, 3, 0),
                    fmt_e(deptt, 11, 3, 1),
                );
            }
        }
    }
    let _ = workxx;
    let _ = indfreq_cached;

    Ok(Tt4StradOutputs {
        tt: tt_out,
        ph: ph_out,
        av: av_out,
        tbb1o: Vec::new(),
        tbba1o: Vec::new(),
        log_res: Vec::new(),
    })
}
