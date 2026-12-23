#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::items_after_statements,
    clippy::needless_range_loop,
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    clippy::type_complexity
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Model initialization, opacity loading, and continuation record saving from
//! `stella/strad/begradsep.f:1-786` (`#172`).

use spyres_math::glibc::{exp, log, pow};
use spyres_math::pow3;

use crate::constants::{
    BOLTZK, CS, CSIGM, H_PLANC, KOMAX, MFREQ, MZON, NATOM, NFREQ, NVARS, PI,
    R_SOL, ULGR, UTP,
};
use crate::error::StellaError;
use crate::fortran_fmt::{fmt_a, fmt_e, fmt_f, fmt_g, fmt_i, fmt_l};
use crate::lbalsw::lossen;
use crate::ronfndec::{decode_opacity_table, parse_mesa_xni};
use crate::strad_state::{StradState, LCURDM, MSTA_DIM, OP_SLICE_LEN};
use crate::stradio::{decode_fortran_record, read_eve_model_bytes};

#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

/// Parsed parameters from `<runname>.dat` (`begradsep.f:137-164`,
/// `begtt.f:137-164`).
#[derive(Debug, Clone)]
pub struct StradDatParams {
    /// Integrator accuracy tolerance `EPS`.
    pub eps: f64,
    /// Minimum step size `HMIN` (s).
    pub hmin: f64,
    /// Maximum step size `HMAX` (s).
    pub hmax: f64,
    /// Integrator method `METHN` (1=Adams, 2=Gear).
    pub methn: i32,
    /// Start flag `JSTART`.
    pub jstart: i32,
    /// Maximum order `MAXORD`.
    pub maxord: i32,
    /// Opacity table / Ni adaptation mode `KNadap`.
    pub knadap: i32,
    /// Continuation start selector `NSTA`.
    pub nsta: i32,
    /// Continuation save selector `NSTB`.
    pub nstb: i32,
    /// Minimum output time `TcurA` (days).
    pub tcur_a: f64,
    /// Maximum output time `TcurB` (days).
    pub tcur_b: f64,
    /// Maximum steps `NSTMAX`.
    pub nstmax: i32,
    /// Debug trigger step `NDebug`.
    pub ndebug: i32,
    /// Diagnostic print cadence `NOUT`.
    pub nout: i32,
    /// Zone print cadence `IOUT`.
    pub iout: i32,
    /// Snapshot batch interval `MBATCH`.
    pub mbatch: i32,
    /// Contaminated Ni core mass `AMNI` (Msun).
    pub amni: f64,
    /// 56Ni mass `XMNI` (Msun).
    pub xmni: f64,
    /// Heated core mass `AMHT` (Msun).
    pub amht: f64,
    /// Thermal bomb energy `EBurst` (1e50 erg).
    pub eburst: f64,
    /// Thermal bomb duration `tBurst` (s).
    pub tburst: f64,
    /// Thermal bomb start time `tbeght` (s).
    pub tbeght: f64,
    /// Extra kinetic energy `EKOB` (1e50 erg).
    pub ekob: f64,
    /// Velocity profile breakpoint `AI1`.
    pub ai1: f64,
    /// Velocity profile breakpoint `AI2`.
    pub ai2: f64,
    /// Velocity profile breakpoint `AI3`.
    pub ai3: f64,
    /// Outer velocity scale `US`.
    pub us: f64,
    /// Threshold matrix parameter `THRMAT`.
    pub thrmat: f64,
    /// Artificial speed-of-light reduction factor `CRAP`.
    pub crap: f64,
    /// Convection flag `CONV`.
    pub conv: bool,
    /// Time-dependent Eddington factor flag `EDTM`.
    pub edtm: bool,
    /// Dynamic conduction-boundary flag `CHNCND`.
    pub chncnd: bool,
    /// Detailed debug file flag `Givdtl`.
    pub givdtl: bool,
    /// Error-control floors `FLOOR(1..5)` (only 4 read from `.dat`).
    pub floor: [f64; 4],
    /// Relative weights `Wacc(1..5)` (only 4 read from `.dat`).
    pub wacc: [f64; 4],
    /// Conduction boundary optical depth `FitTau`.
    pub fit_tau: f64,
    /// Hysteresis factor `TauTol`.
    pub tau_tol: f64,
    /// Viscous radius coefficient `Rvis`.
    pub rvis: f64,
    /// Artificial viscosity parameter `AQ`.
    pub aq: f64,
    /// Rayleigh-Taylor pseudo-viscosity parameter `BQ`.
    pub bq: f64,
    /// Rayleigh-Taylor smoothing scale `DRT`.
    pub drt: f64,
    /// Rayleigh-Taylor exponent `NRT`.
    pub nrt: f64,
    /// Scattering flag `SCAT`.
    pub scat: bool,
    /// Prescribed output epochs `TO(1..NnTO)` (days).
    pub to_days: Vec<f64>,
}

fn parse_fortran_f64(tok: &str) -> Result<f64, StellaError> {
    let norm = tok.replace(['D', 'd'], "E");
    norm.parse::<f64>().map_err(|e| {
        StellaError::Parse(format!("invalid Fortran real '{tok}': {e}"))
    })
}

fn parse_fortran_i32(tok: &str) -> Result<i32, StellaError> {
    tok.parse::<i32>().map_err(|e| {
        StellaError::Parse(format!("invalid Fortran integer '{tok}': {e}"))
    })
}

fn parse_fortran_bool(tok: &str) -> Result<bool, StellaError> {
    let s = tok.trim();
    if s.starts_with('T')
        || s.starts_with('t')
        || s.starts_with(".T")
        || s.starts_with(".t")
    {
        Ok(true)
    } else if s.starts_with('F')
        || s.starts_with('f')
        || s.starts_with(".F")
        || s.starts_with(".f")
    {
        Ok(false)
    } else {
        Err(StellaError::Parse(format!(
            "invalid Fortran logical '{tok}'"
        )))
    }
}

fn next_tokens<'a>(
    lines: &mut std::str::Lines<'a>,
    count: usize,
) -> Result<Vec<&'a str>, StellaError> {
    let mut toks = Vec::with_capacity(count);
    while toks.len() < count {
        let line = lines.next().ok_or_else(|| {
            StellaError::Parse("unexpected EOF in .dat file".to_string())
        })?;
        for tok in line.split(|c: char| c.is_ascii_whitespace() || c == ',') {
            if !tok.is_empty() {
                toks.push(tok);
                if toks.len() == count {
                    return Ok(toks);
                }
            }
        }
    }
    Ok(toks)
}

fn skip_line(lines: &mut std::str::Lines<'_>) -> Result<(), StellaError> {
    lines.next().ok_or_else(|| {
        StellaError::Parse("unexpected EOF skipping header in .dat".to_string())
    })?;
    Ok(())
}

/// Parse `<runname>.dat` (`begradsep.f:137-164`, `begtt.f:137-164`).
///
/// # Errors
/// Returns [`StellaError::Parse`] if any field is missing or malformed.
pub fn parse_strad_dat(text: &str) -> Result<StradDatParams, StellaError> {
    let mut lines = text.lines();
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 3)?;
    let (eps, hmin, hmax) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
    );
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 4)?;
    let (methn, jstart, maxord, knadap) = (
        parse_fortran_i32(t[0])?,
        parse_fortran_i32(t[1])?,
        parse_fortran_i32(t[2])?,
        parse_fortran_i32(t[3])?,
    );
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 4)?;
    let (nsta, nstb, tcur_a, tcur_b) = (
        parse_fortran_i32(t[0])?,
        parse_fortran_i32(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
    );
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 5)?;
    let (nstmax, ndebug, nout, iout, mbatch) = (
        parse_fortran_i32(t[0])?,
        parse_fortran_i32(t[1])?,
        parse_fortran_i32(t[2])?,
        parse_fortran_i32(t[3])?,
        parse_fortran_i32(t[4])?.min(LCURDM as i32),
    );
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 2)?;
    let (amni, xmni) = (parse_fortran_f64(t[0])?, parse_fortran_f64(t[1])?);
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 4)?;
    let (amht, eburst, tburst, tbeght) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
    );
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 5)?;
    let (ekob, ai1, ai2, ai3, us) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
        parse_fortran_f64(t[4])?,
    );
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 6)?;
    let (thrmat, crap, conv, edtm, chncnd, givdtl) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_bool(t[2])?,
        parse_fortran_bool(t[3])?,
        parse_fortran_bool(t[4])?,
        parse_fortran_bool(t[5])?,
    );
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 4)?;
    let floor = [
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
    ];
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 4)?;
    let wacc = [
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
    ];
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 8)?;
    let (fit_tau, tau_tol, rvis, aq, bq, drt, nrt, scat) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
        parse_fortran_f64(t[4])?,
        parse_fortran_f64(t[5])?,
        parse_fortran_f64(t[6])?,
        parse_fortran_bool(t[7])?,
    );
    skip_line(&mut lines)?;
    let t = next_tokens(&mut lines, 1)?;
    let nnto = parse_fortran_i32(t[0])?;
    if nnto < 0 || (nnto as usize) > KOMAX {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "BEGIN",
            index: nnto as i64,
            issue: "#1759",
            detail: "NnTO outside 0..=KOMAX in .dat file (begradsep.f:161-163)"
                .to_string(),
        });
    }
    let mut to_days = Vec::with_capacity(nnto as usize);
    for _ in 0..nnto {
        let tok = next_tokens(&mut lines, 1)?;
        to_days.push(parse_fortran_f64(tok[0])?);
    }

    Ok(StradDatParams {
        eps,
        hmin,
        hmax,
        methn,
        jstart,
        maxord,
        knadap,
        nsta,
        nstb,
        tcur_a,
        tcur_b,
        nstmax,
        ndebug,
        nout,
        iout,
        mbatch,
        amni,
        xmni,
        amht,
        eburst,
        tburst,
        tbeght,
        ekob,
        ai1,
        ai2,
        ai3,
        us,
        thrmat,
        crap,
        conv,
        edtm,
        chncnd,
        givdtl,
        floor,
        wacc,
        fit_tau,
        tau_tol,
        rvis,
        aq,
        bq,
        drt,
        nrt,
        scat,
        to_days,
    })
}

/// Apply `BLOCKDATA STDATA` defaults (`begradsep.f:767-786`).
pub fn init_stdata(state: &mut StradState) {
    state.to = [1.0e19; KOMAX];
    state.sto = [1.0e-5; KOMAX];
    state.nto = [0; KOMAX];
    state.qnuc = 8.8861e6;
    state.yelect = 0.5;
    state.acarb = 12.0;
    state.zcarb = 6.0;
    state.asi = 28.0;
    state.zsi = 14.0;
    state.ani = 56.0;
    state.zni = 28.0;
    state.qcsi = 88.861;
    state.qsini = 1.884;
    state.nfun = 0;
    state.njac = 0;
    state.niter = 0;
    state.nfail = 0;
}

/// Shared parameter load into `StradState` (`begradsep.f:137-164`).
pub(crate) fn apply_dat_params(state: &mut StradState, p: &StradDatParams) {
    state.eps = p.eps;
    state.hmin = p.hmin;
    state.hmax = p.hmax;
    state.jstart = p.jstart;
    state.maxord = p.maxord;
    state.knadap = p.knadap;
    state.nsta = p.nsta;
    state.nstb = p.nstb;
    state.tcur_a = p.tcur_a;
    state.tcur_b = p.tcur_b;
    state.nstmax = p.nstmax;
    state.ndebug = p.ndebug;
    state.nout = p.nout;
    state.iout = p.iout;
    state.mbatch = p.mbatch;
    state.amni = p.amni;
    state.xmni = p.xmni;
    state.amht = p.amht;
    state.eburst = p.eburst;
    state.tburst = p.tburst;
    state.tbeght = p.tbeght;
    state.thrmat = p.thrmat;
    state.crap = p.crap;
    state.conv = p.conv;
    state.edtm = p.edtm;
    state.chncnd = p.chncnd;
    state.givdtl = p.givdtl;
    state.floor = p.floor;
    state.wacc = p.wacc;
    state.fit_tau = p.fit_tau;
    state.tau_tol = p.tau_tol;
    state.rvis = p.rvis;
    state.aq = p.aq;
    state.bq = p.bq;
    state.drt = p.drt;
    state.nrt = p.nrt;
    state.scat = p.scat;
    for (idx, &val) in p.to_days.iter().enumerate() {
        state.to[idx] = val;
    }
}

/// Write the `%RUN:` header and frequency tables shared by `begradsep.f:470-613`
/// and `begtt.f:339-476`.
pub(crate) fn write_run_header(
    state: &StradState,
    out: &mut Vec<u8>,
    nrt_width: usize,
) {
    use std::io::Write;
    let _ = writeln!(out, "%RUN:");
    let _ = writeln!(out);
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:30}<===== HYDRODYNAMIC RUN OF MODEL {}=====>",
        "",
        fmt_a(&state.sumprf_file, 80)
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:30}MASS(SOLAR)={}       RADIUS(SOLAR)={}",
        "",
        fmt_f(state.amout * state.um, 6, 3, 0),
        fmt_f(state.radbeg, 9, 3, 0)
    );
    let _ = writeln!(
        out,
        "{:30}EXPLOSION ENERGY(10**50 ERG)={}",
        "",
        fmt_e(state.eko + state.eburst, 12, 5, 1)
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "{:30}<====={:33}=====>", "", "");
    let _ = writeln!(out);
    let _ = writeln!(out);
    let _ = writeln!(out, "  INPUT PARAMETERS     ");
    let _ = writeln!(
        out,
        " EPS   = {}          Rce   = {} SOL.Rad.",
        fmt_f(state.eps, 15, 5, 0),
        fmt_e(state.rce * state.ur / R_SOL, 15, 5, 1)
    );
    let _ = writeln!(
        out,
        " HMIN  = {} S        AMht  = {} SOL.MASS",
        fmt_e(state.hmin * state.utime, 15, 5, 1),
        fmt_e(state.amht, 15, 5, 1)
    );
    let _ = writeln!(
        out,
        " HMAX  = {} S        Tburst= {} S",
        fmt_e(state.hmax * state.utime, 15, 5, 1),
        fmt_e(state.tburst, 15, 5, 1)
    );
    let _ = writeln!(
        out,
        " THRMAT= {}          Ebstht= {} 1e50 ergs",
        fmt_e(state.thrmat, 15, 5, 1),
        fmt_e(state.eburst, 15, 5, 1)
    );
    let _ = writeln!(
        out,
        " METH  = {}          CONV  = {}",
        fmt_i(state.meth, 15),
        fmt_l(state.conv, 15)
    );
    let _ = writeln!(
        out,
        " JSTART= {}          EDTM  = {}",
        fmt_i(state.jstart, 15),
        fmt_l(state.edtm, 15)
    );
    let _ = writeln!(
        out,
        " MAXORD= {}          CHNCND= {}",
        fmt_i(state.maxord, 15),
        fmt_l(state.chncnd, 15)
    );
    let _ = writeln!(
        out,
        " NSTA  = {}          FitTau= {}",
        fmt_i(state.nsta, 15),
        fmt_e(state.fit_tau, 15, 5, 1)
    );
    let _ = writeln!(
        out,
        " NSTB  = {}          TauTol= {}",
        fmt_i(state.nstb, 15),
        fmt_e(state.tau_tol, 15, 5, 1)
    );
    let _ = writeln!(
        out,
        " NOUT  = {}          IOUT  = {}",
        fmt_i(state.nout, 15),
        fmt_i(state.iout, 15)
    );
    let _ = writeln!(
        out,
        " TcurA = {}          Rvis   ={}",
        fmt_f(state.tcur_a, 15, 5, 0),
        fmt_f(state.rvis, 15, 5, 0)
    );
    let _ = writeln!(
        out,
        " TcurB = {}          BQ    = {}",
        fmt_f(state.tcur_b, 15, 5, 0),
        fmt_e(state.bq, 15, 5, 1)
    );
    let _ = writeln!(
        out,
        " NSTMAX= {}          DRT   = {}",
        fmt_i(state.nstmax, 15),
        fmt_e(state.drt, 15, 5, 1)
    );
    let _ = writeln!(
        out,
        " XMNI  = {} SOL.MASS NRT   = {}",
        fmt_e(state.xmni, 15, 5, 1),
        fmt_g(state.nrt, nrt_width, 3, 1)
    );
    if state.knadap > 0 {
        let _ = writeln!(out, " XNI   = {}", fmt_e(state.xni, 15, 5, 1));
        let _ = writeln!(
            out,
            " CONTM.= {} SOL.MASS SCAT  = {}",
            fmt_e(state.amni, 15, 5, 1),
            fmt_l(state.scat, 15)
        );
    } else {
        let _ = writeln!(out, " XNifor= {}", fmt_e(state.xnifor[0], 15, 5, 1));
        let _ = writeln!(
            out,
            " MNicor= {} SOL.MASS SCAT  = {}",
            fmt_e(state.amni, 15, 5, 1),
            fmt_l(state.scat, 15)
        );
    }
    let _ = writeln!(out, " FLOOR :");
    let _ = write!(out, " ");
    for &v in &state.floor {
        let _ = write!(out, "{}", fmt_e(v, 10, 2, 1));
    }
    let _ = writeln!(out);
}

/// Write `FREQ:`, `FREQMN:`, `WAVE BOUNDS:`, `WAVES:`, `WEIGHT:`, and
/// `L UBVRI Lyman:` (`begradsep.f:578-613`, `begtt.f:441-476`).
pub(crate) fn write_freq_tables(state: &mut StradState, out: &mut Vec<u8>) {
    use std::io::Write;
    let write_e12_5 = |out: &mut Vec<u8>, label: &str, vals: &[f64]| {
        for chunk in vals.chunks(10) {
            let _ = write!(out, "{label}");
            for &v in chunk {
                let _ = write!(out, "{}", fmt_e(v, 12, 5, 1));
            }
            let _ = writeln!(out);
        }
    };
    write_e12_5(out, "   FREQ:", &state.freq);
    write_e12_5(out, "   FREQMN:", &state.freqmn);
    let wave_bounds: Vec<f64> =
        state.freq.iter().map(|&f| state.ccl / f).collect();
    for chunk in wave_bounds.chunks(11) {
        let _ = write!(out, "  WAVE BOUNDS:");
        for &v in chunk {
            let _ = write!(out, "{}", fmt_e(v, 10, 3, 1));
        }
        let _ = writeln!(out);
    }
    let waves: Vec<f64> = state.freqmn.iter().map(|&f| state.ccl / f).collect();
    write_e12_5(out, "  WAVES:", &waves);
    write_e12_5(out, " WEIGHT:", &state.weight);

    let find_band = |state: &StradState, wl_ang: f64| -> i32 {
        let mut idx = state.nfrus as usize;
        while idx > 1 && state.freqmn[idx - 1] > state.ccl / wl_ang {
            idx -= 1;
        }
        idx as i32
    };
    state.lubv_u = find_band(state, 3.65e3);
    state.lubv_b = find_band(state, 4.4e3);
    state.lubv_v = find_band(state, 5.5e3);
    state.lubv_r = find_band(state, 7.0e3);
    state.lubv_i = find_band(state, 9.0e3);
    state.lyman = find_band(state, 912.0);
    let _ = writeln!(
        out,
        "  L UBVRI Lyman:{}{}{}{}{}{}",
        crate::fortran_fmt::fmt_list_i32(state.lubv_u),
        crate::fortran_fmt::fmt_list_i32(state.lubv_b),
        crate::fortran_fmt::fmt_list_i32(state.lubv_v),
        crate::fortran_fmt::fmt_list_i32(state.lubv_r),
        crate::fortran_fmt::fmt_list_i32(state.lubv_i),
        crate::fortran_fmt::fmt_list_i32(state.lyman),
    );
}

/// Apply `eve2` initial model record into `StradState` (`StradIO('rm', ...)`,
/// `stradio.f:129-133`).
fn load_eve_model_into_state(
    state: &mut StradState,
    bytes: &[u8],
) -> Result<(), StellaError> {
    let rec = read_eve_model_bytes(bytes)?;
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
    state.eko = rec.eko;
    state.radbeg = rec.radbeg;
    state.rce = rec.rce;
    state.elost = rec.elost;
    state.ulgcap = rec.ulg_cap;
    state.ulgeps = rec.ulg_eps;
    state.ulgp = rec.ulg_p;
    state.ulge = rec.ulg_e;
    state.ulgv = rec.ulg_v;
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
            state.yabun[StradState::yabun_idx(i, k)] = rec.yabun[k - 1][i - 1];
        }
    }
    let n_y = rec.y.len();
    state.y[..n_y].copy_from_slice(&rec.y);
    Ok(())
}

/// Apply triangular velocity profile when `EKO > 0` (`begradsep.f:178-215`).
pub(crate) fn apply_velocity_kick(
    state: &mut StradState,
    ai1: f64,
    ai2: f64,
    ai3: f64,
    us: f64,
    begrad_denom: bool,
) {
    let nzon = state.nzon as usize;
    let denom = if begrad_denom {
        state.amout - state.amini
    } else {
        state.amout
    };
    let mut i = 0usize;
    loop {
        i += 1;
        if (state.am[i - 1] - state.amini) / denom >= ai1 || i == nzon {
            break;
        }
    }
    let i1 = i;
    while i < nzon {
        i += 1;
        if (state.am[i - 1] - state.amini) / denom >= ai2 || i == nzon {
            break;
        }
    }
    let i2 = i;
    while i < nzon {
        i += 1;
        if (state.am[i - 1] - state.amini) / denom >= ai3 || i == nzon {
            break;
        }
    }
    let i3 = i;
    let z1 = us / (state.am[i2 - 1] - state.am[i1 - 1]);
    let z2 = if i2 != i3 {
        us / (state.am[i2 - 1] - state.am[i3 - 1])
    } else {
        0.0
    };
    for k in i1..=i3 {
        state.uy[k - 1] = if k <= i2 {
            z1 * (state.am[k - 1] - state.am[i1 - 1])
        } else {
            z2 * (state.am[k - 1] - state.am[i3 - 1])
        };
    }
    let mut sum = 0.0_f64;
    for k in (i1 + 1)..=i3 {
        let dm2 = if k < nzon { state.dm[k] } else { state.dmout };
        sum += state.uy[k - 1] * state.uy[k - 1] * (state.dm[k - 1] + dm2);
    }
    let scale = 2.0 * (state.eko / state.uepri / sum).sqrt();
    for k in i1..=i3 {
        state.y[nzon + k - 1] = state.uy[k - 1] * scale;
    }
}

/// Decode `mesa.ab` into `hpbanab2` (`begradsep.f:375`).
fn load_opacity_ab_into_slice(
    bytes: &[u8],
    dst: &mut [f32],
) -> Result<(), StellaError> {
    let payload = decode_fortran_record(bytes)?;
    let expected_bytes = OP_SLICE_LEN * 4;
    if payload.len() != expected_bytes {
        return Err(StellaError::Io(format!(
            "mesa.ab payload length {} != expected {expected_bytes}",
            payload.len()
        )));
    }
    for (idx, chunk) in payload.as_chunks::<4>().0.iter().enumerate() {
        dst[idx] = f32::from_le_bytes(*chunk);
    }
    Ok(())
}

/// Copy `hpbansc1`/`hpbanab1` <- `hpbansc2`/`hpbanab2` for zones `1..=50`.
fn copy_op_slice_2_to_1(state: &mut StradState, copy_ab: bool) {
    let n_im = (state.nzon as usize) / (MZON / 50);
    for im in 1..=n_im {
        for iro in 1..=14 {
            for itp in 1..=14 {
                for l in 1..=NFREQ {
                    let idx = StradState::op_index(l, itp, iro, im, 1);
                    if copy_ab {
                        let ab2 = state.hpbanab2()[idx];
                        state.hpbanab1_mut()[idx] = ab2;
                    }
                    let sc2 = state.hpbansc2()[idx];
                    state.hpbansc1_mut()[idx] = sc2;
                }
            }
        }
    }
}

/// Copy `hpsavsc(..., ihp)` into `hpbansc2` or `hpbansc1` (`begradsep.f:358-366`).
fn copy_hpsavsc_to_band(
    state: &mut StradState,
    ihp: usize,
    slot_1based: usize,
) {
    let base = OP_SLICE_LEN * (ihp - 1);
    let n_im = (state.nzon as usize) / (MZON / 50);
    for im in 1..=n_im {
        for iro in 1..=14 {
            for itp in 1..=14 {
                for l in 1..=NFREQ {
                    let idx = StradState::op_index(l, itp, iro, im, 1);
                    let val = state.hpsavsc[base + idx];
                    if slot_1based == 1 {
                        state.hpbansc1_mut()[idx] = val;
                    } else {
                        state.hpbansc2_mut()[idx] = val;
                    }
                }
            }
        }
    }
}

/// Port of `SUBROUTINE BEGIN` (`stella/strad/begradsep.f:1-630`).
///
/// Only the `BEGRUN && |NSTB| == 1` and `|KNadap| >= 4` (`indop = 3, indfr = 3`)
/// paths used by `xstella6_mesa` (`KNadap = -4`) are wired to in-memory
/// opacity tables; other `KNadap` modes return [`StellaError::Unsupported`].
///
/// # Errors
/// Returns [`StellaError`] on parse errors, unsupported `KNadap` modes, or
/// upstream out-of-bounds indices.
#[allow(clippy::too_many_lines)]
pub fn begin(
    state: &mut StradState,
    dat: &StradDatParams,
    mesa_mod: &[u8],
    mesa_xni: &[u8],
    opacity_tables: &[&[u8]; 6],
    opacity_ab: &[u8],
    unit4_out: &mut Vec<u8>,
) -> Result<(), StellaError> {
    const INDFR: [i32; 6] = [1, 2, 2, 3, 3, 3];
    const INDOP: [i32; 6] = [1, 1, 2, 3, 3, 3];

    apply_dat_params(state, dat);

    if state.begrun && state.nstb.abs() == 1 {
        load_eve_model_into_state(state, mesa_mod)?;
        state.eko += dat.ekob;
        if state.eko > 0.0 {
            apply_velocity_kick(state, dat.ai1, dat.ai2, dat.ai3, dat.us, true);
        }
        state.ncnd = state.nzon;
        state.nfrus = NFREQ as i32;
        state.krad = (state.nzon - state.ncnd) * state.nfrus;
        state.tauold = 0.0;
    } else {
        return Err(StellaError::Unsupported(
            "BEGIN continuation mode (StradIO 'cm') is outside S1c-3 xstella6_mesa scope (#2197)"
                .to_string(),
        ));
    }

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
        km = 1;
    }
    state.kmnick = (km as i32) - 1;
    let kmnick_clamped = state.kmnick.max(1) as usize;
    state.amni = (state.am[kmnick_clamped - 1] - state.amini) * state.um;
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
    // and `URHO*UR**3` (`476812F9CF7920E3`) (`begradsep.f:328`).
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
    // (`begradsep.f:328-333`).
    state.cimp = cflux_fold * state.utime * state.utime
        / (CS * state.ur * state.ur * crate::constants::URHO);

    let kn_abs = state.knadap.abs();
    if !(1..=6).contains(&kn_abs) {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "BEGIN",
            index: state.knadap as i64,
            issue: "#1759",
            detail:
                "abs(KNadap) outside 1..=6 for indop/indfr (begradsep.f:345)"
                    .to_string(),
        });
    }
    let indop = INDOP[(kn_abs - 1) as usize];
    let indfr = INDFR[(kn_abs - 1) as usize];
    if indop != 3 || indfr != 3 {
        return Err(StellaError::Unsupported(format!(
            "BEGIN KNadap={} (indop={indop}, indfr={indfr}) is outside S1c-3 scope (#2197)",
            state.knadap
        )));
    }

    // Read opacity tables mesa.1..mesa.6 and mesa.ab (`begradsep.f:356-376`).
    let n_im = nzon / (MZON / 50);
    for ihp in 1..=6usize {
        let rec = decode_opacity_table(opacity_tables[ihp - 1])?;
        state.dum_wavel.copy_from_slice(&rec.wavel);
        state.dum_freq.copy_from_slice(&rec.freq);
        state.dum_freqmn.copy_from_slice(&rec.freqmn);
        state.tp_tab.copy_from_slice(&rec.tptab);
        state.rho_tab.copy_from_slice(&rec.rhotab);
        state.msta = rec.msta;
        state.nrho = rec.nrho;
        state.ntp = rec.ntp;
        state.hpbansc2_mut().copy_from_slice(&rec.hpbansc1);

        let base = OP_SLICE_LEN * (ihp - 1);
        for im in 1..=n_im {
            for iro in 1..=(rec.nrho as usize) {
                for itp in 1..=(rec.ntp as usize) {
                    for l in 1..=(rec.nfreq as usize) {
                        let idx = StradState::op_index(l, itp, iro, im, 1);
                        state.hpsavsc[base + idx] = rec.hpbansc1[idx];
                    }
                }
            }
        }
        if ihp as i32 == rec.nw || kn_abs == 6 || ihp == 1 {
            state.stmlog[ihp - 1] = log(rec.stime);
        } else {
            return Err(StellaError::Parse(format!(
                "error reading haptab, ihp={ihp}, nw={}",
                rec.nw
            )));
        }
    }
    load_opacity_ab_into_slice(opacity_ab, state.hpbanab2_mut())?;

    // Note upstream divisor `8.6d+04` (`begradsep.f:378`).
    state.tdlog = log((state.t * state.utime / 8.6e4).max(state.hmin));
    let istim: i32 = if state.tdlog
        <= state.stmlog[0] - (state.stmlog[1] - state.stmlog[0]) / 2.0
        || state.tdlog > state.stmlog[5]
        || kn_abs == 6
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
    state.istold = istim;
    if istim == 0 {
        copy_op_slice_2_to_1(state, true);
        state.thaplog1 = state.stmlog[0];
        state.thaplog2 = state.stmlog[5];
    } else if istim == 1 {
        copy_op_slice_2_to_1(state, true);
        state.thaplog1 =
            state.stmlog[0] - (state.stmlog[1] - state.stmlog[0]) / 2.0;
        state.thaplog2 = state.stmlog[0];
    } else if (2..=6).contains(&istim) {
        state.thaplog1 = state.stmlog[(istim - 2) as usize];
        state.thaplog2 = state.stmlog[(istim - 1) as usize];
    } else {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "BEGIN",
            index: istim as i64,
            issue: "#1759",
            detail: "istim outside 0..=6 (begradsep.f:399-400)".to_string(),
        });
    }
    if istim != 0 {
        copy_hpsavsc_to_band(state, istim as usize, 2);
    }
    if istim != 0 && istim != 1 {
        copy_hpsavsc_to_band(state, (istim - 1) as usize, 1);
        load_opacity_ab_into_slice(opacity_ab, state.hpbanab1_mut())?;
    }

    let _ = MSTA_DIM;

    state.eos.as_ = state.acarb;
    state.eos.zs = state.zcarb;
    state.n_eq = state.nzon * NVARS as i32 + 2 * state.krad;
    state.hmin /= state.utime;
    state.hmax /= state.utime;
    state.meth = dat.methn;
    state.haplim = 1.0 / (3.0 * state.fit_tau);
    state.uplim = 1.0 + state.haplim;

    write_run_header(state, unit4_out, 10);

    if state.nstep == 0 {
        state.h = 1.0e5 * state.hmin;
        state.holdbl = state.h;
        state.yentot[0] = state.elost;
        state.yentot[1] = 0.0;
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
    let basis = state.freq[1] / state.freq[0];
    if MFREQ > NFREQ {
        let mut freq_prev = state.freq[NFREQ];
        for l in (NFREQ + 1)..=MFREQ {
            state.freqob[l - 1] = state.freqmn[NFREQ - 1]
                * exp(-((l - NFREQ) as f64) / state.dlognu[0]);
            let freq_next = freq_prev * basis;
            state.weight[l - 1] =
                (freq_next - freq_prev) * pow3(state.freqob[l - 1]);
            freq_prev = freq_next;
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

/// Serialize one `StradIO('wm', ...)` continuation snapshot (`begradsep.f:631-766`,
/// `stradio.f:168-174`).
///
/// # Errors
/// Returns [`StellaError::Io`] if the record exceeds the 4-byte Fortran marker.
pub fn savem_prf_record(
    state: &mut StradState,
    nclast: i32,
) -> Result<Vec<u8>, StellaError> {
    state.craold = state.crap;
    let nzon = state.nzon as usize;
    // Upstream `stradio.f:43` omits `bolM` (8 bytes, always 0.0) before `NCND` in
    // `COMMON /RAD/`, unlike every file under `stella/strad/`. As a result,
    // `StradIO('wm')` writes `KRAD = 0`, `NCND = 0`, `NFRUS = state.ncnd`, and
    // only `NZON * NVARS` entries of `Y` (`#2182`, `#1759`).
    let krad_stradio = 0_i32;
    let ncnd_stradio = 0_i32;
    let nfrus_stradio = state.ncnd;
    let n_y = nzon * NVARS;
    let mut payload = Vec::with_capacity(132_360);
    let push_f64 =
        |b: &mut Vec<u8>, v: f64| b.extend_from_slice(&v.to_le_bytes());
    let push_i32 =
        |b: &mut Vec<u8>, v: i32| b.extend_from_slice(&v.to_le_bytes());
    let push_bool = |b: &mut Vec<u8>, v: bool| {
        b.extend_from_slice(&i32::from(v).to_le_bytes());
    };

    push_f64(&mut payload, state.t);
    push_i32(&mut payload, state.nstep);
    push_i32(&mut payload, state.ktail);
    push_i32(&mut payload, state.nzon);
    push_i32(&mut payload, state.nqused);
    push_i32(&mut payload, krad_stradio);
    push_i32(&mut payload, ncnd_stradio);
    push_i32(&mut payload, nfrus_stradio);
    for &v in &state.nreg {
        push_i32(&mut payload, v);
    }
    for v in [
        state.xa,
        state.ya,
        state.eos.xyza,
        state.eko,
        state.radbeg,
        state.rce,
        state.elost,
        state.ulgcap,
        state.ulgeps,
        state.ulgp,
        state.ulgv,
        state.ulge,
        state.uepri,
        state.utime,
        state.up,
        state.upi,
        state.ue,
        state.uei,
        state.ck1,
        state.ck2,
        state.cfr,
        state.craold,
        state.um,
        state.uv,
        state.urm,
    ] {
        push_f64(&mut payload, v);
    }
    for &v in &state.dm {
        push_f64(&mut payload, v);
    }
    for &v in &state.am {
        push_f64(&mut payload, v);
    }
    for v in [state.dmin, state.amini, state.dmout, state.amout] {
        push_f64(&mut payload, v);
    }
    for &v in &state.yabun {
        push_f64(&mut payload, v);
    }
    for &v in &state.y[..n_y] {
        push_f64(&mut payload, v);
    }
    push_i32(&mut payload, state.jstart);
    push_i32(&mut payload, state.meth);
    push_i32(&mut payload, state.kflag);
    push_bool(&mut payload, state.evalja);
    push_bool(&mut payload, state.oldjac);
    push_bool(&mut payload, state.badste);
    push_i32(&mut payload, nclast);
    push_i32(&mut payload, state.nfun);
    push_i32(&mut payload, state.njac);
    push_i32(&mut payload, state.niter);
    push_i32(&mut payload, state.nfail);
    push_i32(&mut payload, state.meo);
    push_i32(&mut payload, state.nold);
    push_i32(&mut payload, state.lnq);
    push_i32(&mut payload, state.idoub);
    for &v in &state.nthick {
        push_i32(&mut payload, v);
    }
    for &v in &state.lthick {
        push_bool(&mut payload, v);
    }
    for v in [
        state.hused,
        state.rmax,
        state.trend,
        state.oldl0,
        state.rc,
        state.hold,
        state.edn,
        state.e_err,
        state.eup,
        state.bnd,
        state.epsold,
        state.told,
        state.tauold,
        state.amht,
        state.eburst,
        state.tburst,
        state.amni,
        state.xmni,
    ] {
        push_f64(&mut payload, v);
    }
    for &v in &state.yentot {
        push_f64(&mut payload, v);
    }
    push_f64(&mut payload, state.h);
    push_f64(&mut payload, state.holdbl);
    push_f64(&mut payload, state.etot0);
    for &v in &state.freq {
        push_f64(&mut payload, v);
    }
    for &v in &state.freqmn {
        push_f64(&mut payload, v);
    }
    for &v in &state.dlognu {
        push_f64(&mut payload, v);
    }
    for &v in &state.weight {
        push_f64(&mut payload, v);
    }
    for &v in &state.hnt {
        push_f64(&mut payload, v);
    }
    state.begrun = false;
    crate::stradio::encode_fortran_record(&payload)
}

/// Serialize one `StradIO('wc', ...)` batch for `.crv`, `.dep`, and `.flx`
/// (`stradio.f:184,194,204`), resetting `state.lsaved = 0`.
///
/// # Errors
/// Returns [`StellaError::Io`] if a record exceeds the 4-byte Fortran marker.
pub fn savem_wc_records(
    state: &mut StradState,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), StellaError> {
    let lsaved = state.lsaved as usize;
    let mut crv = Vec::with_capacity(4 + lsaved * 32);
    crv.extend_from_slice(&(state.lsaved).to_le_bytes());
    for js in 0..lsaved {
        for is in 0..8 {
            crv.extend_from_slice(&state.tcurv[is + 8 * js].to_le_bytes());
        }
    }

    let mut dep = Vec::with_capacity(4 + lsaved * 8);
    dep.extend_from_slice(&(state.lsaved).to_le_bytes());
    for js in 0..lsaved {
        dep.extend_from_slice(&state.depos[js].to_le_bytes());
    }

    let mut flx = Vec::with_capacity(4 + lsaved * (8 + MFREQ * 8));
    flx.extend_from_slice(&(state.lsaved).to_le_bytes());
    for js in 0..lsaved {
        flx.extend_from_slice(&state.tcurv[8 * js].to_le_bytes());
        flx.extend_from_slice(&state.nfrused[js].to_le_bytes());
        for l in 1..=MFREQ {
            let v = state.flsave[StradState::flsave_idx(l, js + 1)];
            flx.extend_from_slice(&v.to_le_bytes());
        }
    }

    state.begrun = false;
    state.lsaved = 0;
    Ok((
        crate::stradio::encode_fortran_record(&crv)?,
        crate::stradio::encode_fortran_record(&dep)?,
        crate::stradio::encode_fortran_record(&flx)?,
    ))
}
