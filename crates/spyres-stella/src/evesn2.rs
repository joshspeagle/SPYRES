// SPDX-License-Identifier: GPL-3.0-or-later
//! Initial-model preparation (`eve2`) ported from `stella/eve/evesn2.f:1-906`
//! (`#172`).
//!
//! Covers `BLOCK DATA EVEDAT` defaults, parsing of `eve.1`, `sn2.eve`,
//! `mesa.hyd`, and `mesa.abn`, and execution of the `Kadapt = 5`, `RWIND <= 0`,
//! `STEP < 0` path used by `ccsn_IIp` (`mesa_stella/eve2/`).

use std::fmt::Write as _;

use spyres_math::crlibm::{log10_rn, pow_rn};
use spyres_utils::fortran_format::{FortranFormat, FortranValue};
use spyres_utils::fortran_write::write_list_directed;

use crate::azdat::{AZ, CHAMES_EVE};
use crate::constants::{StellaUnits, MZON, NATOM, R_SOL, URHO, UTP};
use crate::error::StellaError;
use crate::opazr::opacit;
use crate::sahaz::ursosz;
use crate::state::EosState;
use crate::stradio::{
    encode_fortran_record, write_eve_model_bytes, EveModelRecord,
};

/// Default scalar parameters from `BLOCK DATA EVEDAT` (`evesn2.f:875-906`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EveDefaults {
    /// `UCAP`.
    pub ucap: f64,
    /// `UEPS`.
    pub ueps: f64,
    /// `AN`.
    pub an: f64,
    /// `JZON`.
    pub jzon: usize,
    /// `BM1`.
    pub bm1: f64,
    /// `Rcen`.
    pub rcen: f64,
    /// `BMK`.
    pub bmk: f64,
    /// `RKON`.
    pub rkon: f64,
    /// `PK`.
    pub pk: f64,
    /// `DENSCE`.
    pub densce: f64,
    /// `ANTROP`.
    pub antrop: f64,
    /// `VSTRE`.
    pub vstre: f64,
    /// `IPRINT`.
    pub iprint: i32,
    /// `EPS1`.
    pub eps1: f64,
    /// `EPSD`.
    pub epsd: f64,
    /// `EPSA`.
    pub epsa: f64,
    /// `ITER1`.
    pub iter1: i32,
    /// `ITER2`.
    pub iter2: i32,
    /// `DELTD`.
    pub deltd: f64,
    /// `DELTB`.
    pub deltb: f64,
    /// `DM1`.
    pub dm1: f64,
    /// `DM2`.
    pub dm2: f64,
    /// `PLATO`.
    pub plato: f64,
    /// `CENTR`.
    pub centr: f64,
}

impl Default for EveDefaults {
    fn default() -> Self {
        Self {
            ucap: 1.0,
            ueps: 1.0,
            an: 3.0,
            jzon: MZON,
            bm1: 1.6,
            rcen: 0.0,
            bmk: 1.0,
            rkon: 1.0,
            pk: 0.0,
            densce: 162.55,
            antrop: 0.156_54,
            vstre: 0.5,
            iprint: 2,
            eps1: 1.0e-06,
            epsd: 1.0e-06,
            epsa: 1.0e-06,
            iter1: 20,
            iter2: 20,
            deltd: 0.001,
            deltb: 0.001,
            dm1: 1.0e-02,
            dm2: 1.0e-02,
            plato: 0.4,
            centr: 0.4,
        }
    }
}

/// File manifest read from `eve.1` (`evesn2.f:347-350`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EveFileList {
    /// Parameter file (`Dfile`, typically `sn2.eve`).
    pub data_file: String,
    /// Result log (`Rfile`, typically `res.tst`).
    pub result_file: String,
    /// Binary model file (`Mfile`, typically `mesa.mod`).
    pub model_file: String,
    /// Dummy opacity file (`OpaFile`).
    pub opacity_file: String,
    /// Human-readable density/profile output (`Rhofile`, typically `mesa.rho`).
    pub rho_file: String,
    /// Input hydro profile (`ExtMod`, typically `../../modmake/mesa.hyd`).
    pub hyd_file: String,
    /// Input abundance profile (`CompMod`, typically `../../modmake/mesa.abn`).
    pub abn_file: String,
    /// Output unformatted nickel distribution (`NiDist`, typically `mesa.xni`).
    pub xni_file: String,
}

/// Parsed parameters from `sn2.eve` (`evesn2.f:372-423`).
#[derive(Debug, Clone, PartialEq)]
pub struct Sn2EveParams {
    /// `ANTROP`.
    pub antrop: f64,
    /// `DENSCE`.
    pub densce: f64,
    /// `DCold`.
    pub dcold: f64,
    /// `RBEG` (Rsun).
    pub rbeg: f64,
    /// `CRHO`.
    pub crho: f64,
    /// `RWIND` (Rsun; `<= 0` disables wind).
    pub rwind: f64,
    /// `TpWIND` (K).
    pub tp_wind: f64,
    /// `pWind`.
    pub p_wind: f64,
    /// `Rcen` (Rsun; overwritten by `mesa.hyd` header).
    pub rcen: f64,
    /// `TPROC` (K in file; divided by `UTP` at `evesn2.f:380`).
    pub tproc: f64,
    /// `VSTRE`.
    pub vstre: f64,
    /// `ALPHA`.
    pub alpha: f64,
    /// `BMK` (Msun).
    pub bmk: f64,
    /// `BM1` (Msun; overwritten by `mesa.hyd` header).
    pub bm1: f64,
    /// `AMeveNi`.
    pub am_eve_ni: f64,
    /// `STEP` (`< 0` runs one model).
    pub step: f64,
    /// `expfac`.
    pub expfac: f64,
    /// `velofac`.
    pub velofac: f64,
    /// `rhofac`.
    pub rhofac: f64,
    /// `xnifac`.
    pub xnifac: f64,
    /// `Kadapt` (`5` = foreign ASCII `mesa.hyd`/`mesa.abn`).
    pub kadapt: i32,
    /// `US`.
    pub us: f64,
    /// `TC`.
    pub tc: f64,
    /// `TS`.
    pub ts: f64,
    /// `AMISO`.
    pub amiso: f64,
    /// `GAMT`.
    pub gamt: f64,
    /// `AS`.
    pub as_: f64,
    /// `ZS`.
    pub zs: f64,
    /// `XH`.
    pub xh: f64,
    /// `XHe`.
    pub xhe: f64,
    /// `Depl`.
    pub depl: f64,
    /// `AVERG` (overwritten by `AZ(3)` at `evesn2.f:433`).
    pub averg: f64,
    /// `IWOO`.
    pub iwoo: i32,
    /// `AMZinn`.
    pub amz_inn: f64,
    /// `AMZout`.
    pub amz_out: f64,
    /// `AMHein`.
    pub am_he_inn: f64,
    /// `AMHeout`.
    pub am_he_out: f64,
    /// `BXY`.
    pub bxy: f64,
    /// `IPRINT`.
    pub iprint: i32,
    /// `ITER1`.
    pub iter1: i32,
    /// `ITER2`.
    pub iter2: i32,
    /// `EPS1` (log10 in file).
    pub eps1: f64,
    /// `EPSD` (log10 in file).
    pub epsd: f64,
    /// `EPSA` (log10 in file).
    pub epsa: f64,
    /// `ULGCAP`.
    pub ulg_cap: f64,
    /// `ULGEPS`.
    pub ulg_eps: f64,
    /// `H`.
    pub h: f64,
    /// `DM1`.
    pub dm1: f64,
    /// `DM2`.
    pub dm2: f64,
    /// `PLATO`.
    pub plato: f64,
    /// `CENTR`.
    pub centr: f64,
    /// `DMID`.
    pub dmid: f64,
    /// `MIDDLE`.
    pub middle: f64,
}

/// Hydrodynamic input profile parsed from `mesa.hyd` (`evesn2.f:590-593`).
#[derive(Debug, Clone, PartialEq)]
pub struct MesaHyd {
    /// Start time (s).
    pub time_start: f64,
    /// Zone count (`Nzon`).
    pub nzon: usize,
    /// Inner core mass (Msun, `BM1`).
    pub bm1: f64,
    /// Inner core radius (cm, `Rcen`).
    pub rcen: f64,
    /// Inner zone density (g cm^-3, `rhoCen`).
    pub rho_cen: f64,
    /// Outer radius per zone (cm, length `nzon`).
    pub radius: Vec<f64>,
    /// Density per zone (g cm^-3, length `nzon`).
    pub rho: Vec<f64>,
    /// Temperature per zone (K, length `nzon`).
    pub tmpr: Vec<f64>,
    /// Velocity per zone (cm s^-1, length `nzon`).
    pub veloc: Vec<f64>,
}

/// Abundance input table parsed from `mesa.abn` (`evesn2.f:596-616`).
#[derive(Debug, Clone, PartialEq)]
pub struct MesaAbn {
    /// Raw mass fractions `[zone][0..NATOM]`.
    pub mass_frac: Vec<[f64; NATOM]>,
    /// Raw Ni-56 mass fraction per zone.
    pub xni: Vec<f64>,
}

/// Outputs produced by [`run_eve2`].
#[derive(Debug, Clone)]
pub struct Eve2Outputs {
    /// Formatted `mesa.rho` text bytes.
    pub mesa_rho: Vec<u8>,
    /// Unformatted sequential `mesa.xni` record bytes (`3208` B for `MZON=400`).
    pub mesa_xni: Vec<u8>,
    /// Unformatted sequential `mesa.mod` record bytes (`StradIO('we', ...)`).
    pub mesa_mod: Vec<u8>,
    /// Formatted/list-directed `res.tst` bytes.
    pub res_tst: Vec<u8>,
    /// Formatted/list-directed `test.sn2` bytes.
    pub test_sn2: Vec<u8>,
    /// Photosphere zone index (`JPH`, 1-based Fortran index).
    pub jph: usize,
    /// Photosphere radius in STELLA units (`RPH`).
    pub rph: f64,
    /// Photosphere velocity in STELLA units (`VPH`).
    pub vph: f64,
    /// Photosphere temperature in STELLA units (`TPH`).
    pub tph: f64,
    /// Effective temperature (`TPH * UTP`, K).
    pub teff: f64,
    /// Hydrogen mass diagnostic (`Hmass`, `evesn2.f:437`).
    pub hmass: f64,
}

fn parse_fortran_f64(tok: &str) -> Result<f64, StellaError> {
    let norm = tok.replace(['D', 'd'], "e");
    norm.parse::<f64>().map_err(|err| {
        StellaError::Parse(format!("invalid float literal `{tok}`: {err}"))
    })
}

fn parse_fortran_i32(tok: &str) -> Result<i32, StellaError> {
    tok.parse::<i32>().map_err(|err| {
        StellaError::Parse(format!("invalid integer literal `{tok}`: {err}"))
    })
}

fn strip_quotes(tok: &str) -> String {
    tok.trim().trim_matches('\'').trim_matches('"').to_string()
}

fn next_tokens<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    skip_header: bool,
    what: &str,
) -> Result<Vec<&'a str>, StellaError> {
    if skip_header && lines.next().is_none() {
        return Err(StellaError::Parse(format!(
            "missing header before {what}"
        )));
    }
    let line = lines.next().ok_or_else(|| {
        StellaError::Parse(format!("missing line for {what}"))
    })?;
    Ok(line.split_whitespace().collect())
}

/// Parse `eve.1` (`evesn2.f:347-350`).
///
/// # Errors
/// Returns [`StellaError::Parse`] if the header or 8 file tokens are missing.
pub fn parse_eve_file_list(text: &str) -> Result<EveFileList, StellaError> {
    let mut lines = text.lines();
    let _hdr = lines.next().ok_or_else(|| {
        StellaError::Parse("eve.1 missing header".to_string())
    })?;
    let row = lines.next().ok_or_else(|| {
        StellaError::Parse("eve.1 missing file row".to_string())
    })?;
    let toks: Vec<&str> = row.split_whitespace().collect();
    if toks.len() < 8 {
        return Err(StellaError::Parse(format!(
            "eve.1 expected 8 filenames, got {}",
            toks.len()
        )));
    }
    Ok(EveFileList {
        data_file: strip_quotes(toks[0]),
        result_file: strip_quotes(toks[1]),
        model_file: strip_quotes(toks[2]),
        opacity_file: strip_quotes(toks[3]),
        rho_file: strip_quotes(toks[4]),
        hyd_file: strip_quotes(toks[5]),
        abn_file: strip_quotes(toks[6]),
        xni_file: strip_quotes(toks[7]),
    })
}

/// Parse `sn2.eve` (`evesn2.f:372-423`).
///
/// # Errors
/// Returns [`StellaError::Parse`] on missing lines, bad numbers, or invalid
/// mass fractions (`XZ < 0` or `XZ > 1`, `evesn2.f:404-407`).
#[allow(clippy::too_many_lines)]
pub fn parse_sn2_eve(text: &str) -> Result<Sn2EveParams, StellaError> {
    let mut lines = text.lines();
    let t = next_tokens(&mut lines, true, "ANTROP DENSCE DCold")?;
    if t.len() < 3 {
        return Err(StellaError::Parse("short ANTROP row".to_string()));
    }
    let (antrop, densce, dcold) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
    );

    let t = next_tokens(&mut lines, true, "RBEG CRHO RWIND TpWIND pWind")?;
    if t.len() < 5 {
        return Err(StellaError::Parse("short RBEG row".to_string()));
    }
    let (rbeg, crho, rwind, tp_wind, p_wind) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
        parse_fortran_f64(t[4])?,
    );

    let t = next_tokens(&mut lines, true, "Rcen")?;
    let rcen =
        parse_fortran_f64(t.first().ok_or_else(|| {
            StellaError::Parse("short Rcen row".to_string())
        })?)?;

    let t = next_tokens(&mut lines, true, "TPROC")?;
    let tproc =
        parse_fortran_f64(t.first().ok_or_else(|| {
            StellaError::Parse("short TPROC row".to_string())
        })?)?;

    let t = next_tokens(&mut lines, true, "VSTRE")?;
    let vstre =
        parse_fortran_f64(t.first().ok_or_else(|| {
            StellaError::Parse("short VSTRE row".to_string())
        })?)?;

    let t = next_tokens(&mut lines, true, "ALPHA")?;
    let alpha =
        parse_fortran_f64(t.first().ok_or_else(|| {
            StellaError::Parse("short ALPHA row".to_string())
        })?)?;

    let t = next_tokens(&mut lines, true, "BMK BM1 AMeveNi")?;
    if t.len() < 3 {
        return Err(StellaError::Parse("short BMK row".to_string()));
    }
    let (bmk, bm1, am_eve_ni) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
    );

    let t = next_tokens(&mut lines, true, "STEP")?;
    let step =
        parse_fortran_f64(t.first().ok_or_else(|| {
            StellaError::Parse("short STEP row".to_string())
        })?)?;

    let t = next_tokens(&mut lines, true, "expfac velofac rhofac xnifac")?;
    if t.len() < 4 {
        return Err(StellaError::Parse("short expfac row".to_string()));
    }
    let (expfac, velofac, rhofac, xnifac) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
    );

    let t = next_tokens(&mut lines, true, "Kadapt")?;
    let kadapt =
        parse_fortran_i32(t.first().ok_or_else(|| {
            StellaError::Parse("short Kadapt row".to_string())
        })?)?;

    let t = next_tokens(&mut lines, true, "US")?;
    let us = parse_fortran_f64(
        t.first()
            .ok_or_else(|| StellaError::Parse("short US row".to_string()))?,
    )?;

    let t = next_tokens(&mut lines, true, "TC TS")?;
    if t.len() < 2 {
        return Err(StellaError::Parse("short TC TS row".to_string()));
    }
    let (tc, ts) = (parse_fortran_f64(t[0])?, parse_fortran_f64(t[1])?);

    let t = next_tokens(&mut lines, true, "AMISO GAMT")?;
    if t.len() < 2 {
        return Err(StellaError::Parse("short AMISO GAMT row".to_string()));
    }
    let (amiso, gamt) = (parse_fortran_f64(t[0])?, parse_fortran_f64(t[1])?);

    let t = next_tokens(&mut lines, true, "AS ZS")?;
    if t.len() < 2 {
        return Err(StellaError::Parse("short AS ZS row".to_string()));
    }
    let (as_, zs) = (parse_fortran_f64(t[0])?, parse_fortran_f64(t[1])?);

    let t = next_tokens(&mut lines, true, "XH XHe Depl")?;
    if t.len() < 3 {
        return Err(StellaError::Parse("short XH XHe Depl row".to_string()));
    }
    let (xh, xhe, depl) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
    );
    let xz = 1.0 - xh - xhe;
    if !(0.0..=1.0).contains(&xz) {
        return Err(StellaError::Parse(format!(
            "EVEnew Wrong XH, Xhe: XZ={xz}"
        )));
    }

    let t = next_tokens(&mut lines, true, "AVERG IWOO")?;
    if t.len() < 2 {
        return Err(StellaError::Parse("short AVERG IWOO row".to_string()));
    }
    let (averg, iwoo) = (parse_fortran_f64(t[0])?, parse_fortran_i32(t[1])?);

    let t = next_tokens(&mut lines, true, "AMZinn AMZout AMHein AMHeout BXY")?;
    if t.len() < 5 {
        return Err(StellaError::Parse("short AMZinn row".to_string()));
    }
    let (amz_inn, amz_out, am_he_inn, am_he_out, bxy) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
        parse_fortran_f64(t[4])?,
    );

    let t = next_tokens(&mut lines, true, "IPRINT")?;
    let iprint =
        parse_fortran_i32(t.first().ok_or_else(|| {
            StellaError::Parse("short IPRINT row".to_string())
        })?)?;

    let t = next_tokens(&mut lines, true, "ITER1 ITER2")?;
    if t.len() < 2 {
        return Err(StellaError::Parse("short ITER row".to_string()));
    }
    let (iter1, iter2) = (parse_fortran_i32(t[0])?, parse_fortran_i32(t[1])?);

    let t = next_tokens(&mut lines, true, "EPS1 EPSD EPSA")?;
    if t.len() < 3 {
        return Err(StellaError::Parse("short EPS row".to_string()));
    }
    let (eps1, epsd, epsa) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
    );

    let t = next_tokens(&mut lines, true, "ULGCAP ULGEPS")?;
    if t.len() < 2 {
        return Err(StellaError::Parse("short ULGCAP row".to_string()));
    }
    let (ulg_cap, ulg_eps) =
        (parse_fortran_f64(t[0])?, parse_fortran_f64(t[1])?);

    let t = next_tokens(&mut lines, true, "H")?;
    let h = parse_fortran_f64(
        t.first()
            .ok_or_else(|| StellaError::Parse("short H row".to_string()))?,
    )?;

    let t = next_tokens(&mut lines, true, "DM1 DM2 PLATO CENTR DMID MIDDLE")?;
    if t.len() < 6 {
        return Err(StellaError::Parse("short DM1 row".to_string()));
    }
    let (dm1, dm2, plato, centr, dmid, middle) = (
        parse_fortran_f64(t[0])?,
        parse_fortran_f64(t[1])?,
        parse_fortran_f64(t[2])?,
        parse_fortran_f64(t[3])?,
        parse_fortran_f64(t[4])?,
        parse_fortran_f64(t[5])?,
    );

    Ok(Sn2EveParams {
        antrop,
        densce,
        dcold,
        rbeg,
        crho,
        rwind,
        tp_wind,
        p_wind,
        rcen,
        tproc,
        vstre,
        alpha,
        bmk,
        bm1,
        am_eve_ni,
        step,
        expfac,
        velofac,
        rhofac,
        xnifac,
        kadapt,
        us,
        tc,
        ts,
        amiso,
        gamt,
        as_,
        zs,
        xh,
        xhe,
        depl,
        averg,
        iwoo,
        amz_inn,
        amz_out,
        am_he_inn,
        am_he_out,
        bxy,
        iprint,
        iter1,
        iter2,
        eps1,
        epsd,
        epsa,
        ulg_cap,
        ulg_eps,
        h,
        dm1,
        dm2,
        plato,
        centr,
        dmid,
        middle,
    })
}

/// Parse `mesa.hyd` (`evesn2.f:590-593`).
///
/// # Errors
/// Returns [`StellaError::Parse`] if header or zone rows are malformed or
/// `nzon != MZON`.
pub fn parse_mesa_hyd(text: &str) -> Result<MesaHyd, StellaError> {
    let mut lines = text.lines();
    let hdr_toks: Vec<&str> = lines
        .next()
        .ok_or_else(|| StellaError::Parse("mesa.hyd is empty".to_string()))?
        .split_whitespace()
        .collect();
    if hdr_toks.len() < 5 {
        return Err(StellaError::Parse(format!(
            "mesa.hyd header expected 5 tokens, got {}",
            hdr_toks.len()
        )));
    }
    let time_start = parse_fortran_f64(hdr_toks[0])?;
    let nzon =
        usize::try_from(parse_fortran_i32(hdr_toks[1])?).map_err(|_| {
            StellaError::Parse(format!("invalid nzon `{}`", hdr_toks[1]))
        })?;
    if nzon == 0 || nzon > MZON {
        return Err(StellaError::Parse(format!(
            "mesa.hyd nzon={nzon} outside 1..={MZON}"
        )));
    }
    let bm1 = parse_fortran_f64(hdr_toks[2])?;
    let rcen = parse_fortran_f64(hdr_toks[3])?;
    let rho_cen = parse_fortran_f64(hdr_toks[4])?;

    let mut radius = Vec::with_capacity(nzon);
    let mut rho = Vec::with_capacity(nzon);
    let mut tmpr = Vec::with_capacity(nzon);
    let mut veloc = Vec::with_capacity(nzon);
    for j in 0..nzon {
        let line = lines.next().ok_or_else(|| {
            StellaError::Parse(format!("mesa.hyd truncated at zone {}", j + 1))
        })?;
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 8 {
            return Err(StellaError::Parse(format!(
                "mesa.hyd zone {} expected >= 8 columns, got {}",
                j + 1,
                toks.len()
            )));
        }
        radius.push(parse_fortran_f64(toks[2])?);
        rho.push(parse_fortran_f64(toks[3])?);
        tmpr.push(parse_fortran_f64(toks[4])?);
        veloc.push(parse_fortran_f64(toks[5])?);
    }
    Ok(MesaHyd {
        time_start,
        nzon,
        bm1,
        rcen,
        rho_cen,
        radius,
        rho,
        tmpr,
        veloc,
    })
}

/// Parse `mesa.abn` (`evesn2.f:596-597`).
///
/// # Errors
/// Returns [`StellaError::Parse`] if rows are truncated or malformed.
pub fn parse_mesa_abn(text: &str, nzon: usize) -> Result<MesaAbn, StellaError> {
    let mut lines = text.lines();
    let mut mass_frac = Vec::with_capacity(nzon);
    let mut xni = Vec::with_capacity(nzon);
    for j in 0..nzon {
        let line = lines.next().ok_or_else(|| {
            StellaError::Parse(format!("mesa.abn truncated at zone {}", j + 1))
        })?;
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 4 + NATOM + 1 {
            return Err(StellaError::Parse(format!(
                "mesa.abn zone {} expected >= {} columns, got {}",
                j + 1,
                4 + NATOM + 1,
                toks.len()
            )));
        }
        let mut row = [0.0_f64; NATOM];
        for (k, slot) in row.iter_mut().enumerate() {
            *slot = parse_fortran_f64(toks[4 + k])?;
        }
        let ni = parse_fortran_f64(toks[4 + NATOM])?;
        mass_frac.push(row);
        xni.push(ni);
    }
    Ok(MesaAbn { mass_frac, xni })
}

fn fmt_stmt(
    fmt: &FortranFormat,
    values: &[FortranValue<'_>],
) -> Result<String, StellaError> {
    let recs = fmt
        .write_statement(values)
        .map_err(|err| StellaError::Io(format!("format error: {err}")))?;
    Ok(recs.join("\n"))
}

fn fmt_list(values: &[FortranValue<'_>]) -> Result<String, StellaError> {
    write_list_directed(values, true)
        .map_err(|err| StellaError::Io(format!("list-directed error: {err}")))
}

/// Run STELLA `eve2` (`stella/eve/evesn2.f:347-868`) in memory.
///
/// Supports the `Kadapt = 5`, `RWIND <= 0`, `STEP < 0` configuration used by
/// `star/test_suite/ccsn_IIp`. Other modes return [`StellaError::Unsupported`].
///
/// # Errors
/// Returns [`StellaError`] on parse errors, unsupported branches, EOS
/// non-convergence, or formatting/encoding errors.
#[allow(clippy::too_many_lines)]
pub fn run_eve2(
    params: &Sn2EveParams,
    hyd_text: &str,
    abn_text: &str,
) -> Result<Eve2Outputs, StellaError> {
    let kadapt_abs = params.kadapt.abs();
    if kadapt_abs != 5 {
        return Err(StellaError::Unsupported(format!(
            "eve2 Kadapt={} is outside S1a scope (ccsn_IIp uses Kadapt=5, evesn2.f:510-554; #2197)",
            params.kadapt
        )));
    }
    if params.rwind > 0.0 {
        return Err(StellaError::Unsupported(
            "eve2 RWIND > 0 wind branch prompts on stdin and is outside S1a scope (evesn2.f:675-770; #2197)"
                .to_string(),
        ));
    }
    if params.step > 0.0 {
        return Err(StellaError::Unsupported(
            "eve2 STEP > 0 sequence mode is outside S1a scope (evesn2.f:663-664; #2197)"
                .to_string(),
        ));
    }

    let hyd = parse_mesa_hyd(hyd_text)?;
    let nzon = hyd.nzon;
    let abn = parse_mesa_abn(abn_text, nzon)?;
    let units = StellaUnits::from_log_scales(params.ulg_cap, params.ulg_eps);

    let xz = 1.0 - params.xh - params.xhe;
    if !(0.0..=1.0).contains(&xz) {
        return Err(StellaError::Parse(format!(
            "EVEnew Wrong XH, Xhe: XZ={xz}"
        )));
    }
    // `IndAbun` is initialized to all 1s (`evesn2.f:346`), so `i3 = 3` (1-based).
    // Note: `XYZA = xz / AZ[2] + xa + ya` (`evesn2.f:436`) is overwritten by
    // `CALL URSOSZ` (`evesn2.f:800`) before `mesa.mod` is written (`:851`).
    let xa = params.xh;
    let ya = params.xhe / 4.0;
    let hmass = (params.bmk - params.bm1)
        * (params.bxy
            * params.xh
            * f64::midpoint(params.amz_inn, params.amz_out)
            + params.xh
                * (1.0 - f64::midpoint(params.amz_inn, params.amz_out)));

    let mut res_tst = String::new();
    let _ = writeln!(
        res_tst,
        "{}",
        fmt_list(&[FortranValue::Str("DM2="), FortranValue::Real(params.dm2)])?
    );
    let _ = writeln!(
        res_tst,
        "{}",
        fmt_list(&[FortranValue::Str(" Hmass="), FortranValue::Real(hmass)])?
    );

    let mut test_sn2 = String::new();
    let _ = writeln!(
        test_sn2,
        "{}",
        fmt_list(&[
            FortranValue::Str(" Rbeg "),
            FortranValue::Real(params.rbeg),
            FortranValue::Str(" Mzon "),
            FortranValue::Int(i64::try_from(MZON).unwrap_or(400)),
            FortranValue::Str(" Rce "),
            FortranValue::Real(0.0),
            FortranValue::Str(" Rsol "),
            FortranValue::Real(R_SOL),
            FortranValue::Str(" UR "),
            FortranValue::Real(units.ur),
            FortranValue::Str("Densce ="),
            FortranValue::Real(params.densce),
        ])?
    );

    // Load abundances and normalize (`evesn2.f:596-616`).
    let mut yabun = vec![[0.0_f64; NATOM]; MZON];
    let mut xnifor = vec![0.0_f64; MZON];
    for j in 0..nzon {
        let mut ni = (params.xnifac * abn.xni[j]).max(1.0e-6);
        let restfac = 1.0_f64;
        for k in 0..NATOM {
            let raw = abn.mass_frac[j][k];
            yabun[j][k] = if k == NATOM - 2 {
                (restfac * raw + ni) / AZ[k]
            } else {
                restfac * raw / AZ[k]
            };
        }
        let mut sum = 0.0_f64;
        for k in 0..NATOM {
            sum += yabun[j][k] * AZ[k];
        }
        for val in &mut yabun[j] {
            *val /= sum;
        }
        ni /= sum;
        xnifor[j] = ni;
    }

    // Scale hydro profile into STELLA units (`evesn2.f:618-629`).
    let mut radius = vec![0.0_f64; MZON + 2];
    let mut tmpr = vec![0.0_f64; MZON + 2];
    let mut veloc = vec![0.0_f64; MZON + 2];
    let mut rho_eve = vec![0.0_f64; MZON + 2];
    radius[..nzon].copy_from_slice(&hyd.radius[..nzon]);
    tmpr[..nzon].copy_from_slice(&hyd.tmpr[..nzon]);
    veloc[..nzon].copy_from_slice(&hyd.veloc[..nzon]);
    rho_eve[..nzon].copy_from_slice(&hyd.rho[..nzon]);
    if nzon >= 2 {
        veloc[0] = veloc[1] * radius[0] / radius[1];
    }
    let expfac3 = params.expfac * params.expfac * params.expfac;
    let t_floor = 2.0e3 / UTP;
    let u_vel = units.ur / units.utime;
    for k in (0..nzon).rev() {
        radius[k] = params.expfac * radius[k] / units.ur;
        tmpr[k] = (tmpr[k] / UTP / params.expfac).max(t_floor);
        veloc[k] = params.velofac * veloc[k] / u_vel;
        rho_eve[k] = params.rhofac * rho_eve[k] / URHO / expfac3;
    }
    let rho_cen = params.rhofac * hyd.rho_cen / URHO / expfac3;
    let bm1 = hyd.bm1 / units.um;
    let rcen = hyd.rcen / units.ur;
    let amini = bm1;

    // Zone masses and `test.sn2` dump (`evesn2.f:630-650`).
    let fmt_sn2_row = FortranFormat::parse_statement(
        "(1x,a,i4,1p,4(1x,a,e10.3))",
    )
    .map_err(|err| StellaError::Io(format!("fmt parse error: {err}")))?;
    let mut dm = [0.0_f64; MZON];
    let mut am = [0.0_f64; MZON];
    for k in 0..nzon {
        let r3 = radius[k] * radius[k] * radius[k];
        dm[k] = if k != 0 {
            let rm3 = radius[k - 1] * radius[k - 1] * radius[k - 1];
            (r3 - rm3) * rho_eve[k] / 3.0
        } else {
            let rc3 = rcen * rcen * rcen;
            (r3 - rc3) * rho_cen / 3.0
        };
        if dm[k] < 0.0 {
            return Err(StellaError::Parse(format!(
                "negative DM(K) at K={}: dm={}",
                k + 1,
                dm[k]
            )));
        }
        am[k] = if k != 0 {
            am[k - 1] + dm[k]
        } else {
            dm[k] + amini
        };
        let line = fmt_stmt(
            &fmt_sn2_row,
            &[
                FortranValue::Str(" K ="),
                FortranValue::Int(i64::try_from(k + 1).unwrap_or(0)),
                FortranValue::Str(" AM(K)*UM ="),
                FortranValue::Real(am[k] * units.um),
                FortranValue::Str(" DM(K)*UM ="),
                FortranValue::Real(dm[k] * units.um),
                FortranValue::Str(" Radius(K)*UR ="),
                FortranValue::Real(radius[k] * units.ur),
                FortranValue::Str(" RHOeve(K)="),
                FortranValue::Real(rho_eve[k]),
            ],
        )?;
        let _ = writeln!(test_sn2, "{line}");
    }
    let dmout = 0.5 * dm[MZON - 1];
    let amout = am[MZON - 1] + dmout;

    let _ = writeln!(
        res_tst,
        "{}",
        fmt_list(&[FortranValue::Str(
            " ANTROP          DENSCE          DENSCE-old"
        )])?
    );
    let _ = writeln!(
        res_tst,
        "{}",
        fmt_list(&[
            FortranValue::Real(params.antrop),
            FortranValue::Real(params.densce),
            FortranValue::Real(params.densce),
        ])?
    );
    let _ = writeln!(res_tst, "{}", fmt_list(&[FortranValue::Str("  Rbeg")])?);
    let _ =
        writeln!(res_tst, "{}", fmt_list(&[FortranValue::Real(params.rbeg)])?);

    let factdm = -1.0e-03_f64;
    let _ = writeln!(
        test_sn2,
        "{}",
        fmt_list(&[FortranValue::Str("factdm ="), FortranValue::Real(factdm)])?
    );

    // Build state arrays (`evesn2.f:771-790`).
    let mut ry = [0.0_f64; MZON];
    let mut uy = [0.0_f64; MZON];
    let mut ty = [0.0_f64; MZON];
    let mut y = vec![0.0_f64; nzon * 3];
    for k in 0..MZON {
        ry[k] = radius[k];
        uy[k] = veloc[k];
        ty[k] = tmpr[k];
        if k < nzon {
            y[k] = ry[k];
            y[k + MZON] = uy[k];
            y[k + 2 * MZON] = ty[k];
        }
    }
    let mut rho = [0.0_f64; MZON];
    rho[0] = 3.0 * dm[0] / (ry[0] * ry[0] * ry[0] - rcen * rcen * rcen);
    for i in 1..MZON {
        let r3 = ry[i] * ry[i] * ry[i];
        let rm3 = ry[i - 1] * ry[i - 1] * ry[i - 1];
        rho[i] = 3.0 * dm[i] / (r3 - rm3);
    }

    // Photosphere integration loop (`evesn2.f:791-820`).
    let mut tau = [0.0_f64; MZON + 1];
    let mut eos = EosState {
        rad_p: true,
        chem: 1.0,
        lst: 0,
        ..EosState::default()
    };
    let fmt_i_pl_tp = FortranFormat::parse_statement("(a,i4,2(a,1p,e12.4))")
        .map_err(|err| StellaError::Io(format!("fmt parse error: {err}")))?;
    let fmt_two_e12 = FortranFormat::parse_statement("(2(a,1p,e12.4))")
        .map_err(|err| StellaError::Io(format!("fmt parse error: {err}")))?;
    let fmt_alpha_teff = FortranFormat::parse_statement("(2(A,1P,G12.5))")
        .map_err(|err| StellaError::Io(format!("fmt parse error: {err}")))?;

    let mut idx = MZON; // 1-based Fortran `I`
    tau[idx - 1] = 0.0;
    while (idx > 1 && tau[idx - 1] < 0.64) || idx > MZON - 2 {
        eos.yat = yabun[idx - 1];
        eos.pl = rho[idx - 1];
        eos.tp = ty[idx - 1];
        let line = fmt_stmt(
            &fmt_i_pl_tp,
            &[
                FortranValue::Str(" I="),
                FortranValue::Int(i64::try_from(idx).unwrap_or(0)),
                FortranValue::Str("  pl="),
                FortranValue::Real(eos.pl),
                FortranValue::Str("   Tp="),
                FortranValue::Real(eos.tp),
            ],
        )?;
        let _ = writeln!(res_tst, "{line}");
        ursosz(&mut eos)?;
        let _ = writeln!(
            res_tst,
            "{}",
            fmt_list(&[FortranValue::Str(" After Ursos")])?
        );
        opacit(&mut eos);
        tau[idx - 2] = tau[idx - 1]
            + (ry[idx - 1] - ry[idx - 2])
                * eos.cappa
                * eos.pl
                * (units.ur * URHO);
        let line = fmt_stmt(
            &fmt_two_e12,
            &[
                FortranValue::Str(" TAU="),
                FortranValue::Real(tau[idx - 2]),
                FortranValue::Str("  Ry(I)="),
                FortranValue::Real(ry[idx - 1]),
            ],
        )?;
        let _ = writeln!(res_tst, "{line}");
        idx -= 1;
    }

    let jph = idx;
    let rph = ry[idx]
        + (ry[idx - 1] - ry[idx]) / (tau[idx - 1] - tau[idx])
            * (0.64 - tau[idx]);
    let vph = uy[idx]
        + (uy[idx - 1] - uy[idx]) / (tau[idx - 1] - tau[idx])
            * (0.64 - tau[idx]);
    let mut wtph = (0.64 - f64::midpoint(tau[idx], tau[idx + 1]))
        / (0.5 * (tau[idx - 1] - tau[idx + 1]));
    let t1_4 = ty[idx] * ty[idx] * ty[idx] * ty[idx];
    let t2_4 = ty[idx + 1] * ty[idx + 1] * ty[idx + 1] * ty[idx + 1];
    let mut tph4 = t1_4 * wtph + t2_4 * (1.0 - wtph);
    let _ = writeln!(
        res_tst,
        "{}",
        fmt_stmt(
            &fmt_two_e12,
            &[
                FortranValue::Str(" 1 wtph="),
                FortranValue::Real(wtph),
                FortranValue::Str(" Tph4="),
                FortranValue::Real(tph4),
            ],
        )?
    );
    if f64::midpoint(tau[idx], tau[idx + 1]) > 0.64 {
        wtph = 0.0;
    }
    tph4 = t1_4 * wtph + t2_4 * (1.0 - wtph);
    let _ = writeln!(
        res_tst,
        "{}",
        fmt_stmt(
            &fmt_two_e12,
            &[
                FortranValue::Str(" 2 wtph="),
                FortranValue::Real(wtph),
                FortranValue::Str(" Tph4="),
                FortranValue::Real(tph4),
            ],
        )?
    );
    let tph = pow_rn(tph4, 0.25);
    let teff = tph * UTP;
    let _ = writeln!(
        res_tst,
        "{}",
        fmt_stmt(
            &fmt_alpha_teff,
            &[
                FortranValue::Str(" ALPHA="),
                FortranValue::Real(params.alpha),
                FortranValue::Str("   TEFF="),
                FortranValue::Real(teff),
            ],
        )?
    );

    // Unformatted `mesa.xni` (`evesn2.f:832-834`).
    let mut xni_payload = Vec::with_capacity(MZON * 8);
    for &val in xnifor.iter().take(MZON) {
        xni_payload.extend_from_slice(&val.to_le_bytes());
    }
    let mesa_xni = encode_fortran_record(&xni_payload)?;

    // Unformatted `mesa.mod` (`StradIO('we', ...)`, `evesn2.f:835-851`).
    let t_start = hyd.time_start * params.expfac / units.utime;
    let radbeg = radius[nzon - 1] * units.ur / R_SOL;
    let model_rec = EveModelRecord {
        t: t_start,
        nstep: 0,
        ktail: 120,
        nzon: i32::try_from(nzon).unwrap_or(400),
        nqused: 0,
        krad: 0,
        ncnd: 0,
        nfrus: 0,
        nreg: [3; MZON],
        xa,
        ya,
        // `CALL URSOSZ` overwrites `COMMON /ABUND/ XYZA` with the last
        // photosphere-loop zone's molar sum (`sahaz.f`, `evesn2.f:800,851`).
        xyza: eos.xyza,
        eko: 0.0,
        radbeg,
        rce: rcen,
        elost: 0.0,
        ulg_cap: units.ulg_cap,
        ulg_eps: units.ulg_eps,
        ulg_p: units.ulg_p,
        ulg_v: units.ulg_v,
        ulg_e: units.ulg_e,
        uepri: units.uepri,
        utime: units.utime,
        up: units.up,
        upi: units.upi,
        ue: units.ue,
        uei: units.uei,
        ck1: units.ck1,
        ck2: units.ck2,
        cfr: units.cfr,
        cra_old: units.cra_old,
        um: units.um,
        uv: units.uv,
        urm: units.urm,
        dm,
        am,
        dmin: 0.0,
        amini,
        dmout,
        amout,
        yabun: yabun.clone(),
        y,
    };
    let mesa_mod = write_eve_model_bytes(&model_rec)?;

    // Formatted `mesa.rho` (`evesn2.f:852-866`).
    let mut mesa_rho = String::new();
    let fmt_hdr1 = FortranFormat::parse_statement("(2A,15(11X,A2))")
        .map_err(|err| StellaError::Io(format!("fmt parse error: {err}")))?;
    let mut hdr_vals: Vec<FortranValue<'_>> = vec![
        FortranValue::Str(
            "     zone    mass       lg r        lg(Tp)       lg(rho)",
        ),
        FortranValue::Str("    u          Ni "),
    ];
    for label in CHAMES_EVE {
        hdr_vals.push(FortranValue::Str(label));
    }
    let _ = writeln!(mesa_rho, "{}", fmt_stmt(&fmt_hdr1, &hdr_vals)?);

    let fmt_hdr2 = FortranFormat::parse_statement("(i6,1p,g15.4)")
        .map_err(|err| StellaError::Io(format!("fmt parse error: {err}")))?;
    let _ = writeln!(
        mesa_rho,
        "{}",
        fmt_stmt(
            &fmt_hdr2,
            &[
                FortranValue::Int(i64::try_from(nzon).unwrap_or(400)),
                FortranValue::Real(t_start * units.utime),
            ],
        )?
    );

    let fmt_rho_row = FortranFormat::parse_statement("(i4,1p,22e13.4)")
        .map_err(|err| StellaError::Io(format!("fmt parse error: {err}")))?;
    let mut totmass = [0.0_f64; NATOM + 1];
    for km in 0..nzon {
        let mut row_vals = Vec::with_capacity(22);
        row_vals.push(FortranValue::Int(i64::try_from(km + 1).unwrap_or(0)));
        row_vals.push(FortranValue::Real(am[km] * units.um));
        row_vals.push(FortranValue::Real(
            log10_rn(ry[km].max(1.0e-100)) + crate::constants::ULGR,
        ));
        row_vals.push(FortranValue::Real(
            log10_rn(ty[km].max(1.0e-100)) + units.ulg_tp,
        ));
        row_vals.push(FortranValue::Real(
            log10_rn(rho[km].max(1.0e-100)) + units.ulg_pl,
        ));
        row_vals.push(FortranValue::Real(uy[km] * units.ur / units.utime));
        row_vals.push(FortranValue::Real(log10_rn(xnifor[km].max(1.0e-15))));
        for j in 0..NATOM {
            row_vals.push(FortranValue::Real(log10_rn(
                (yabun[km][j] * AZ[j]).max(1.0e-15),
            )));
            totmass[j] += yabun[km][j] * AZ[j] * dm[km] * units.um;
        }
        totmass[NATOM] += xnifor[km] * dm[km] * units.um;
        let _ = writeln!(mesa_rho, "{}", fmt_stmt(&fmt_rho_row, &row_vals)?);
    }

    let fmt_foot = FortranFormat::parse_statement("('#',65x,16f13.5)")
        .map_err(|err| StellaError::Io(format!("fmt parse error: {err}")))?;
    let mut foot_vals = Vec::with_capacity(NATOM + 1);
    foot_vals.push(FortranValue::Real(totmass[NATOM]));
    for &m in &totmass[..NATOM] {
        foot_vals.push(FortranValue::Real(m));
    }
    let _ = writeln!(mesa_rho, "{}", fmt_stmt(&fmt_foot, &foot_vals)?);

    Ok(Eve2Outputs {
        mesa_rho: mesa_rho.into_bytes(),
        mesa_xni,
        mesa_mod,
        res_tst: res_tst.into_bytes(),
        test_sn2: test_sn2.into_bytes(),
        jph,
        rph,
        vph,
        tph,
        teff,
        hmass,
    })
}
