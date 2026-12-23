// SPDX-License-Identifier: GPL-3.0-or-later
//! Unformatted STELLA model I/O from `stella/src/stradio.f:1-281` (`#172`).
//!
//! `eve2` invokes `StradIO('we', 9, Mfile)` (`evesn2.f:851`) to emit the
//! unformatted sequential Fortran record consumed by `xronfict` and
//! `xstella6_mesa` (`stradio.f:209-219`). This module implements the exact
//! little-endian gfortran sequential record layout for `'we'` (write) and
//! `'rm'`/`'we'` round-tripping, and rejects unknown modes explicitly
//! (`stradio.f:276-278`).

use crate::constants::{MZON, NATOM, NVARS};
use crate::error::StellaError;

/// Mode selectors accepted by `SUBROUTINE StradIO` (`stradio.f:121-278`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StradIoMode {
    /// Read initial model (`'rm'` / `'RM'`).
    ReadModel,
    /// Read continuation model (`'cm'` / `'CM'`).
    ReadContinuation,
    /// Read-continue no-op (`'rc'` / `'RC'`).
    ReadContinueNoop,
    /// Write continuation model (`'wm'` / `'WM'`).
    WriteContinuation,
    /// Write curve/deposit/flux files (`'wc'` / `'WC'`).
    WriteCurves,
    /// Write initial `eve2` model (`'we'` / `'WE'`).
    WriteEveModel,
    /// Stream read model (`'sm'` / `'SM'`).
    StreamReadModel,
    /// Stream read curve (`'sc'` / `'SC'`).
    StreamReadCurve,
    /// Stream read deposition (`'sd'` / `'SD'`).
    StreamReadDeposit,
    /// Stream read flux (`'sf'` / `'SF'`).
    StreamReadFlux,
}

impl StradIoMode {
    /// Parse a 2-character Fortran `StradIO` mode selector (case-insensitive).
    ///
    /// # Errors
    /// Returns [`StellaError::UnknownStradIoMode`] for any unrecognized mode
    /// (`stradio.f:276-278`).
    pub fn parse(mode: &str) -> Result<Self, StellaError> {
        match mode.to_ascii_lowercase().as_str() {
            "rm" => Ok(Self::ReadModel),
            "cm" => Ok(Self::ReadContinuation),
            "rc" => Ok(Self::ReadContinueNoop),
            "wm" => Ok(Self::WriteContinuation),
            "wc" => Ok(Self::WriteCurves),
            "we" => Ok(Self::WriteEveModel),
            "sm" => Ok(Self::StreamReadModel),
            "sc" => Ok(Self::StreamReadCurve),
            "sd" => Ok(Self::StreamReadDeposit),
            "sf" => Ok(Self::StreamReadFlux),
            _ => Err(StellaError::UnknownStradIoMode(mode.to_string())),
        }
    }
}

/// Exact payload written by `StradIO('we', ...)` (`stradio.f:217-218`).
///
/// Field order matches the Fortran unformatted `WRITE(Lunit)` list verbatim.
#[derive(Debug, Clone, PartialEq)]
pub struct EveModelRecord {
    /// Dimensionless time `t`.
    pub t: f64,
    /// Step count `NSTEP`.
    pub nstep: i32,
    /// Tail zone parameter `KTAIL`.
    pub ktail: i32,
    /// Active zone count `NZON`.
    pub nzon: i32,
    /// Last BDF order `NQUSED`.
    pub nqused: i32,
    /// Radiative zone count `KRAD`.
    pub krad: i32,
    /// Conduction/diffusion boundary index `NCND`.
    pub ncnd: i32,
    /// Active frequency count `NFRUS`.
    pub nfrus: i32,
    /// Zone regime array `NREG(1..MZON)`.
    pub nreg: [i32; MZON],
    /// Hydrogen mass fraction `XA`.
    pub xa: f64,
    /// Helium molar abundance `YA`.
    pub ya: f64,
    /// Total molar abundance `XYZA`.
    pub xyza: f64,
    /// Initial kinetic energy `EKO`.
    pub eko: f64,
    /// Initial radius in solar radii `RADBEG`.
    pub radbeg: f64,
    /// Inner core radius `Rce`.
    pub rce: f64,
    /// Cumulative lost energy `ELOST`.
    pub elost: f64,
    /// Log10 opacity unit `ULGCAP`.
    pub ulg_cap: f64,
    /// Log10 energy-loss unit `ULGEPS`.
    pub ulg_eps: f64,
    /// Log10 pressure unit `ULGP`.
    pub ulg_p: f64,
    /// Log10 velocity unit `ULGV`.
    pub ulg_v: f64,
    /// Log10 energy unit `ULGE`.
    pub ulg_e: f64,
    /// Energy print unit `UEPRI`.
    pub uepri: f64,
    /// Time unit `UTIME` (s).
    pub utime: f64,
    /// Pressure scale `UP`.
    pub up: f64,
    /// Inverse pressure scale `UPI`.
    pub upi: f64,
    /// Energy scale `UE`.
    pub ue: f64,
    /// Inverse energy scale `UEI`.
    pub uei: f64,
    /// Radiation constant `CK1`.
    pub ck1: f64,
    /// Heating constant `CK2`.
    pub ck2: f64,
    /// Diffusion factor `CFR`.
    pub cfr: f64,
    /// Previous opacity factor `CRAOLD`.
    pub cra_old: f64,
    /// Mass unit `UM` (Msun).
    pub um: f64,
    /// Velocity unit `UV` (cm s^-1).
    pub uv: f64,
    /// Radius unit in solar radii `URM`.
    pub urm: f64,
    /// Zone masses `DM(1..MZON)`.
    pub dm: [f64; MZON],
    /// Cumulative masses `AM(1..MZON)`.
    pub am: [f64; MZON],
    /// Minimum zone mass `DMIN`.
    pub dmin: f64,
    /// Inner core mass `AMINI`.
    pub amini: f64,
    /// Outer boundary zone mass `DMOUT`.
    pub dmout: f64,
    /// Outer boundary mass `AMOUT`.
    pub amout: f64,
    /// Molar abundances `YABUN(1..NATOM, 1..MZON)` stored column-major as
    /// `[zone][atom]` matching Fortran memory layout (length `MZON`).
    pub yabun: Vec<[f64; NATOM]>,
    /// Primary state slice `Y(1..NZON*NVARS + 2*KRAD, 1)`.
    pub y: Vec<f64>,
}

/// Serialize one unformatted sequential Fortran record with 4-byte LE markers.
///
/// # Errors
/// Returns [`StellaError::Io`] if `payload` exceeds `i32::MAX` bytes.
pub fn encode_fortran_record(payload: &[u8]) -> Result<Vec<u8>, StellaError> {
    let len = i32::try_from(payload.len()).map_err(|_| {
        StellaError::Io(format!(
            "record length {} exceeds 4-byte gfortran marker limit",
            payload.len()
        ))
    })?;
    let marker = len.to_le_bytes();
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&marker);
    out.extend_from_slice(payload);
    out.extend_from_slice(&marker);
    Ok(out)
}

/// Read one unformatted sequential Fortran record with 4-byte LE markers.
///
/// # Errors
/// Returns [`StellaError::Io`] if markers are truncated or mismatched.
pub fn decode_fortran_record(bytes: &[u8]) -> Result<&[u8], StellaError> {
    if bytes.len() < 8 {
        return Err(StellaError::Io(
            "fortran sequential record shorter than 8-byte markers".to_string(),
        ));
    }
    let head = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let tail = i32::from_le_bytes([
        bytes[bytes.len() - 4],
        bytes[bytes.len() - 3],
        bytes[bytes.len() - 2],
        bytes[bytes.len() - 1],
    ]);
    if head < 0 || head != tail {
        return Err(StellaError::Io(format!(
            "mismatched fortran record markers: head={head}, tail={tail}"
        )));
    }
    let payload_len = usize::try_from(head)
        .map_err(|_| StellaError::Io("negative record length".to_string()))?;
    if bytes.len() != payload_len + 8 {
        return Err(StellaError::Io(format!(
            "record length mismatch: header={payload_len}, actual={}",
            bytes.len() - 8
        )));
    }
    Ok(&bytes[4..4 + payload_len])
}

/// Serialize `rec` as the exact unformatted sequential record written by
/// `StradIO('we', ...)` (`stradio.f:209-219`).
///
/// # Errors
/// Returns [`StellaError::Io`] if `rec.y.len()` disagrees with
/// `nzon * NVARS + 2 * krad` or exceeds the 4-byte record marker.
pub fn write_eve_model_bytes(
    rec: &EveModelRecord,
) -> Result<Vec<u8>, StellaError> {
    let n_y = usize::try_from(rec.nzon)
        .ok()
        .and_then(|nz| nz.checked_mul(NVARS))
        .and_then(|base| {
            let krad = usize::try_from(rec.krad).ok()?;
            base.checked_add(krad.checked_mul(2)?)
        })
        .ok_or_else(|| {
            StellaError::Io(format!(
                "invalid nzon/krad dimensions: nzon={}, krad={}",
                rec.nzon, rec.krad
            ))
        })?;
    if rec.yabun.len() != MZON {
        return Err(StellaError::Io(format!(
            "yabun length {} != expected {MZON}",
            rec.yabun.len()
        )));
    }
    if rec.y.len() != n_y {
        return Err(StellaError::Io(format!(
            "state vector length {} != expected {n_y}",
            rec.y.len()
        )));
    }
    let mut payload = Vec::with_capacity(
        8 + 7 * 4
            + MZON * 4
            + 26 * 8
            + 2 * MZON * 8
            + 4 * 8
            + NATOM * MZON * 8
            + n_y * 8,
    );
    let push_f64 = |buf: &mut Vec<u8>, v: f64| {
        buf.extend_from_slice(&v.to_le_bytes());
    };
    let push_i32 = |buf: &mut Vec<u8>, v: i32| {
        buf.extend_from_slice(&v.to_le_bytes());
    };
    push_f64(&mut payload, rec.t);
    push_i32(&mut payload, rec.nstep);
    push_i32(&mut payload, rec.ktail);
    push_i32(&mut payload, rec.nzon);
    push_i32(&mut payload, rec.nqused);
    push_i32(&mut payload, rec.krad);
    push_i32(&mut payload, rec.ncnd);
    push_i32(&mut payload, rec.nfrus);
    for &v in &rec.nreg {
        push_i32(&mut payload, v);
    }
    for v in [
        rec.xa,
        rec.ya,
        rec.xyza,
        rec.eko,
        rec.radbeg,
        rec.rce,
        rec.elost,
        rec.ulg_cap,
        rec.ulg_eps,
        rec.ulg_p,
        rec.ulg_v,
        rec.ulg_e,
        rec.uepri,
        rec.utime,
        rec.up,
        rec.upi,
        rec.ue,
        rec.uei,
        rec.ck1,
        rec.ck2,
        rec.cfr,
        rec.cra_old,
        rec.um,
        rec.uv,
        rec.urm,
    ] {
        push_f64(&mut payload, v);
    }
    for &v in &rec.dm {
        push_f64(&mut payload, v);
    }
    for &v in &rec.am {
        push_f64(&mut payload, v);
    }
    for v in [rec.dmin, rec.amini, rec.dmout, rec.amout] {
        push_f64(&mut payload, v);
    }
    for zone in &rec.yabun {
        for &v in zone {
            push_f64(&mut payload, v);
        }
    }
    for &v in &rec.y {
        push_f64(&mut payload, v);
    }
    encode_fortran_record(&payload)
}

/// Deserialize one unformatted sequential record written by `StradIO('we', ...)`
/// or read by `StradIO('rm', ...)` (`stradio.f:129-133, 217-218`).
///
/// # Errors
/// Returns [`StellaError::Io`] if markers are invalid or the payload ends early.
#[allow(clippy::too_many_lines)]
pub fn read_eve_model_bytes(
    bytes: &[u8],
) -> Result<EveModelRecord, StellaError> {
    let payload = decode_fortran_record(bytes)?;
    let mut pos = 0usize;
    let take_i32 = |pos: &mut usize| -> Result<i32, StellaError> {
        let end = pos
            .checked_add(4)
            .ok_or_else(|| StellaError::Io("offset overflow".to_string()))?;
        let slice = payload.get(*pos..end).ok_or_else(|| {
            StellaError::Io("truncated i32 in eve model record".to_string())
        })?;
        *pos = end;
        Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    let take_f64 = |pos: &mut usize| -> Result<f64, StellaError> {
        let end = pos
            .checked_add(8)
            .ok_or_else(|| StellaError::Io("offset overflow".to_string()))?;
        let slice = payload.get(*pos..end).ok_or_else(|| {
            StellaError::Io("truncated f64 in eve model record".to_string())
        })?;
        *pos = end;
        Ok(f64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5],
            slice[6], slice[7],
        ]))
    };

    let t = take_f64(&mut pos)?;
    let nstep = take_i32(&mut pos)?;
    let ktail = take_i32(&mut pos)?;
    let nzon = take_i32(&mut pos)?;
    let nqused = take_i32(&mut pos)?;
    let krad = take_i32(&mut pos)?;
    let ncnd = take_i32(&mut pos)?;
    let nfrus = take_i32(&mut pos)?;
    let mut nreg = [0_i32; MZON];
    for slot in &mut nreg {
        *slot = take_i32(&mut pos)?;
    }
    let xa = take_f64(&mut pos)?;
    let ya = take_f64(&mut pos)?;
    let xyza = take_f64(&mut pos)?;
    let eko = take_f64(&mut pos)?;
    let radbeg = take_f64(&mut pos)?;
    let rce = take_f64(&mut pos)?;
    let elost = take_f64(&mut pos)?;
    let ulg_cap = take_f64(&mut pos)?;
    let ulg_eps = take_f64(&mut pos)?;
    let ulg_p = take_f64(&mut pos)?;
    let ulg_v = take_f64(&mut pos)?;
    let ulg_e = take_f64(&mut pos)?;
    let uepri = take_f64(&mut pos)?;
    let utime = take_f64(&mut pos)?;
    let up = take_f64(&mut pos)?;
    let upi = take_f64(&mut pos)?;
    let ue = take_f64(&mut pos)?;
    let uei = take_f64(&mut pos)?;
    let ck1 = take_f64(&mut pos)?;
    let ck2 = take_f64(&mut pos)?;
    let cfr = take_f64(&mut pos)?;
    let cra_old = take_f64(&mut pos)?;
    let um = take_f64(&mut pos)?;
    let uv = take_f64(&mut pos)?;
    let urm = take_f64(&mut pos)?;
    let mut dm = [0.0_f64; MZON];
    for slot in &mut dm {
        *slot = take_f64(&mut pos)?;
    }
    let mut am = [0.0_f64; MZON];
    for slot in &mut am {
        *slot = take_f64(&mut pos)?;
    }
    let dmin = take_f64(&mut pos)?;
    let amini = take_f64(&mut pos)?;
    let dmout = take_f64(&mut pos)?;
    let amout = take_f64(&mut pos)?;
    let mut yabun = vec![[0.0_f64; NATOM]; MZON];
    for zone in &mut yabun {
        for slot in zone.iter_mut() {
            *slot = take_f64(&mut pos)?;
        }
    }
    let n_y = usize::try_from(nzon)
        .ok()
        .and_then(|nz| nz.checked_mul(NVARS))
        .and_then(|base| {
            let kr = usize::try_from(krad).ok()?;
            base.checked_add(kr.checked_mul(2)?)
        })
        .ok_or_else(|| {
            StellaError::Io(format!(
                "invalid nzon/krad dimensions in record: nzon={nzon}, krad={krad}"
            ))
        })?;
    let mut y = Vec::with_capacity(n_y);
    for _ in 0..n_y {
        y.push(take_f64(&mut pos)?);
    }
    if pos != payload.len() {
        return Err(StellaError::Io(format!(
            "trailing bytes in eve model record: consumed {pos} of {}",
            payload.len()
        )));
    }
    Ok(EveModelRecord {
        t,
        nstep,
        ktail,
        nzon,
        nqused,
        krad,
        ncnd,
        nfrus,
        nreg,
        xa,
        ya,
        xyza,
        eko,
        radbeg,
        rce,
        elost,
        ulg_cap,
        ulg_eps,
        ulg_p,
        ulg_v,
        ulg_e,
        uepri,
        utime,
        up,
        upi,
        ue,
        uei,
        ck1,
        ck2,
        cfr,
        cra_old,
        um,
        uv,
        urm,
        dm,
        am,
        dmin,
        amini,
        dmout,
        amout,
        yabun,
        y,
    })
}

/// Dispatch `StradIO` mode validation for S1a (`stradio.f:1-281`).
///
/// Modes other than `'we'`/`'rm'`/`'rc'` are outside S1a (`eve2`) scope and
/// return [`StellaError::Unsupported`]; unrecognized strings return
/// [`StellaError::UnknownStradIoMode`] (`stradio.f:276-278`).
///
/// # Errors
/// Returns [`StellaError::UnknownStradIoMode`] or [`StellaError::Unsupported`].
pub fn validate_stradio_mode(mode: &str) -> Result<StradIoMode, StellaError> {
    let parsed = StradIoMode::parse(mode)?;
    match parsed {
        StradIoMode::WriteEveModel
        | StradIoMode::ReadModel
        | StradIoMode::ReadContinueNoop => Ok(parsed),
        other => Err(StellaError::Unsupported(format!(
            "StradIO mode {other:?} is outside STELLA S1a (eve2) scope (#2197)"
        ))),
    }
}
