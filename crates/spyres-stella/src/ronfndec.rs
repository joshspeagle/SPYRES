// SPDX-License-Identifier: GPL-3.0-or-later
//! Multigroup opacity table driver from `stella/vladsf/ronfndec.f` (`#172`).
//!
//! Runs `xronfict` for a single epoch index `itable = 1..=6` or sequentially
//! across all six epochs, producing byte-for-byte `mesa.1..6`, `mesa.ab`,
//! `ronfict1..6.res`, `testabun1..6.res`, `lines1..6.out`, `mesa_log.1..6`,
//! and `linedata.dump`.

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::missing_panics_doc
)]

use std::fmt::Write as _;
use std::path::Path;

use spyres_math::crlibm::{exp_rn, log10_rn, log_rn, pow_rn};
use spyres_math::glibc::logf;

use crate::azdat::{AZ, ZN};
use crate::constants::{AMBRUN, CS, MZON, NATOM, NFREQ, ULGR, URHO};
use crate::error::StellaError;
use crate::opacityt::OpacityState;
use crate::stradio::{
    decode_fortran_record, encode_fortran_record, read_eve_model_bytes,
};

const MSTA: usize = 6;
const NRHO: usize = 14;
const NTP: usize = 14;
const NIM: usize = MZON / (MZON / 50) + 1; // 51

/// Decoded payload of one `mesa.{1..6}` unformatted sequential record
/// (`ronfndec.f:255`).
#[derive(Debug, Clone, PartialEq)]
pub struct OpacityTableRecord {
    /// Table index `nw` (`1..=6`).
    pub nw: i32,
    /// Epoch time `Stime` (days).
    pub stime: f64,
    /// Number of frequency bins `Nfreq` (`40`).
    pub nfreq: i32,
    /// Number of epochs `Msta` (`6`).
    pub msta: i32,
    /// Number of density grid points `Nrho` (`14`).
    pub nrho: i32,
    /// Number of temperature grid points `NTp` (`14`).
    pub ntp: i32,
    /// Bin-center wavelengths `Wavel(1..=40)` (Angstrom).
    pub wavel: [f64; NFREQ],
    /// Bin-edge frequencies `Freq(1..=41)` (Hz).
    pub freq: [f64; NFREQ + 1],
    /// Bin-center frequencies `Freqmn(1..=40)` (Hz).
    pub freqmn: [f64; NFREQ],
    /// Log temperature grid `TpTab(1..=14)` (ln K).
    pub tptab: [f64; NTP],
    /// Log density grid `RhoTab(1..=14)` (ln g cm^-3).
    pub rhotab: [f64; NRHO],
    /// Extinction table `hpbansc1(40, 14, 14, 51)` in Fortran column-major order.
    pub hpbansc1: Vec<f32>,
}

/// Outputs produced by one `xronfict` invocation (`itable = 1..=6`).
#[derive(Debug, Clone)]
pub struct XronfictTableOutputs {
    /// Unformatted `mesa.{itable}` bytes.
    pub mesa_table: Vec<u8>,
    /// Unformatted `mesa.ab` bytes (populated only when `itable == 6`).
    pub mesa_ab: Option<Vec<u8>>,
    /// Text `ronfict{itable}.res`.
    pub ronfict_res: String,
    /// Text `testabun{itable}.res`.
    pub testabun_res: String,
    /// Text `lines{itable}.out`.
    pub lines_out: String,
    /// Text `mesa_log.{itable}`.
    pub mesa_log: String,
    /// Newly serialized `linedata.dump` when `itable` read text `lineatom.dat`.
    pub linedata_dump: Option<Vec<u8>>,
}

/// Outputs across all six `xronfict` invocations (`itable = 1..=6`).
#[derive(Debug, Clone)]
pub struct XronfictAllOutputs {
    /// Outputs indexed by `itable - 1`.
    pub tables: Vec<XronfictTableOutputs>,
    /// Serialized `linedata.dump` generated during `itable = 1`.
    pub linedata_dump: Vec<u8>,
}

/// Parse `mesa.xni` unformatted sequential record (`ronfndec.f:156`).
///
/// # Errors
/// Returns [`StellaError::Io`] if markers are invalid or length is shorter than
/// `nzon * 8` bytes.
pub fn parse_mesa_xni(
    bytes: &[u8],
    nzon: usize,
) -> Result<Vec<f64>, StellaError> {
    let payload = decode_fortran_record(bytes)?;
    let expected = nzon * 8;
    if payload.len() != expected {
        return Err(StellaError::Io(format!(
            "mesa.xni payload len {} != expected {expected}",
            payload.len()
        )));
    }
    let mut out = Vec::with_capacity(nzon);
    for chunk in payload.as_chunks::<8>().0 {
        out.push(f64::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// Decode one `mesa.{1..6}` unformatted record (`ronfndec.f:255`).
///
/// # Errors
/// Returns [`StellaError::Io`] if markers or payload length disagree.
pub fn decode_opacity_table(
    bytes: &[u8],
) -> Result<OpacityTableRecord, StellaError> {
    let payload = decode_fortran_record(bytes)?;
    let expected = 4
        + 8
        + 4 * 4
        + NFREQ * 8
        + (NFREQ + 1) * 8
        + NFREQ * 8
        + NTP * 8
        + NRHO * 8
        + NFREQ * NTP * NRHO * NIM * 4;
    if payload.len() != expected {
        return Err(StellaError::Io(format!(
            "mesa table payload len {} != expected {expected}",
            payload.len()
        )));
    }
    let mut pos = 0usize;
    let take_i32 = |p: &mut usize| -> i32 {
        let v = i32::from_le_bytes([
            payload[*p],
            payload[*p + 1],
            payload[*p + 2],
            payload[*p + 3],
        ]);
        *p += 4;
        v
    };
    let take_f64 = |p: &mut usize| -> f64 {
        let v = f64::from_le_bytes([
            payload[*p],
            payload[*p + 1],
            payload[*p + 2],
            payload[*p + 3],
            payload[*p + 4],
            payload[*p + 5],
            payload[*p + 6],
            payload[*p + 7],
        ]);
        *p += 8;
        v
    };
    let nw = take_i32(&mut pos);
    let stime = take_f64(&mut pos);
    let nfreq = take_i32(&mut pos);
    let msta = take_i32(&mut pos);
    let nrho = take_i32(&mut pos);
    let ntp = take_i32(&mut pos);
    let mut wavel = [0.0; NFREQ];
    for s in &mut wavel {
        *s = take_f64(&mut pos);
    }
    let mut freq = [0.0; NFREQ + 1];
    for s in &mut freq {
        *s = take_f64(&mut pos);
    }
    let mut freqmn = [0.0; NFREQ];
    for s in &mut freqmn {
        *s = take_f64(&mut pos);
    }
    let mut tptab = [0.0; NTP];
    for s in &mut tptab {
        *s = take_f64(&mut pos);
    }
    let mut rhotab = [0.0; NRHO];
    for s in &mut rhotab {
        *s = take_f64(&mut pos);
    }
    let n_grid = NFREQ * NTP * NRHO * NIM;
    let mut hpbansc1 = Vec::with_capacity(n_grid);
    for _ in 0..n_grid {
        hpbansc1.push(f32::from_le_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
        ]));
        pos += 4;
    }
    Ok(OpacityTableRecord {
        nw,
        stime,
        nfreq,
        msta,
        nrho,
        ntp,
        wavel,
        freq,
        freqmn,
        tptab,
        rhotab,
        hpbansc1,
    })
}

/// Format `v` with Fortran `1pe10.3` (1 digit before `.`, 3 after, `E±dd`).
fn fmt_1pe10_3(v: f64) -> String {
    if v == 0.0 {
        return " 0.000E+00".to_string();
    }
    let sign = if v.is_sign_negative() { "-" } else { " " };
    let av = v.abs();
    let mut exp = log10_rn(av).floor() as i32;
    let mut scaled = av / pow_rn(10.0, f64::from(exp));
    let mut rounded = (scaled * 1000.0).round();
    if rounded >= 10_000.0 {
        exp += 1;
        scaled = av / pow_rn(10.0, f64::from(exp));
        rounded = (scaled * 1000.0).round();
    } else if rounded < 1000.0 {
        exp -= 1;
        scaled = av / pow_rn(10.0, f64::from(exp));
        rounded = (scaled * 1000.0).round();
    }
    let ri = rounded as i64;
    let esign = if exp < 0 { '-' } else { '+' };
    format!(
        "{sign}{}.{:03}E{esign}{:02}",
        ri / 1000,
        ri % 1000,
        exp.abs()
    )
}

/// Format `v` with Fortran `0pe10.3` (` 0.dddE±dd`).
fn fmt_0pe10_3(v: f64) -> String {
    if v == 0.0 {
        return " 0.000E+00".to_string();
    }
    let sign = if v.is_sign_negative() { "-" } else { " " };
    let av = v.abs();
    let mut exp = log10_rn(av).floor() as i32 + 1;
    let mut scaled = av / pow_rn(10.0, f64::from(exp));
    let mut rounded = (scaled * 1000.0).round();
    if rounded >= 1000.0 {
        exp += 1;
        scaled = av / pow_rn(10.0, f64::from(exp));
        rounded = (scaled * 1000.0).round();
    } else if rounded < 100.0 {
        exp -= 1;
        scaled = av / pow_rn(10.0, f64::from(exp));
        rounded = (scaled * 1000.0).round();
    }
    let ri = rounded as i64;
    let esign = if exp < 0 { '-' } else { '+' };
    format!("{sign}0.{ri:03}E{esign}{:02}", exp.abs())
}

/// Format `v` with Fortran `1pg12.3` for `1.0 <= v <= 100.0`.
fn fmt_1pg12_3(v: f64) -> String {
    if (1.0..10.0).contains(&v) {
        format!("{v:8.2}    ")
    } else if (10.0..100.0).contains(&v) {
        format!("{v:8.1}    ")
    } else {
        let mut rounded = v.round();
        if rounded < 100.0 {
            rounded = 100.0;
        }
        format!("{rounded:7.0}.    ")
    }
}

/// Format a `REAL*8` matching gfortran list-directed output (17 significant digits).
fn fmt_list_f64(v: f64) -> String {
    if v == 0.0 {
        return "   0.0000000000000000     ".to_string();
    }
    let digits = if v.abs() >= 100.0 {
        14
    } else if v.abs() >= 10.0 {
        15
    } else {
        16
    };
    format!("   {v:.digits$}     ")
}

/// Run `xronfict` for a single epoch `itable` (`1..=6`) (`ronfndec.f:112-265`).
///
/// # Errors
/// Returns [`StellaError`] if inputs are malformed, `itable` is outside
/// `1..=6`, `dt < 0`, or any opacity/table step fails.
#[allow(clippy::too_many_lines)]
pub fn run_xronfict_table(
    itable: i32,
    mesa_mod_bytes: &[u8],
    mesa_xni_bytes: &[u8],
    lineatom_text: Option<&str>,
    linedata_dump_in: Option<&[u8]>,
    yakovlev_dir: &Path,
) -> Result<XronfictTableOutputs, StellaError> {
    if !(1..=6).contains(&itable) {
        return Err(StellaError::Parse(format!(
            "bad value for itable: {itable} (must be 1..6)"
        )));
    }
    const T_NI: f64 = 8.80;
    const T_CO: f64 = 111.30;
    const DAYBEGL: f64 = 0.0;
    const DAYENDL: f64 = 2.0;

    let model = read_eve_model_bytes(mesa_mod_bytes)?;
    let nzon = model.nzon as usize;
    let xnifor = parse_mesa_xni(mesa_xni_bytes, nzon)?;

    let wlmax = 5.0e+04_f64;
    let wlmin = 1.0_f64;
    let mut freq = [0.0_f64; NFREQ + 1];
    freq[0] = CS * 1.0e+08 / wlmax;
    freq[NFREQ] = CS * 1.0e+08 / wlmin;
    let basis = pow_rn(wlmax / wlmin, 1.0 / (NFREQ as f64));
    for i in 1..NFREQ {
        freq[i] = freq[i - 1] * basis;
    }
    let mut freqmn = [0.0_f64; NFREQ];
    let mut wavel = [0.0_f64; NFREQ];
    for l in 0..NFREQ {
        freqmn[l] = (freq[l] * freq[l + 1]).sqrt();
        wavel[l] = CS * 1.0e+08 / freqmn[l];
    }

    let time = pow_rn(
        10.0,
        DAYBEGL + (DAYENDL - DAYBEGL) / 5.0 * f64::from(itable - 1),
    );
    let dvdr = 1.0 / (time * 86_400.0);
    let t_eve_days = model.t * model.utime / 86_400.0;
    let dt = time - t_eve_days;
    if dt < 0.0 {
        return Err(StellaError::Parse(format!(
            "time in tables ({time}) is less than T_eve ({t_eve_days})"
        )));
    }

    let mut mesa_log = String::new();
    let _ = writeln!(mesa_log, " itable {itable:11}");
    let _ = writeln!(mesa_log, " result file ronfict{itable}.res");
    let _ = writeln!(mesa_log, " Opafile mesa.{itable}");
    let _ = writeln!(
        mesa_log,
        "  time in tables and T_eve:{}{}",
        fmt_list_f64(time),
        fmt_list_f64(t_eve_days)
    );
    let rdlndump = linedata_dump_in.is_some();
    if rdlndump {
        let mut padded = [b' '; 80];
        let name = b"linedata.dump";
        padded[..name.len()].copy_from_slice(name);
        let pstr = std::str::from_utf8(&padded).expect("ascii");
        let _ = writeln!(mesa_log, "  Linelist {pstr}");
        let _ = writeln!(mesa_log, "  program continues , file exists {pstr}");
    }

    let mut ronfict_res = String::new();
    let mut testabun_res = String::new();
    let mut rhotab = [0.0_f64; NRHO];
    let mut tptab = [0.0_f64; NTP];
    let n_grid = NFREQ * NTP * NRHO * NIM;
    let mut hpbansc1 = vec![0.0_f32; n_grid];
    let mut hpbanab1 = vec![0.0_f32; n_grid];
    let mut state = OpacityState::default();
    let mut emitted_dump: Option<Vec<u8>> = None;
    let scale_opac = pow_rn(10.0, ULGR);

    let step = MZON / 50; // 8
    let mut km_1 = 1usize;
    while km_1 <= nzon {
        let km = km_1 - 1;
        let im = km / step; // 0..50
        let mut abund = [0.0_f64; 99];
        for ii in 0..(NATOM - 2) {
            let z = ZN[ii] as usize - 1;
            abund[z] = model.yabun[km][ii] * AZ[ii];
        }
        let fe_eve = model.yabun[km][NATOM - 2] * AZ[NATOM - 2];
        let ni_eve = model.yabun[km][NATOM - 1] * AZ[NATOM - 1];
        let ni56 = xnifor[km];
        let _ = writeln!(
            ronfict_res,
            " Fe abund in eve model={}",
            fmt_1pe10_3(fe_eve)
        );
        let _ = writeln!(
            ronfict_res,
            " Ni stable abund in eve model={}",
            fmt_1pe10_3(ni_eve)
        );
        let _ = writeln!(
            ronfict_res,
            " Ni56 abund in eve model={}",
            fmt_1pe10_3(ni56)
        );

        abund[27] = ni56 * exp_rn(-dt / T_NI);
        abund[26] = ni56
            * (T_CO / (T_CO - T_NI))
            * (exp_rn(-dt / T_CO) - exp_rn(-dt / T_NI));
        abund[25] = ni56 - abund[27] - abund[26];
        let _ = writeln!(
            ronfict_res,
            " Fe Co Ni from Ni56={}{}{}",
            fmt_1pe10_3(abund[25]),
            fmt_1pe10_3(abund[26]),
            fmt_1pe10_3(abund[27])
        );
        abund[27] += ni_eve;
        abund[25] += fe_eve - ni56;
        let _ = writeln!(
            ronfict_res,
            " Fe Co Ni abund here={}{}{}",
            fmt_1pe10_3(abund[25]),
            fmt_1pe10_3(abund[26]),
            fmt_1pe10_3(abund[27])
        );

        let _ = write!(testabun_res, "{km_1:5}");
        for &ab in &abund {
            let _ = write!(testabun_res, "{}", fmt_0pe10_3(ab));
        }
        testabun_res.push('\n');

        let mut last_tp = 1_i32;
        for ir in 1..=NRHO {
            let mut rho = pow_rn(10.0, f64::from(-18 + ir as i32));
            rhotab[ir - 1] = log_rn(rho);
            // Clamp endpoint densities after storing raw `rhotab`
            // (`ronfndec.f:204-210`; #2150).
            if ir == 1 {
                rho *= 10.0;
            } else if ir == 14 {
                rho /= 10.0;
            }
            let last_rho = rho;
            let mut last_temp;
            let mut last_eden;
            let mut nucden = abund[0] * rho / AMBRUN;
            for (iz, &ab) in abund.iter().enumerate().skip(1) {
                nucden += ab * rho / (f64::from(2 * (iz as i32 + 1)) * AMBRUN);
            }
            let (ktpb, ktp_end, kstep) = if last_tp == 1 {
                last_tp = 14;
                (1_i32, 14_i32, 1_i32)
            } else {
                last_tp = 1;
                (14_i32, 1_i32, -1_i32)
            };
            let mut itp = ktpb;
            loop {
                let mut temp = pow_rn(10.0, 3.4 + 0.2 * f64::from(itp - 1));
                tptab[itp as usize - 1] = log_rn(temp);
                // Clamp endpoint temperatures after storing raw `tptab`
                // (`ronfndec.f:225-231`; #2150).
                if itp == 1 {
                    temp = pow_rn(10.0, 3.4 + 0.2 * f64::from(itp));
                } else if itp == 14 {
                    temp = pow_rn(10.0, 3.4 + 0.2 * 12.0);
                }
                last_temp = temp;

                let mut opac = [0.0_f64; NFREQ];
                let mut scatop = [0.0_f64; NFREQ];
                let (eden, dump_opt) = state.opacity(
                    rho,
                    temp,
                    &abund,
                    &freq,
                    &freqmn,
                    dvdr,
                    if rdlndump { None } else { lineatom_text },
                    linedata_dump_in,
                    yakovlev_dir,
                    &mut opac,
                    &mut scatop,
                )?;
                if emitted_dump.is_none() && dump_opt.is_some() {
                    emitted_dump = dump_opt;
                }
                last_eden = eden;

                let base =
                    ((im * NRHO + (ir - 1)) * NTP + (itp as usize - 1)) * NFREQ;
                for lf in 0..NFREQ {
                    let denom = rho / URHO;
                    // Upstream writes `hpbanab1` only for `nw == 6` (#2151)
                    // and takes single-precision `alog(sngl(...))` via glibc
                    // 2.39 `logf` (`ronfndec.f:235-236`; #2152).
                    if itable == 6 {
                        hpbanab1[base + lf] =
                            logf((opac[lf] * scale_opac / denom) as f32);
                    }
                    hpbansc1[base + lf] = logf(
                        ((scatop[lf] + opac[lf]) * scale_opac / denom) as f32,
                    );
                    let hbab = f64::from(hpbanab1[base + lf]);
                    let hbal = f64::from(hpbansc1[base + lf]);
                    if hbal > 1.0e50 || hbab > 1.0e50 {
                        return Err(StellaError::Convergence(format!(
                            "Ronfict: bad happa L={} itp={itp} iro={ir} im={}",
                            lf + 1,
                            im + 1
                        )));
                    }
                }
                if itp == ktp_end {
                    break;
                }
                itp += kstep;
            }
            let _ = write!(
                ronfict_res,
                " rho: {} temp: {} time(days): {}\n eden: {} eden/nucden: {}\n\n",
                fmt_1pe10_3(last_rho),
                fmt_1pe10_3(last_temp),
                fmt_1pg12_3(time),
                fmt_1pe10_3(last_eden),
                fmt_1pe10_3(last_eden / nucden),
            );
        }
        let _ = writeln!(ronfict_res, " done time={time:8.2}  zone={km_1:4}");
        km_1 += step;
    }

    let mut payload = Vec::with_capacity(
        4 + 8
            + 4 * 4
            + NFREQ * 8
            + (NFREQ + 1) * 8
            + NFREQ * 8
            + NTP * 8
            + NRHO * 8
            + n_grid * 4,
    );
    payload.extend_from_slice(&itable.to_le_bytes());
    payload.extend_from_slice(&time.to_le_bytes());
    payload.extend_from_slice(&(NFREQ as i32).to_le_bytes());
    payload.extend_from_slice(&(MSTA as i32).to_le_bytes());
    payload.extend_from_slice(&(NRHO as i32).to_le_bytes());
    payload.extend_from_slice(&(NTP as i32).to_le_bytes());
    for &v in &wavel {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &freq {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &freqmn {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &tptab {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &rhotab {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &hpbansc1 {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let mesa_table = encode_fortran_record(&payload)?;

    let mesa_ab = if itable == 6 {
        let mut ab_payload = Vec::with_capacity(n_grid * 4);
        for &v in &hpbanab1 {
            ab_payload.extend_from_slice(&v.to_le_bytes());
        }
        Some(encode_fortran_record(&ab_payload)?)
    } else {
        None
    };

    let lines_out = String::from_utf8(state.lineexp.lines_out)
        .map_err(|e| StellaError::Io(format!("lines.out utf8: {e}")))?;

    Ok(XronfictTableOutputs {
        mesa_table,
        mesa_ab,
        ronfict_res,
        testabun_res,
        lines_out,
        mesa_log,
        linedata_dump: emitted_dump,
    })
}

/// Run `xronfict` sequentially for `itable = 1..=6` (run 1 writes
/// `linedata.dump`, runs `2..=6` read it).
///
/// # Errors
/// Propagates any error from [`run_xronfict_table`].
pub fn run_xronfict_all(
    mesa_mod_bytes: &[u8],
    mesa_xni_bytes: &[u8],
    lineatom_text: &str,
    yakovlev_dir: &Path,
) -> Result<XronfictAllOutputs, StellaError> {
    let first = run_xronfict_table(
        1,
        mesa_mod_bytes,
        mesa_xni_bytes,
        Some(lineatom_text),
        None,
        yakovlev_dir,
    )?;
    let linedata_dump = first.linedata_dump.clone().ok_or_else(|| {
        StellaError::Io("itable=1 did not produce linedata.dump".to_string())
    })?;
    let mut tables = Vec::with_capacity(6);
    tables.push(first);
    for itable in 2..=6 {
        tables.push(run_xronfict_table(
            itable,
            mesa_mod_bytes,
            mesa_xni_bytes,
            None,
            Some(&linedata_dump),
            yakovlev_dir,
        )?);
    }
    Ok(XronfictAllOutputs {
        tables,
        linedata_dump,
    })
}
