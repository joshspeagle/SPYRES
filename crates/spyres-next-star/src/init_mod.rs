// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` ASCII `.mod` stellar model loader (`#2205`, G13 PR 1).
//!
//! Parses `.mod` headers, validates the `file_type` bitmask (refusing every
//! unsupported or unknown bit by name / bit number rather than dropping data),
//! maps species columns by name against a target [`Species`], builds a
//! [`State`] in CGS units, and applies `&star_job` initial scalar overrides.
//!
//! Supported `file_type` bits:
//! - bit `0` (`1`): `bit_for_zams_file` (catalog marker)
//! - bit `2` (`4`): `bit_for_2models` (trailing `previous model` properties:
//!   `previous n_shells`, `previous mass (grams)`, `timestep (seconds)`,
//!   `dt_next (seconds)`)
//! - bit `3` (`8`): `bit_for_velocity` (`v` -> `State::vel`)
//! - bit `5` (`32`): `bit_for_mlt_vc` (`mlt_vc` or `conv_vel` ->
//!   `State::fields["mlt_vc"]` with `FacePoint` policy)

use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{M_SUN, YEAR};
use crate::conv_speed;
use crate::error::ToyError as StarError;
use crate::species::Species;

const BIT_FOR_ZAMS_FILE: u32 = 0;
const BIT_FOR_LNPGAS: u32 = 1;
const BIT_FOR_2MODELS: u32 = 2;
const BIT_FOR_VELOCITY: u32 = 3;
const BIT_FOR_ROTATION: u32 = 4;
const BIT_FOR_MLT_VC: u32 = 5;
const BIT_FOR_RSP2: u32 = 6;
const BIT_FOR_RTI: u32 = 7;
const BIT_FOR_RESERVED_8: u32 = 8;
const BIT_FOR_U: u32 = 9;
const BIT_FOR_D_OMEGA: u32 = 10;
const BIT_FOR_AM_NU_ROT: u32 = 11;
const BIT_FOR_J_ROT: u32 = 12;
const BIT_FOR_RESERVED_13: u32 = 13;
const BIT_FOR_RESERVED_14: u32 = 14;
const BIT_FOR_RSP: u32 = 15;
const BIT_FOR_NO_L_BASIC_VARIABLE: u32 = 16;

const KNOWN_MASK: u32 = 0x0001_FFFF;

/// Refused `file_type` bit positions and their canonical names.
const REFUSED_BITS: &[(u32, &str)] = &[
    (BIT_FOR_LNPGAS, "lnPgas"),
    (BIT_FOR_ROTATION, "rotation (omega)"),
    (BIT_FOR_RSP2, "RSP2 (w, Hp)"),
    (BIT_FOR_RTI, "RTI (alpha_rti)"),
    (BIT_FOR_RESERVED_8, "reserved_bit_8"),
    (BIT_FOR_U, "u"),
    (BIT_FOR_D_OMEGA, "D_omega"),
    (BIT_FOR_AM_NU_ROT, "am_nu_rot"),
    (BIT_FOR_J_ROT, "j_rot"),
    (BIT_FOR_RESERVED_13, "reserved_bit_13"),
    (BIT_FOR_RESERVED_14, "reserved_bit_14"),
    (BIT_FOR_RSP, "RSP (et_RSP, erad_RSP, Fr_RSP)"),
    (BIT_FOR_NO_L_BASIC_VARIABLE, "no_L_basic_variable"),
];

/// Decoded supported flags from a `.mod` `file_type` bitmask.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModFileFlags(u32);

impl ModFileFlags {
    /// Bit `0`: file carries the ZAMS catalog marker.
    #[must_use]
    pub const fn is_zams(self) -> bool {
        (self.0 & (1_u32 << BIT_FOR_ZAMS_FILE)) != 0
    }

    /// Bit `2`: file carries trailing `previous model` properties.
    #[must_use]
    pub const fn has_prev_model(self) -> bool {
        (self.0 & (1_u32 << BIT_FOR_2MODELS)) != 0
    }

    /// Bit `3`: file carries face radial velocities `v` (`cm s^-1`).
    #[must_use]
    pub const fn has_vel(self) -> bool {
        (self.0 & (1_u32 << BIT_FOR_VELOCITY)) != 0
    }

    /// Bit `5`: file carries convective speeds `mlt_vc` or `conv_vel`
    /// (`cm s^-1`).
    #[must_use]
    pub const fn has_mlt_vc(self) -> bool {
        (self.0 & (1_u32 << BIT_FOR_MLT_VC)) != 0
    }
}

/// Header properties parsed from a MESA ASCII `.mod` file.
#[derive(Debug, Clone, PartialEq)]
pub struct ModHeader {
    /// Optional `file_type` bitmask on the first non-comment header line.
    pub file_type: Option<u32>,
    /// Total stellar mass (`Msun`, `M/Msun`).
    pub m_msun: f64,
    /// Saved model number.
    pub model_number: u64,
    /// Saved star age (`yr`).
    pub star_age_yr: f64,
    /// Initial metallicity `initial_z`.
    pub initial_z: f64,
    /// Number of zones (`n_shells`).
    pub n_shells: usize,
    /// Network name recorded in header (`net_name`).
    pub net_name: String,
    /// Number of species recorded in header (`species`).
    pub species_count: usize,
    /// Envelope mass `xmstar` (`g`) when present; `None` implies `m_center=0`.
    pub xmstar: Option<f64>,
    /// Inner-boundary radius (`cm`, `R_center`).
    pub r_center: f64,
    /// Inner-boundary luminosity (`erg s^-1`, `L_center`).
    pub l_center: f64,
    /// Inner-boundary velocity (`cm s^-1`, `v_center`).
    pub v_center: f64,
    /// Saved effective temperature (`K`, `-1.0` if absent).
    pub teff: f64,
    /// Saved total energy (`erg`).
    pub total_energy: f64,
    /// Saved cumulative energy error (`erg`).
    pub cumulative_energy_error: f64,
    /// Saved retry count (`num_retries`).
    pub num_retries: i32,
    /// Saved burning/photosphere powers (`Lsun`, `-1.0` if absent).
    pub power_h_burn: f64,
    /// Saved He burning power (`Lsun`, `-1.0` if absent).
    pub power_he_burn: f64,
    /// Saved metal burning power (`Lsun`, `-1.0` if absent).
    pub power_z_burn: f64,
    /// Saved photosphere power (`Lsun`, `-1.0` if absent).
    pub power_photo: f64,
    /// Saved total nuclear power (`Lsun`, `-1.0` if absent).
    pub power_nuc_burn: f64,
    /// Saved crystal-core boundary mass (`g`, `-1.0` if absent).
    pub crystal_core_boundary_mass: f64,
}

impl Default for ModHeader {
    fn default() -> Self {
        Self {
            file_type: None,
            m_msun: 0.0,
            model_number: 1,
            star_age_yr: 0.0,
            initial_z: 0.0,
            n_shells: 0,
            net_name: String::new(),
            species_count: 0,
            xmstar: None,
            r_center: 0.0,
            l_center: 0.0,
            v_center: 0.0,
            teff: -1.0,
            total_energy: 0.0,
            cumulative_energy_error: 0.0,
            num_retries: 0,
            power_h_burn: -1.0,
            power_he_burn: -1.0,
            power_z_burn: -1.0,
            power_photo: -1.0,
            power_nuc_burn: -1.0,
            crystal_core_boundary_mass: -1.0,
        }
    }
}

/// Optional `&star_job` overrides applied after loading a `.mod` file.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StartOverrides {
    /// Override `State::age` from `initial_age` (`yr`).
    pub set_initial_age_yr: Option<f64>,
    /// Override `State::model_number` from `initial_model_number`.
    pub set_initial_model_number: Option<u64>,
    /// Override initial timestep from `years_for_initial_dt` (`yr`).
    pub set_initial_dt_yr: Option<f64>,
    /// Override initial timestep from `seconds_for_initial_dt` (`s`).
    pub set_initial_dt_sec: Option<f64>,
    /// Cap initial timestep from `limit_initial_dt` (`yr`).
    pub limit_initial_dt_yr: Option<f64>,
    /// Cap initial timestep from `limit_initial_dt` (`s`).
    pub limit_initial_dt_sec: Option<f64>,
    /// Override `cumulative_energy_error` (`erg`).
    pub set_initial_cumulative_energy_error: Option<f64>,
    /// Override `num_retries`.
    pub set_initial_number_retries: Option<i32>,
    /// Allow `change_net`/`change_initial_net`: zero-fill added species, drop
    /// removed species, and renormalize cell compositions.
    pub net_change: bool,
}

/// Output of [`load_mod_str`] / [`load_mod_file`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedModel {
    /// Engine state populated from the `.mod` file (CGS units, surface first).
    pub state: State,
    /// Raw parsed `.mod` header properties.
    pub header: ModHeader,
    /// Whether the `.mod` file supplied convective speeds (`mlt_vc`/`conv_vel`).
    pub has_mlt_vc: bool,
    /// Initial cumulative energy error (`erg`, after overrides).
    pub cumulative_energy_error: f64,
    /// Initial retry count (after overrides).
    pub num_retries: i32,
    /// Initial next timestep (`s`, after overrides / `dt_next` /
    /// `yrs_for_init_timestep`).
    pub dt_next: Option<f64>,
    /// Previous model's timestep (`s`, from `bit_for_2models` when present).
    pub prev_dt: Option<f64>,
    /// Previous model's mass (`g`, from `bit_for_2models` when present).
    pub prev_mass_g: Option<f64>,
    /// Previous model's zone count (from `bit_for_2models` when present).
    pub prev_n_shells: Option<usize>,
}

/// Parses a Fortran floating-point string (supporting `D`/`d` exponents and
/// 3-digit sign-only exponents such as `9.9999999999999982-100`), matching
/// frozen `spyres_star::init::zams::parse_fortran_f64`.
///
/// # Errors
/// Returns [`StarError::Model`] if `s` is not a valid Fortran float.
pub fn parse_fortran_f64(s: &str) -> Result<f64, StarError> {
    let trimmed = s.trim();
    let cleaned = if trimmed.contains(['D', 'd']) {
        trimmed.replace(['D', 'd'], "e")
    } else {
        trimmed.to_owned()
    };
    if let Ok(v) = cleaned.parse::<f64>() {
        return Ok(v);
    }
    let bytes = cleaned.as_bytes();
    for i in (1..bytes.len()).rev() {
        if (bytes[i] == b'-' || bytes[i] == b'+')
            && bytes[i - 1] != b'e'
            && bytes[i - 1] != b'E'
        {
            let mut fixed = String::with_capacity(cleaned.len() + 1);
            fixed.push_str(&cleaned[..i]);
            fixed.push('e');
            fixed.push_str(&cleaned[i..]);
            if let Ok(v) = fixed.parse::<f64>() {
                return Ok(v);
            }
        }
    }
    Err(StarError::Model(format!("init_mod: invalid float '{s}'")))
}

/// Initial ZAMS timestep in years (`yrs_for_init_timestep`,
/// `star/private/star_utils.f90:2900-2907`): `1e5` yr for `M <= 1 Msun`, else
/// `1e5 / M^2.5`.
#[must_use]
pub fn yrs_for_init_timestep(m_msun: f64) -> f64 {
    if m_msun <= 1.0 {
        1.0e5
    } else {
        1.0e5 / Exact::pow(m_msun, 2.5)
    }
}

/// Validates and decodes a `.mod` `file_type` bitmask, refusing every
/// unsupported or unknown bit by name / bit number.
///
/// # Errors
/// Returns [`StarError::Model`] naming every refused or unknown bit set in
/// `file_type`.
pub fn decode_file_type(file_type: u32) -> Result<ModFileFlags, StarError> {
    for &(bit, name) in REFUSED_BITS {
        if (file_type & (1_u32 << bit)) != 0 {
            return Err(StarError::Model(format!(
                "init_mod: unsupported .mod file_type bit {bit} ({name}) \
                 in file_type={file_type}"
            )));
        }
    }
    let unknown = file_type & !KNOWN_MASK;
    if unknown != 0 {
        let bits: Vec<String> = (0..32_u32)
            .filter(|b| (unknown & (1_u32 << b)) != 0)
            .map(|b| b.to_string())
            .collect();
        return Err(StarError::Model(format!(
            "init_mod: unknown .mod file_type bit(s) [{}] in file_type={file_type}",
            bits.join(", ")
        )));
    }
    Ok(ModFileFlags(file_type))
}

fn parse_header_prop(
    key: &str,
    val: &str,
    hdr: &mut ModHeader,
    saw_m: &mut bool,
    saw_nz: &mut bool,
    saw_sp: &mut bool,
) -> Result<(), StarError> {
    let parse_f = |v: &str| -> Result<f64, StarError> {
        let x = parse_fortran_f64(v)?;
        if !x.is_finite() {
            return Err(StarError::Model(format!(
                "init_mod: non-finite header {key} '{v}'"
            )));
        }
        Ok(x)
    };
    match key {
        "M/Msun" => {
            hdr.m_msun = parse_f(val)?;
            *saw_m = true;
        }
        "model_number" => {
            hdr.model_number = val.parse::<u64>().map_err(|e| {
                StarError::Model(format!(
                    "init_mod: invalid model_number '{val}': {e}"
                ))
            })?;
        }
        "star_age" => hdr.star_age_yr = parse_f(val)?,
        "initial_z" => hdr.initial_z = parse_f(val)?,
        "n_shells" => {
            hdr.n_shells = val.parse::<usize>().map_err(|e| {
                StarError::Model(format!(
                    "init_mod: invalid n_shells '{val}': {e}"
                ))
            })?;
            *saw_nz = true;
        }
        "species" => {
            hdr.species_count = val.parse::<usize>().map_err(|e| {
                StarError::Model(format!(
                    "init_mod: invalid species '{val}': {e}"
                ))
            })?;
            *saw_sp = true;
        }
        "net_name" => {
            val.trim_matches(['\'', '"']).clone_into(&mut hdr.net_name);
        }
        "xmstar" => hdr.xmstar = Some(parse_f(val)?),
        "R_center" => hdr.r_center = parse_f(val)?,
        "L_center" => hdr.l_center = parse_f(val)?,
        "v_center" => hdr.v_center = parse_f(val)?,
        "Teff" => hdr.teff = parse_f(val)?,
        "total_energy" => hdr.total_energy = parse_f(val)?,
        "cumulative_energy_error" => {
            hdr.cumulative_energy_error = parse_f(val)?;
        }
        "num_retries" => {
            hdr.num_retries = val.parse::<i32>().map_err(|e| {
                StarError::Model(format!(
                    "init_mod: invalid num_retries '{val}': {e}"
                ))
            })?;
        }
        "power_h_burn" => hdr.power_h_burn = parse_f(val)?,
        "power_he_burn" => hdr.power_he_burn = parse_f(val)?,
        "power_z_burn" => hdr.power_z_burn = parse_f(val)?,
        "power_photo" => hdr.power_photo = parse_f(val)?,
        "power_nuc_burn" => hdr.power_nuc_burn = parse_f(val)?,
        "crystal_core_boundary_mass" => {
            hdr.crystal_core_boundary_mass = parse_f(val)?;
        }
        _ => {}
    }
    Ok(())
}

fn parse_header<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
) -> Result<(ModHeader, ModFileFlags, Vec<&'a str>), StarError> {
    let mut hdr = ModHeader::default();
    let mut saw_m = false;
    let mut saw_nz = false;
    let mut saw_sp = false;
    let mut flags = ModFileFlags::default();
    let mut header_cols: Vec<&'a str> = Vec::new();

    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('!') {
            continue;
        }
        if hdr.file_type.is_none() {
            let first = trimmed.split_whitespace().next().unwrap_or("");
            if let Ok(ft) = first.parse::<u32>() {
                flags = decode_file_type(ft)?;
                hdr.file_type = Some(ft);
                continue;
            }
        }
        if trimmed.starts_with("lnd ") {
            header_cols = trimmed.split_whitespace().collect();
            break;
        }
        if trimmed.starts_with("lnPgas ") {
            return Err(StarError::Model(
                "init_mod: unsupported .mod column lnPgas".to_owned(),
            ));
        }
        let Some((key, rest)) = trimmed.split_once(char::is_whitespace) else {
            continue;
        };
        let Some(val) = rest.split_whitespace().next() else {
            continue;
        };
        parse_header_prop(
            key,
            val,
            &mut hdr,
            &mut saw_m,
            &mut saw_nz,
            &mut saw_sp,
        )?;
    }

    if header_cols.is_empty() {
        return Err(StarError::Model(
            "init_mod: missing zone table column header ('lnd ...')".to_owned(),
        ));
    }
    if !saw_m || !saw_nz || !saw_sp {
        return Err(StarError::Model(format!(
            "init_mod: missing required header key (M/Msun={saw_m}, \
             n_shells={saw_nz}, species={saw_sp})"
        )));
    }
    if hdr.n_shells == 0 {
        return Err(StarError::Model(
            "init_mod: n_shells must be > 0".to_owned(),
        ));
    }
    Ok((hdr, flags, header_cols))
}

struct ZoneCols {
    total: usize,
    lnd: usize,
    lnt: usize,
    lnr: usize,
    lum: usize,
    dq: usize,
    v: Option<usize>,
    vc: Option<usize>,
    iso_start: usize,
    /// `(file_iso_offset, target_species_idx)` pairs matching by name.
    iso_map: Vec<(usize, usize)>,
}

fn build_zone_cols(
    header_cols: &[&str],
    species_count: usize,
    flags: ModFileFlags,
    target: &Species,
    net_change: bool,
) -> Result<ZoneCols, StarError> {
    if header_cols.len() < 5 + species_count {
        return Err(StarError::Model(format!(
            "init_mod: column header has {} columns, fewer than 5 + {species_count}",
            header_cols.len()
        )));
    }
    let iso_start = header_cols.len() - species_count;
    let pre = &header_cols[..iso_start];
    let file_iso = &header_cols[iso_start..];
    let find_req = |name: &str| {
        pre.iter().position(|&c| c == name).ok_or_else(|| {
            StarError::Model(format!(
                "init_mod: missing required column '{name}'"
            ))
        })
    };
    let (lnd, lnt, lnr, lum, dq) = (
        find_req("lnd")?,
        find_req("lnT")?,
        find_req("lnR")?,
        find_req("L")?,
        find_req("dq")?,
    );
    let mut v = None;
    let mut vc = None;
    for (idx, &col) in pre.iter().enumerate() {
        match col {
            "lnd" | "lnT" | "lnR" | "L" | "dq" => {}
            "v" => v = Some(idx),
            "mlt_vc" | "conv_vel" => vc = Some(idx),
            other => {
                return Err(StarError::Model(format!(
                    "init_mod: unsupported .mod column '{other}'"
                )));
            }
        }
    }
    if flags.has_vel() && v.is_none() {
        return Err(StarError::Model(
            "init_mod: file_type sets velocity bit 3, but column 'v' is missing"
                .to_owned(),
        ));
    }
    if flags.has_mlt_vc() && vc.is_none() {
        return Err(StarError::Model(
            "init_mod: file_type sets mlt_vc bit 5, but neither 'mlt_vc' nor \
             'conv_vel' is present"
                .to_owned(),
        ));
    }

    let mut iso_map = Vec::new();
    for (offset, &name) in file_iso.iter().enumerate() {
        match target.index(name) {
            Some(ti) => iso_map.push((offset, ti)),
            None if net_change => {}
            None => {
                return Err(StarError::Model(format!(
                    "init_mod: .mod species '{name}' is absent from target \
                     network (set net_change for change_net/change_initial_net)"
                )));
            }
        }
    }
    if !net_change && iso_map.len() != target.n() {
        let missing: Vec<&str> = target
            .names()
            .iter()
            .map(String::as_str)
            .filter(|n| !file_iso.contains(n))
            .collect();
        return Err(StarError::Model(format!(
            "init_mod: target network requires species {missing:?} missing \
             from .mod (set net_change for change_net/change_initial_net)"
        )));
    }
    Ok(ZoneCols {
        total: header_cols.len(),
        lnd,
        lnt,
        lnr,
        lum,
        dq,
        v,
        vc,
        iso_start,
        iso_map,
    })
}

fn read_zone_table<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    hdr: &ModHeader,
    cols: &ZoneCols,
    target: &Species,
    net_change: bool,
) -> Result<(State, Option<Vec<f64>>), StarError> {
    let nz = hdr.n_shells;
    let ns = target.n();
    let mut ln_rho = vec![0.0_f64; nz];
    let mut ln_t = vec![0.0_f64; nz];
    let mut ln_r = vec![0.0_f64; nz];
    let mut lum = vec![0.0_f64; nz];
    let mut dq = vec![0.0_f64; nz];
    let mut vel = cols.v.map(|_| vec![0.0_f64; nz]);
    let mut mlt_vc = cols.vc.map(|_| vec![0.0_f64; nz]);
    let mut x = SpeciesMajor::zeros(ns, nz);

    let mut k = 0_usize;
    while k < nz {
        let Some(line) = lines.next() else {
            return Err(StarError::Model(format!(
                "init_mod: unexpected EOF at zone {k}/{nz}"
            )));
        };
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        if toks.len() < 1 + cols.total {
            return Err(StarError::Model(format!(
                "init_mod: short row at zone {}: expected {}, got {}",
                k + 1,
                1 + cols.total,
                toks.len()
            )));
        }
        let j = toks[0].parse::<usize>().unwrap_or(0);
        if j != k + 1 {
            return Err(StarError::Model(format!(
                "init_mod: zone index mismatch at row {}: got {j}, expected {}",
                k + 1,
                k + 1
            )));
        }
        ln_rho[k] = parse_fortran_f64(toks[1 + cols.lnd])?;
        ln_t[k] = parse_fortran_f64(toks[1 + cols.lnt])?;
        ln_r[k] = parse_fortran_f64(toks[1 + cols.lnr])?;
        lum[k] = parse_fortran_f64(toks[1 + cols.lum])?;
        dq[k] = parse_fortran_f64(toks[1 + cols.dq])?;
        if let (Some(vi), Some(dst)) = (cols.v, vel.as_mut()) {
            dst[k] = parse_fortran_f64(toks[1 + vi])?;
        }
        if let (Some(ci), Some(dst)) = (cols.vc, mlt_vc.as_mut()) {
            dst[k] = parse_fortran_f64(toks[1 + ci])?;
        }
        let mut sum_x = 0.0_f64;
        for &(offset, ti) in &cols.iso_map {
            let val = parse_fortran_f64(toks[1 + cols.iso_start + offset])?;
            x.set(ti, k, val);
            sum_x += val;
        }
        if net_change {
            if sum_x <= 0.0 || !sum_x.is_finite() {
                return Err(StarError::Model(format!(
                    "init_mod: non-positive species sum {sum_x:e} at zone {} \
                     during net change",
                    k + 1
                )));
            }
            for s in 0..ns {
                x.set(s, k, x.get(s, k) / sum_x);
            }
        }
        k += 1;
    }

    Ok(assemble_zone_state(
        hdr, dq, ln_rho, ln_t, ln_r, lum, vel, mlt_vc, x,
    ))
}

#[allow(clippy::too_many_arguments)]
fn assemble_zone_state(
    hdr: &ModHeader,
    mut dq: Vec<f64>,
    ln_rho: Vec<f64>,
    ln_t: Vec<f64>,
    ln_r: Vec<f64>,
    lum: Vec<f64>,
    vel: Option<Vec<f64>>,
    mlt_vc: Option<Vec<f64>>,
    x: SpeciesMajor,
) -> (State, Option<Vec<f64>>) {
    let mstar = hdr.m_msun * M_SUN;
    let (xmstar, m_center) = match hdr.xmstar {
        Some(xm) if xm >= 0.0 => (xm, mstar - xm),
        _ => (mstar, 0.0),
    };
    let dq_sum: f64 = dq.iter().sum();
    if (dq_sum - 1.0).abs() > 1.0e-12 {
        for v in &mut dq {
            *v /= dq_sum;
        }
    }
    let dm: Vec<f64> = dq.iter().map(|&d| d * xmstar).collect();
    let mut state = State {
        dm,
        ln_rho,
        ln_t,
        ln_r,
        lum,
        vel,
        j_rot: None,
        x,
        age: hdr.star_age_yr * YEAR,
        dt: 0.0,
        model_number: hdr.model_number,
        inner: InnerBoundary {
            m: m_center,
            r: hdr.r_center,
            l: hdr.l_center,
        },
        fields: Vec::new(),
    };
    if let Some(vc) = mlt_vc.clone() {
        conv_speed::store(&mut state, vc);
    }
    (state, mlt_vc)
}

#[derive(Debug, Clone, Copy, Default)]
struct PrevModelProps {
    n_shells: Option<usize>,
    mass_g: Option<f64>,
    dt_s: Option<f64>,
    dt_next_s: Option<f64>,
}

fn read_prev_model_props<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
) -> Result<PrevModelProps, StarError> {
    let mut prev = PrevModelProps::default();
    let parse_after = |t: &str, key: &str| -> Result<Option<f64>, StarError> {
        let Some(rest) = t.strip_prefix(key) else {
            return Ok(None);
        };
        let Some(tok) = rest.split_whitespace().next() else {
            return Err(StarError::Model(format!(
                "init_mod: missing value for '{key}'"
            )));
        };
        Ok(Some(parse_fortran_f64(tok)?))
    };
    for line in lines {
        let t = line.trim();
        if t.is_empty()
            || t.starts_with("previous model")
            || t.starts_with("year_month_day_when_created")
        {
            continue;
        }
        if let Some(rest) = t.strip_prefix("previous n_shells") {
            if let Some(tok) = rest.split_whitespace().next() {
                prev.n_shells = Some(tok.parse::<usize>().map_err(|e| {
                    StarError::Model(format!(
                        "init_mod: invalid previous n_shells '{tok}': {e}"
                    ))
                })?);
            }
        } else if let Some(v) = parse_after(t, "previous mass (grams)")? {
            prev.mass_g = Some(v);
        } else if let Some(v) = parse_after(t, "timestep (seconds)")? {
            prev.dt_s = Some(v);
        } else if let Some(v) = parse_after(t, "dt_next (seconds)")? {
            prev.dt_next_s = Some(v);
        }
    }
    let bad =
        |opt: Option<f64>| !matches!(opt, Some(v) if v.is_finite() && v >= 0.0);
    if bad(prev.dt_s) || bad(prev.dt_next_s) || bad(prev.mass_g) {
        return Err(StarError::Model(format!(
            "init_mod: bit_for_2models requires non-negative finite \
             previous mass, timestep, and dt_next (got mass={:?}, dt={:?}, \
             dt_next={:?})",
            prev.mass_g, prev.dt_s, prev.dt_next_s
        )));
    }
    Ok(prev)
}

fn apply_overrides(loaded: &mut LoadedModel, ov: &StartOverrides) {
    if let Some(age_yr) = ov.set_initial_age_yr {
        loaded.state.age = age_yr * YEAR;
    }
    if let Some(m) = ov.set_initial_model_number {
        loaded.state.model_number = m;
    }
    if let Some(e) = ov.set_initial_cumulative_energy_error {
        loaded.cumulative_energy_error = e;
    }
    if let Some(r) = ov.set_initial_number_retries {
        loaded.num_retries = r;
    }
    let mut dt_next =
        if let Some(yr) = ov.set_initial_dt_yr.filter(|&v| v > 0.0) {
            yr * YEAR
        } else if let Some(sec) = ov.set_initial_dt_sec {
            sec
        } else if let Some(dt) = loaded.dt_next.filter(|&v| v >= 0.0) {
            dt
        } else {
            yrs_for_init_timestep(loaded.header.m_msun) * YEAR
        };
    if let Some(yr) = ov.limit_initial_dt_yr.filter(|&v| v > 0.0) {
        dt_next = dt_next.min(yr * YEAR);
    }
    if let Some(sec) = ov.limit_initial_dt_sec.filter(|&v| v > 0.0) {
        dt_next = dt_next.min(sec);
    }
    loaded.dt_next = Some(dt_next);
    loaded.state.dt = dt_next;
}

/// Parses a MESA `26.4.1` ASCII `.mod` string into a [`LoadedModel`] aligned
/// to `target` species (by name).
///
/// # Errors
/// Returns [`StarError::Model`] on malformed headers/rows, any unsupported or
/// unknown `file_type` bit, unsupported columns, or species mismatches when
/// `overrides.net_change` is `false`.
pub fn load_mod_str(
    text: &str,
    target: &Species,
    overrides: &StartOverrides,
) -> Result<LoadedModel, StarError> {
    let mut lines = text.lines();
    let (header, flags, header_cols) = parse_header(&mut lines)?;
    let cols = build_zone_cols(
        &header_cols,
        header.species_count,
        flags,
        target,
        overrides.net_change,
    )?;
    let (state, mlt_vc) = read_zone_table(
        &mut lines,
        &header,
        &cols,
        target,
        overrides.net_change,
    )?;
    let prev = if flags.has_prev_model() {
        read_prev_model_props(&mut lines)?
    } else {
        PrevModelProps::default()
    };
    let has_mlt_vc = mlt_vc.is_some();
    let mut loaded = LoadedModel {
        cumulative_energy_error: header.cumulative_energy_error,
        num_retries: header.num_retries,
        dt_next: prev.dt_next_s,
        prev_dt: prev.dt_s,
        prev_mass_g: prev.mass_g,
        prev_n_shells: prev.n_shells,
        has_mlt_vc,
        header,
        state,
    };
    apply_overrides(&mut loaded, overrides);
    Ok(loaded)
}

/// Reads and parses a MESA `26.4.1` ASCII `.mod` file from disk.
///
/// # Errors
/// Returns [`StarError::Io`] if the file cannot be read, or [`StarError::Model`]
/// for any parse, bitmask, column, or species error.
pub fn load_mod_file(
    path: &std::path::Path,
    target: &Species,
    overrides: &StartOverrides,
) -> Result<LoadedModel, StarError> {
    let text = std::fs::read_to_string(path).map_err(StarError::Io)?;
    load_mod_str(&text, target, overrides)
}
