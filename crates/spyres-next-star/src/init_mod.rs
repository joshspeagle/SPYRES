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
//! - bit `4` (`16`) with bit `12` (`4096`): `bit_for_rotation` and
//!   `bit_for_j_rot` (`j_rot` -> `State::j_rot`; the `omega` column is
//!   read and dropped, as MESA forms `omega = j_rot / i_rot` from the
//!   loaded structure, `init_model.f90:107-116`). Either bit alone is
//!   refused: a file with `omega` only (before MESA `10108`) needs
//!   `j_rot = omega i_rot`, which is not ported.
//! - bit `5` (`32`): `bit_for_mlt_vc` (`mlt_vc` or `conv_vel` ->
//!   `State::fields["mlt_vc"]` with `FacePoint` policy)

use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{AVO, BOLTZM, LN10, M_SUN, YEAR};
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
    (BIT_FOR_RSP2, "RSP2 (w, Hp)"),
    (BIT_FOR_RESERVED_8, "reserved_bit_8"),
    (BIT_FOR_D_OMEGA, "D_omega"),
    (BIT_FOR_AM_NU_ROT, "am_nu_rot"),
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

    /// Bit `9`: file carries cell-centre velocities `u` (`cm s^-1`).
    #[must_use]
    pub const fn has_u(self) -> bool {
        (self.0 & (1_u32 << BIT_FOR_U)) != 0
    }

    /// Bits `4` and `12`: file carries `omega` and `j_rot`.
    #[must_use]
    pub const fn has_rotation(self) -> bool {
        (self.0 & (1_u32 << BIT_FOR_ROTATION)) != 0
    }

    /// Bit `5`: file carries convective speeds `mlt_vc` or `conv_vel`
    /// (`cm s^-1`).
    #[must_use]
    pub const fn has_mlt_vc(self) -> bool {
        (self.0 & (1_u32 << BIT_FOR_MLT_VC)) != 0
    }

    /// Bit `7`: file carries Rayleigh-Taylor turbulence `alpha_RTI`.
    #[must_use]
    pub const fn has_rti(self) -> bool {
        (self.0 & (1_u32 << BIT_FOR_RTI)) != 0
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

/// Target abundances for `&star_job set_uniform_initial_composition`
/// (`star/private/adjust_xyz.f90:891-907, 1096-1149`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformCompOverride {
    /// `initial_h1` mass fraction.
    pub h1: f64,
    /// `initial_h2` mass fraction.
    pub h2: f64,
    /// `initial_he3` mass fraction.
    pub he3: f64,
    /// `initial_he4` mass fraction.
    pub he4: f64,
    /// `initial_zfracs` index (`1..=10`; MESA default `3` = GS98).
    pub initial_zfracs: i32,
    /// `dump_missing_metals_into_heaviest` (MESA default `true`).
    pub dump_missing_metals_into_heaviest: bool,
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
    /// Allow `change_net`/`change_initial_net`: remap abundances using MESA's
    /// `set_x_new` / `set_new_abundances` + `do_clean1` (handles both added
    /// and dropped species with solar injection and `lgT` ramp).
    pub net_change: bool,
    /// `adjust_abundances_for_new_isos` (`None` uses MESA default `true`).
    pub adjust_abundances_for_new_isos: Option<bool>,
    /// `lgT_lo_for_set_new_abundances` (`None` uses MESA default `5.2`).
    pub lgt_lo_for_set_new_abundances: Option<f64>,
    /// `lgT_hi_for_set_new_abundances` (`None` uses MESA default `5.5`).
    pub lgt_hi_for_set_new_abundances: Option<f64>,
    /// `&star_job remove_initial_center_by_temperature` (`K`; `None` or
    /// `<= 0` disables removal).
    pub remove_initial_center_by_temperature: Option<f64>,
    /// `&star_job remove_initial_center_by_entropy` (`k_B / baryon`; `None` or
    /// `<= 0` disables removal).
    pub remove_initial_center_by_entropy: Option<f64>,
    /// `&star_job remove_center_adjust_L_center` (`None` uses MESA default
    /// `true`).
    pub remove_center_adjust_l_center: Option<bool>,
    /// `&star_job remove_center_set_zero_v_center` (`None` uses MESA default
    /// `false`).
    pub remove_center_set_zero_v_center: Option<bool>,
    /// `&star_job set_uniform_initial_composition` target abundances.
    pub uniform_comp: Option<UniformCompOverride>,
    /// `new_Z` of `&star_job change_Z` or `change_initial_Z`: the metals of
    /// every cell scaled to it ([`set_z`]).
    pub new_z: Option<f64>,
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
    let rot = (file_type & (1_u32 << BIT_FOR_ROTATION)) != 0;
    let jrot = (file_type & (1_u32 << BIT_FOR_J_ROT)) != 0;
    if rot != jrot {
        let (bit, name) = if rot {
            (BIT_FOR_ROTATION, "rotation (omega) without j_rot")
        } else {
            (BIT_FOR_J_ROT, "j_rot without rotation (omega)")
        };
        return Err(StarError::Model(format!(
            "init_mod: unsupported .mod file_type bit {bit} ({name}) \
             in file_type={file_type}"
        )));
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

pub(crate) fn parse_zone_f64(
    tok: &str,
    zone: usize,
    col: &str,
) -> Result<f64, StarError> {
    let val = parse_fortran_f64(tok).map_err(|_| {
        StarError::Model(format!(
            "init_mod: invalid float '{tok}' at zone {zone} column '{col}'"
        ))
    })?;
    if !val.is_finite() {
        return Err(StarError::Model(format!(
            "init_mod: non-finite value '{tok}' at zone {zone} column '{col}'"
        )));
    }
    Ok(val)
}

const fn net_composition_bucket(z: usize) -> usize {
    match z {
        0 => 0,   // neut
        1 => 1,   // h
        2 => 2,   // he
        6 => 3,   // c
        7 => 4,   // n
        8 => 5,   // o
        10 => 6,  // ne
        12 => 7,  // mg
        14 => 8,  // si
        16 => 9,  // s
        18 => 10, // ar
        20 => 11, // ca
        // `star/private/adjust_xyz.f90:342-343,431-432,533-536` accumulates
        // `Z = 28` (Ni) into `total_fe`, leaving bucket 14 zero.
        26 | 28 => 12, // fe
        27 => 13,      // co
        _ => 15,       // other
    }
}

fn z_to_bucket(z: f64) -> usize {
    let z_int = (0_u8..=118)
        .find(|&k| (f64::from(k) - z).abs() < 0.5)
        .map_or(15_usize, usize::from);
    net_composition_bucket(z_int)
}

struct NetRemap {
    old_buckets: Vec<usize>,
    new_buckets: Vec<usize>,
    is_from_old: Vec<bool>,
    same_species_set: bool,
}

const DEFAULT_LGT_LO_SET_NEW_ABUND: f64 = 5.2;
const DEFAULT_LGT_HI_SET_NEW_ABUND: f64 = 5.5;

#[derive(Debug, Clone, Copy)]
struct SetNewAbundParams {
    initial_z: f64,
    adjust: bool,
    lgt_lo: f64,
    lgt_hi: f64,
}

impl SetNewAbundParams {
    fn from_overrides(initial_z: f64, ov: &StartOverrides) -> Self {
        Self {
            initial_z,
            adjust: ov.adjust_abundances_for_new_isos.unwrap_or(true),
            lgt_lo: ov
                .lgt_lo_for_set_new_abundances
                .unwrap_or(DEFAULT_LGT_LO_SET_NEW_ABUND),
            lgt_hi: ov
                .lgt_hi_for_set_new_abundances
                .unwrap_or(DEFAULT_LGT_HI_SET_NEW_ABUND),
        }
    }
}

/// Evaluate the test `log10(T)` used for light-element (`Z <= 5`) abundance
/// injection (`get_test_lgT` in `star/private/adjust_xyz.f90:617-627`),
/// walking inward while `mlt_d[k] >= 100.0` (cm^2 s^-1).
#[must_use]
pub fn get_test_log10_t(
    ln_t: &[f64],
    mlt_d: &[f64],
    nz: usize,
    loc: usize,
) -> f64 {
    let mut lg_t = ln_t.get(loc).copied().unwrap_or(0.0) / LN10;
    let kmax = nz.min(ln_t.len()).min(mlt_d.len());
    for (k, &d) in mlt_d.iter().enumerate().take(kmax).skip(loc + 1) {
        if d < 100.0 {
            break;
        }
        lg_t = ln_t[k] / LN10;
    }
    lg_t
}

/// Apply `set_new_abundances` to an already-loaded model when switching from
/// `source` to `target` using `mlt_d` evaluated on `source` (cm^2 s^-1, one
/// entry per face, surface first).
///
/// # Errors
/// Returns [`StarError::Model`] if species charge resolution, abundance
/// totals, or `clean1` bounds fail.
pub fn apply_net_change(
    loaded: &mut LoadedModel,
    source: &Species,
    target: &Species,
    target_net_name: &str,
    ov: &StartOverrides,
    mlt_d: &[f64],
) -> Result<(), StarError> {
    let new_x = remap_species_major_for_net(
        &loaded.state.x,
        source.names(),
        &loaded.header.net_name,
        target,
        &loaded.state.ln_t,
        mlt_d,
        loaded.header.initial_z,
        ov,
    )?;
    loaded.state.x = new_x;
    loaded.header.net_name = target_net_name.to_owned();
    loaded.header.species_count = target.n();
    Ok(())
}

/// MESA's `s% mlt_D` that `get_test_lgT` reads when the network changes
/// (`adjust_xyz.f90:617-627`): the mixing coefficient of each face of
/// `state` (cm^2 s^-1, surface first) from its microphysics `derived` on
/// the old network and the convection settings `conv`. The one source of
/// `mlt_d` for [`apply_net_change`] at the start of a run and for the
/// change on a running star ([`crate::extend_net`]).
#[must_use]
pub fn net_change_mlt_d(
    state: &State,
    derived: &spyres_next_engine::state::Derived,
    conv: crate::mlt::Convection,
) -> Vec<f64> {
    crate::mixing::face_profile_with::<Exact>(state, derived, conv, &[])
        .iter()
        .map(|p| spyres_next_num::Real::val(p.1.d_mix))
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn remap_species_major_for_net(
    old_x: &SpeciesMajor,
    file_iso: &[String],
    source_net_name: &str,
    target: &Species,
    ln_t: &[f64],
    mlt_d: &[f64],
    initial_z: f64,
    ov: &StartOverrides,
) -> Result<SpeciesMajor, StarError> {
    let mut iso_map = Vec::new();
    for (offset, name) in file_iso.iter().enumerate() {
        if let Some(ti) = target.index(name) {
            iso_map.push((offset, ti));
        }
    }
    let cols = ZoneCols {
        total: 0,
        lnd: 0,
        lnt: 0,
        lnr: 0,
        lum: 0,
        dq: 0,
        v: None,
        u: None,
        rti: None,
        rot: None,
        vc: None,
        vc_name: None,
        iso_start: 0,
        file_iso: file_iso.to_vec(),
        iso_map,
    };
    let remap = build_net_remap(&cols, source_net_name, target)?;
    let nz = old_x.n_zones();
    let ns = target.n();
    let mut out = SpeciesMajor::zeros(ns, nz);
    if remap.same_species_set {
        for &(offset, ti) in &cols.iso_map {
            for k in 0..nz {
                out.set(ti, k, old_x.get(offset, k));
            }
        }
        return Ok(out);
    }
    let params = SetNewAbundParams::from_overrides(initial_z, ov);
    let mut old_row = vec![0.0_f64; file_iso.len()];
    let mut new_row = vec![0.0_f64; ns];
    for k in 0..nz {
        for (offset, slot) in old_row.iter_mut().enumerate() {
            *slot = old_x.get(offset, k);
        }
        let lg_t = get_test_log10_t(ln_t, mlt_d, nz, k);
        remap_net_change_row(
            k + 1,
            &old_row,
            &cols,
            target,
            &remap,
            lg_t,
            params,
            &mut new_row,
        )?;
        for (s, &val) in new_row.iter().enumerate() {
            out.set(s, k, val);
        }
    }
    Ok(out)
}

fn build_net_remap(
    cols: &ZoneCols,
    source_net_name: &str,
    target: &Species,
) -> Result<NetRemap, StarError> {
    let mut net_species = None;
    let mut old_buckets = Vec::with_capacity(cols.file_iso.len());
    for name in &cols.file_iso {
        let z = if let Some(ti) = target.index(name) {
            target.z()[ti]
        } else {
            if net_species.is_none() {
                let sp = spyres_next_micro::species_of_net(source_net_name)
                    .map_err(|e| {
                        StarError::Model(format!(
                            "init_mod: net_change cannot resolve source \
                             species '{name}' from net '{source_net_name}': {e}"
                        ))
                    })?;
                net_species = Some(sp);
            }
            let Some(found) = net_species
                .as_deref()
                .and_then(|sp| sp.iter().find(|s| s.name == *name))
            else {
                return Err(StarError::Model(format!(
                    "init_mod: net_change cannot determine charge Z for \
                     source species '{name}' (not in target or net \
                     '{source_net_name}')"
                )));
            };
            found.z
        };
        old_buckets.push(z_to_bucket(z));
    }
    let new_buckets: Vec<usize> =
        target.z().iter().map(|&z| z_to_bucket(z)).collect();
    let mut is_from_old = vec![false; target.n()];
    for &(_, ti) in &cols.iso_map {
        is_from_old[ti] = true;
    }
    let same_species_set = cols.file_iso.len() == target.n()
        && is_from_old.iter().all(|&present| present);
    Ok(NetRemap {
        old_buckets,
        new_buckets,
        is_from_old,
        same_species_set,
    })
}

#[allow(clippy::too_many_arguments)]
fn remap_net_change_row(
    zone: usize,
    old_row: &[f64],
    cols: &ZoneCols,
    target: &Species,
    remap: &NetRemap,
    lg_t: f64,
    params: SetNewAbundParams,
    new_row: &mut [f64],
) -> Result<(), StarError> {
    const MAX_SUM_ABS: f64 = 10.0;
    const XSUM_TOL: f64 = 1.0e-2;
    const TINY_X: f64 = 1.0e-99;

    // `set_x_new` / `set_new_abundances` (`star/private/adjust_xyz.f90:203-629`)
    // matching frozen `spyres_star::micro::micro::remap_xa_for_network`.
    let zsol = spyres_chem::ag89_zsol();
    let zfrac = params.initial_z / zsol;

    new_row.fill(0.0);
    let mut old_totals = [0.0_f64; 16];
    for (offset, &b) in remap.old_buckets.iter().enumerate() {
        old_totals[b] += old_row[offset];
    }
    for &(offset, ti) in &cols.iso_map {
        new_row[ti] = old_row[offset];
    }
    for j in 0..target.n() {
        if remap.is_from_old[j] {
            continue;
        }
        if !params.adjust {
            new_row[j] = 0.0;
        } else if target.z()[j] > 5.5 {
            let xsol = spyres_chem::chem_xsol(&target.names()[j]);
            new_row[j] = zfrac * xsol;
        } else if lg_t >= params.lgt_hi {
            new_row[j] = 0.0;
        } else {
            let xsol = spyres_chem::chem_xsol(&target.names()[j]);
            if lg_t > params.lgt_lo {
                let phase =
                    (lg_t - params.lgt_lo) / (params.lgt_hi - params.lgt_lo);
                new_row[j] = (xsol * 0.5) * (1.0 + spyres_math::cospi(phase));
            } else {
                new_row[j] = xsol;
            }
        }
    }

    let mut totals = [0.0_f64; 16];
    for (j, &b) in remap.new_buckets.iter().enumerate() {
        totals[b] += new_row[j];
    }
    let mut did = [false; 16];
    for (j, &b) in remap.new_buckets.iter().enumerate() {
        if totals[b] > 0.0 {
            new_row[j] = (new_row[j] * old_totals[b]) / totals[b];
            did[b] = true;
        }
    }
    let last = target.n() - 1;
    for (&old_total, &did_flag) in old_totals.iter().zip(&did) {
        if old_total > 0.0 && !did_flag {
            new_row[last] += old_total;
        }
    }

    let pre_clean_sum: f64 = new_row.iter().sum();
    if !pre_clean_sum.is_finite() || (pre_clean_sum - 1.0).abs() > 0.1 {
        return Err(StarError::Model(format!(
            "init_mod: set_new_abundances sum out of range at zone {zone}: \
             {pre_clean_sum}"
        )));
    }
    let abs_sum: f64 = new_row.iter().map(|v| v.abs()).sum();
    if !abs_sum.is_finite() || abs_sum > MAX_SUM_ABS {
        return Err(StarError::Model(format!(
            "init_mod: clean1 invalid abundance sum at zone {zone}: {abs_sum}"
        )));
    }
    // `do_clean1` (`net/private/net_eval.f90:822-850`): explicit threshold
    // comparisons leave `NaN` untouched.
    #[allow(clippy::manual_clamp)]
    for val in &mut *new_row {
        if *val < TINY_X {
            *val = TINY_X;
        } else if *val > 1.0 {
            *val = 1.0;
        }
    }
    let xsum: f64 = new_row.iter().sum();
    if !xsum.is_finite() || (xsum - 1.0).abs() > XSUM_TOL {
        return Err(StarError::Model(format!(
            "init_mod: clean1 mass-fraction sum out of tolerance at zone \
             {zone}: {xsum}"
        )));
    }
    for val in &mut *new_row {
        *val /= xsum;
    }
    Ok(())
}

struct ZoneCols {
    total: usize,
    lnd: usize,
    lnt: usize,
    lnr: usize,
    lum: usize,
    dq: usize,
    v: Option<usize>,
    u: Option<usize>,
    rti: Option<usize>,
    /// `(omega, j_rot)` column indices.
    rot: Option<(usize, usize)>,
    vc: Option<usize>,
    vc_name: Option<String>,
    iso_start: usize,
    file_iso: Vec<String>,
    /// `(file_iso_offset, target_species_idx)` pairs matching by name.
    iso_map: Vec<(usize, usize)>,
}

/// The `(omega, j_rot)` column indices, both present exactly when the
/// file's rotation bits are set.
fn rotation_cols(
    flags: ModFileFlags,
    omega: Option<usize>,
    j_rot: Option<usize>,
) -> Result<Option<(usize, usize)>, StarError> {
    let word =
        |c: Option<usize>| if c.is_some() { "present" } else { "missing" };
    match (omega, j_rot) {
        (Some(w), Some(j)) if flags.has_rotation() => Ok(Some((w, j))),
        (None, None) if !flags.has_rotation() => Ok(None),
        _ => Err(StarError::Model(format!(
            "init_mod: file_type rotation bits {} but columns omega {} and \
             j_rot {}",
            if flags.has_rotation() { "set" } else { "clear" },
            word(omega),
            word(j_rot),
        ))),
    }
}

/// `j_rot` of a zone row; the `omega` beside it is checked as a number and
/// dropped, as MESA forms `omega = j_rot / i_rot` on load
/// (`init_model.f90:107-116`).
fn row_j_rot(
    toks: &[&str],
    (wi, ji): (usize, usize),
    zone: usize,
) -> Result<f64, StarError> {
    parse_zone_f64(toks[1 + wi], zone, "omega")?;
    parse_zone_f64(toks[1 + ji], zone, "j_rot")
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
    let mut u = None;
    let mut rti = None;
    let mut omega = None;
    let mut j_rot = None;
    let mut vc = None;
    let mut vc_name = None;
    for (idx, &col) in pre.iter().enumerate() {
        match col {
            "lnd" | "lnT" | "lnR" | "L" | "dq" => {}
            "v" => v = Some(idx),
            "u" => u = Some(idx),
            "alpha_RTI" | "alpha_rti" => rti = Some(idx),
            "omega" => omega = Some(idx),
            "j_rot" => j_rot = Some(idx),
            "mlt_vc" | "conv_vel" => {
                vc = Some(idx);
                vc_name = Some(col.to_owned());
            }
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
    if !flags.has_vel() && v.is_some() {
        return Err(StarError::Model(
            "init_mod: column 'v' present, but file_type velocity bit 3 is clear"
                .to_owned(),
        ));
    }
    if flags.has_u() != u.is_some() {
        return Err(StarError::Model(format!(
            "init_mod: file_type u bit 9 is {}, but column 'u' is {}",
            if flags.has_u() { "set" } else { "clear" },
            if u.is_some() { "present" } else { "missing" }
        )));
    }
    if flags.has_rti() != rti.is_some() {
        return Err(StarError::Model(format!(
            "init_mod: file_type RTI bit 7 is {}, but column 'alpha_RTI' is {}",
            if flags.has_rti() { "set" } else { "clear" },
            if rti.is_some() { "present" } else { "missing" }
        )));
    }
    let rot = rotation_cols(flags, omega, j_rot)?;
    if flags.has_mlt_vc() && vc.is_none() {
        return Err(StarError::Model(
            "init_mod: file_type sets mlt_vc bit 5, but neither 'mlt_vc' nor \
             'conv_vel' is present"
                .to_owned(),
        ));
    }
    if !flags.has_mlt_vc() {
        if let Some(name) = vc_name.as_deref() {
            return Err(StarError::Model(format!(
                "init_mod: column '{name}' present, but file_type mlt_vc bit 5 \
                 is clear"
            )));
        }
    }

    let sp_map = resolve_species_map(file_iso, target, net_change)?;
    Ok(ZoneCols {
        total: header_cols.len(),
        lnd,
        lnt,
        lnr,
        lum,
        dq,
        v,
        u,
        rti,
        rot,
        vc,
        vc_name,
        iso_start,
        file_iso: sp_map.file_iso,
        iso_map: sp_map.iso_map,
    })
}

struct SpeciesMap {
    file_iso: Vec<String>,
    iso_map: Vec<(usize, usize)>,
}

fn resolve_species_map(
    file_iso: &[&str],
    target: &Species,
    net_change: bool,
) -> Result<SpeciesMap, StarError> {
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
    Ok(SpeciesMap {
        file_iso: file_iso.iter().map(|&s| s.to_owned()).collect(),
        iso_map,
    })
}

// One pass over the zone table, as `read1_model` (`read_model.f90:524-670`).
#[allow(clippy::too_many_lines)]
fn read_zone_table<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    hdr: &ModHeader,
    cols: &ZoneCols,
    target: &Species,
    overrides: &StartOverrides,
    mlt_d: &[f64],
) -> Result<(State, Option<Vec<f64>>), StarError> {
    let nz = hdr.n_shells;
    let ns = target.n();
    let mut ln_rho = vec![0.0_f64; nz];
    let mut ln_t = vec![0.0_f64; nz];
    let mut ln_r = vec![0.0_f64; nz];
    let mut lum = vec![0.0_f64; nz];
    let mut dq = vec![0.0_f64; nz];
    let mut vel = cols.v.map(|_| vec![0.0_f64; nz]);
    let mut u = cols.u.map(|_| vec![0.0_f64; nz]);
    let mut alpha_rti = cols.rti.map(|_| vec![0.0_f64; nz]);
    let mut j_rot = cols.rot.map(|_| vec![0.0_f64; nz]);
    let mut mlt_vc = cols.vc.map(|_| vec![0.0_f64; nz]);
    let mut x = SpeciesMajor::zeros(ns, nz);
    let remap = if overrides.net_change {
        Some(build_net_remap(cols, &hdr.net_name, target)?)
    } else {
        None
    };
    let need_remap = remap.as_ref().is_some_and(|r| !r.same_species_set);
    let params = SetNewAbundParams::from_overrides(hdr.initial_z, overrides);
    let mut old_row = vec![0.0_f64; cols.file_iso.len()];
    let mut old_rows: Vec<Vec<f64>> = if need_remap {
        Vec::with_capacity(nz)
    } else {
        Vec::new()
    };
    let mut new_row = vec![0.0_f64; ns];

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
        let zone = k + 1;
        if toks.len() < 1 + cols.total {
            return Err(StarError::Model(format!(
                "init_mod: short row at zone {zone}: expected {}, got {}",
                1 + cols.total,
                toks.len()
            )));
        }
        let j = toks[0].parse::<usize>().unwrap_or(0);
        if j != zone {
            return Err(StarError::Model(format!(
                "init_mod: zone index mismatch at row {zone}: got {j}, \
                 expected {zone}"
            )));
        }
        ln_rho[k] = parse_zone_f64(toks[1 + cols.lnd], zone, "lnd")?;
        ln_t[k] = parse_zone_f64(toks[1 + cols.lnt], zone, "lnT")?;
        ln_r[k] = parse_zone_f64(toks[1 + cols.lnr], zone, "lnR")?;
        lum[k] = parse_zone_f64(toks[1 + cols.lum], zone, "L")?;
        dq[k] = parse_zone_f64(toks[1 + cols.dq], zone, "dq")?;
        if let (Some(vi), Some(dst)) = (cols.v, vel.as_mut()) {
            dst[k] = parse_zone_f64(toks[1 + vi], zone, "v")?;
        }
        if let (Some(ui), Some(dst)) = (cols.u, u.as_mut()) {
            dst[k] = parse_zone_f64(toks[1 + ui], zone, "u")?;
        }
        if let (Some(ri), Some(dst)) = (cols.rti, alpha_rti.as_mut()) {
            dst[k] = parse_zone_f64(toks[1 + ri], zone, "alpha_RTI")?;
        }
        if let (Some(c), Some(dst)) = (cols.rot, j_rot.as_mut()) {
            dst[k] = row_j_rot(&toks, c, zone)?;
        }
        if let (Some(ci), Some(dst), Some(cname)) =
            (cols.vc, mlt_vc.as_mut(), cols.vc_name.as_deref())
        {
            dst[k] = parse_zone_f64(toks[1 + ci], zone, cname)?;
        }
        for (offset, name) in cols.file_iso.iter().enumerate() {
            old_row[offset] =
                parse_zone_f64(toks[1 + cols.iso_start + offset], zone, name)?;
        }
        if need_remap {
            old_rows.push(old_row.clone());
        } else {
            for &(offset, ti) in &cols.iso_map {
                x.set(ti, k, old_row[offset]);
            }
        }
        k += 1;
    }

    if let Some(rm) = remap.as_ref().filter(|r| !r.same_species_set) {
        for (k, row) in old_rows.iter().enumerate() {
            let lg_t = get_test_log10_t(&ln_t, mlt_d, nz, k);
            remap_net_change_row(
                k + 1,
                row,
                cols,
                target,
                rm,
                lg_t,
                params,
                &mut new_row,
            )?;
            for (s, &val) in new_row.iter().enumerate() {
                x.set(s, k, val);
            }
        }
    }

    let (mut state, mlt_vc) =
        assemble_zone_state(hdr, dq, ln_rho, ln_t, ln_r, lum, vel, mlt_vc, x);
    state.j_rot = j_rot;
    state.u = u;
    if let Some(a) = alpha_rti {
        crate::rti::store_alpha(&mut state, a);
    }
    Ok((state, mlt_vc))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_zone_state(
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
        u: None,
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

fn neumaier_sum_rev(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values.iter().rev() {
        let t = sum + x;
        comp += if sum.abs() >= x.abs() {
            (sum - t) + x
        } else {
            (x - t) + sum
        };
        sum = t;
    }
    sum + comp
}

pub(crate) fn remove_center_at(
    loaded: &mut LoadedModel,
    k: usize,
    adjust_l_center: bool,
    set_zero_v_center: bool,
) -> Result<usize, StarError> {
    if k == 0 {
        return Ok(0);
    }
    let nz = loaded.state.n_zones();
    let new_m_center =
        loaded.state.inner.m + neumaier_sum_rev(&loaded.state.dm[k..]);
    let new_xmstar = neumaier_sum_rev(&loaded.state.dm[..k]);
    let new_r_center = Exact::exp(loaded.state.ln_r[k]);
    let new_l_center = if adjust_l_center {
        loaded.state.lum[k]
    } else {
        loaded.state.inner.l
    };
    let new_v_center = if set_zero_v_center {
        0.0
    } else if let Some(u) = &loaded.state.u {
        if !u[k].is_finite() {
            return Err(StarError::Model(format!(
                "init_mod: non-finite center u({k}) = {} in remove_center",
                u[k]
            )));
        }
        u[k]
    } else if let Some(vel) = &loaded.state.vel {
        if !vel[k].is_finite() {
            return Err(StarError::Model(format!(
                "init_mod: non-finite center v({k}) = {} in remove_center",
                vel[k]
            )));
        }
        vel[k]
    } else {
        0.0
    };

    loaded.state.inner = InnerBoundary {
        m: new_m_center,
        r: new_r_center,
        l: new_l_center,
    };
    loaded.state.dm.truncate(k);
    loaded.state.ln_rho.truncate(k);
    loaded.state.ln_t.truncate(k);
    loaded.state.ln_r.truncate(k);
    loaded.state.lum.truncate(k);
    if let Some(vel) = &mut loaded.state.vel {
        vel.truncate(k);
    }
    if let Some(u) = &mut loaded.state.u {
        u.truncate(k);
    }
    if let Some(j_rot) = &mut loaded.state.j_rot {
        j_rot.truncate(k);
    }
    for field in &mut loaded.state.fields {
        field.values.truncate(k);
    }
    let ns = loaded.state.x.n_species();
    let mut new_x = SpeciesMajor::zeros(ns, k);
    for s in 0..ns {
        new_x
            .species_mut(s)
            .copy_from_slice(&loaded.state.x.species(s)[..k]);
    }
    loaded.state.x = new_x;

    loaded.header.n_shells = k;
    loaded.header.xmstar = Some(new_xmstar);
    loaded.header.r_center = new_r_center;
    loaded.header.l_center = new_l_center;
    loaded.header.v_center = new_v_center;
    Ok(nz - k)
}

/// Removes inner core zones starting at the first zone from the surface where
/// `T(k) >= temperature`, setting `State::inner` (`m`, `r`, `l`) and
/// `ModHeader` (`n_shells`, `xmstar`, `r_center`, `l_center`, `v_center`) to
/// match MESA `do_remove_center_by_temperature` / `do_remove_center`
/// (`star/private/remove_shells.f90:75-93, 609-700`).
///
/// # Errors
/// Returns [`StarError::Model`] if `temperature` is negative or non-finite, if
/// no zone reaches `temperature` (`ierr = -1`), or if a non-zeroed `u[k]` or
/// `vel[k]` is non-finite.
pub fn remove_initial_center_by_temperature(
    loaded: &mut LoadedModel,
    temperature: f64,
    adjust_l_center: bool,
    set_zero_v_center: bool,
) -> Result<usize, StarError> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(StarError::Model(format!(
            "init_mod: remove_initial_center_by_temperature = {temperature} \
             must be finite and >= 0"
        )));
    }
    if temperature == 0.0 {
        return Ok(0);
    }
    let nz = loaded.state.n_zones();
    let Some(k) =
        (0..nz).find(|&i| Exact::exp(loaded.state.ln_t[i]) >= temperature)
    else {
        return Err(StarError::Model(format!(
            "init_mod: remove_initial_center_by_temperature found no zone \
             with T >= {temperature:e} K"
        )));
    };
    remove_center_at(loaded, k, adjust_l_center, set_zero_v_center)
}

/// Removes inner core zones starting at the first zone from the surface where
/// dimensionless specific entropy `s(k) = exp(lnS(k)) / (N_A k_B) <= entropy`
/// (`star/private/remove_shells.f90:452-470`, `report.f90:278`).
///
/// # Errors
/// Returns [`StarError::Model`] if `entropy` is negative or non-finite, if the
/// EOS fails, if no zone satisfies `s(k) <= entropy`, or if a non-zeroed
/// `u[k]` or `vel[k]` is non-finite.
pub fn remove_initial_center_by_entropy(
    loaded: &mut LoadedModel,
    target: &Species,
    entropy: f64,
    adjust_l_center: bool,
    set_zero_v_center: bool,
    eos_cfg: spyres_eos::EosConfig,
) -> Result<usize, StarError> {
    if !entropy.is_finite() || entropy < 0.0 {
        return Err(StarError::Model(format!(
            "init_mod: remove_initial_center_by_entropy = {entropy} \
             must be finite and >= 0"
        )));
    }
    if entropy == 0.0 {
        return Ok(0);
    }
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = target
        .names()
        .iter()
        .map(|name| {
            catalog.get_by_name(name).map(|e| e.chem_id).ok_or_else(|| {
                StarError::Model(format!("init_mod: unknown isotope {name}"))
            })
        })
        .collect::<Result<_, _>>()?;
    let eos = spyres_next_eos::FastEos::with_config(chem_id, eos_cfg)
        .map_err(|e| StarError::Model(format!("FastEos::with_config: {e}")))?;
    let nz = loaded.state.n_zones();
    let ns = loaded.state.x.n_species();
    let inv_scale = 1.0 / (AVO * BOLTZM);
    let mut xa = vec![0.0_f64; ns];
    let mut cut = None;
    for k in 0..nz {
        for (i, slot) in xa.iter_mut().enumerate() {
            *slot = loaded.state.x.get(i, k);
        }
        let z = eos
            .eval_zone(loaded.state.ln_rho[k], loaded.state.ln_t[k], &xa, k)
            .map_err(|e| {
                StarError::Model(format!(
                    "init_mod: EOS failed in remove_initial_center_by_entropy \
                     at zone {k}: {e}"
                ))
            })?;
        let s_dim = Exact::exp(z.res[spyres_eos::I_LN_S]) * inv_scale;
        if !s_dim.is_finite() {
            return Err(StarError::Model(format!(
                "init_mod: non-finite entropy at zone {k} in \
                 remove_initial_center_by_entropy"
            )));
        }
        if s_dim <= entropy {
            cut = Some(k);
            break;
        }
    }
    let Some(k) = cut else {
        return Err(StarError::Model(format!(
            "init_mod: remove_initial_center_by_entropy found no zone with \
             entropy <= {entropy:e}"
        )));
    };
    remove_center_at(loaded, k, adjust_l_center, set_zero_v_center)
}

/// Sets every zone of `state` to the uniform composition requested by
/// `set_uniform_initial_composition` (`star/private/adjust_xyz.f90:891-907,
/// 1096-1149`).
///
/// # Errors
/// Returns [`StarError::Model`] if any mass fraction is non-finite or below
/// `-1e-15`, if `h1 + h2 + he3 + he4 > 1 + 1e-15`, if an isotope is absent
/// from the built-in catalog, or if `standard_metals_xa` rejects
/// `initial_zfracs` or missing `h1`.
pub fn set_uniform_initial_composition(
    state: &mut State,
    target: &Species,
    comp: &UniformCompOverride,
) -> Result<(), StarError> {
    const TINY: f64 = 1.0e-15;
    for (name, val) in [
        ("initial_h1", comp.h1),
        ("initial_h2", comp.h2),
        ("initial_he3", comp.he3),
        ("initial_he4", comp.he4),
    ] {
        if !val.is_finite() || (val < 0.0 && val.abs() > TINY) {
            return Err(StarError::Model(format!(
                "init_mod: {name} = {val} must be finite and >= -{TINY:e}"
            )));
        }
    }
    let light_sum = comp.h1 + comp.h2 + comp.he3 + comp.he4;
    if light_sum > 1.0 + TINY {
        return Err(StarError::Model(format!(
            "init_mod: initial_h1 + initial_h2 + initial_he3 + initial_he4 = \
             {light_sum} > 1 + {TINY:e}"
        )));
    }
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = target
        .names()
        .iter()
        .map(|name| {
            catalog.get_by_name(name).map(|e| e.chem_id).ok_or_else(|| {
                StarError::Model(format!("init_mod: unknown isotope {name}"))
            })
        })
        .collect::<Result<_, _>>()?;
    let xa = crate::init_prems::standard_metals_xa(
        &chem_id,
        catalog,
        comp.h1,
        comp.h2,
        comp.he3,
        comp.he4,
        comp.initial_zfracs,
        comp.dump_missing_metals_into_heaviest,
    )?;
    let nz = state.n_zones();
    for (s, &val) in xa.iter().enumerate() {
        state.x.species_mut(s)[..nz].fill(val);
    }
    Ok(())
}

/// MESA's `do_clean1` on one cell's fractions `xa`
/// (`net_eval.f90:822-850`): when `max_sum_abs > 1`, absolute fractions
/// summing above it (or to a non-finite value) are an error; each fraction is clamped to `[1d-99, 1]`,
/// fractions whose clamped sum is away from 1 by more than `xsum_tol` are
/// an error, and the cell is divided by its sum.
///
/// # Errors
/// The two sums out of bounds.
pub fn clean1(
    xa: &mut [f64],
    max_sum_abs: f64,
    xsum_tol: f64,
) -> Result<(), String> {
    if max_sum_abs > 1.0 {
        let abs_sum: f64 = xa.iter().map(|x| x.abs()).sum();
        if !abs_sum.is_finite() || abs_sum > max_sum_abs {
            return Err(format!(
                "clean1: the fractions sum to {abs_sum} in absolute value \
                 (net_eval.f90:832-837)"
            ));
        }
    }
    let mut sum = 0.0;
    for x in xa.iter_mut() {
        *x = x.clamp(1e-99, 1.0);
        sum += *x;
    }
    if (sum - 1.0).abs() > xsum_tol {
        return Err(format!(
            "clean1: the fractions sum to {sum} (net_eval.f90:844-848)"
        ));
    }
    for x in xa.iter_mut() {
        *x /= sum;
    }
    Ok(())
}

/// MESA's `clean_up_fractions` over every cell: [`clean1`] on each.
///
/// # Errors
/// [`clean1`]'s, naming the cell (1-based, MESA's `k`).
pub fn clean_up_fractions(
    state: &mut State,
    max_sum_abs: f64,
    xsum_tol: f64,
) -> Result<(), String> {
    let ns = state.x.n_species();
    let mut xa = vec![0.0; ns];
    for k in 0..state.n_zones() {
        for (j, x) in xa.iter_mut().enumerate() {
            *x = state.x.get(j, k);
        }
        clean1(&mut xa, max_sum_abs, xsum_tol)
            .map_err(|e| format!("cell {}: {e}", k + 1))?;
        for (j, &x) in xa.iter().enumerate() {
            state.x.species_mut(j)[k] = x;
        }
    }
    Ok(())
}

/// MESA's `get_average_Y_and_Z` over the whole star
/// (`star_utils.f90:215-241`): the mass averages of helium (`he4 + he3`)
/// and of the metals, `1 - X - Y` with `X` counting `h1 + h2`; `(Y, Z)`.
///
/// # Errors
/// A network without `h1` or `he4`.
pub fn average_y_z(
    state: &State,
    species: &Species,
) -> Result<(f64, f64), StarError> {
    let idx = |n: &str| species.names().iter().position(|s| s == n);
    let (Some(h1), Some(he4)) = (idx("h1"), idx("he4")) else {
        return Err(StarError::Model(
            "average Y and Z: the network has no h1 or he4".into(),
        ));
    };
    let (h2, he3) = (idx("h2"), idx("he3"));
    let (mut m, mut mh, mut mhe) = (0.0, 0.0, 0.0);
    for k in 0..state.n_zones() {
        let dm = state.dm[k];
        m += dm;
        mh += dm * state.x.get(h1, k);
        if let Some(j) = h2 {
            mh += dm * state.x.get(j, k);
        }
        mhe += dm * state.x.get(he4, k);
        if let Some(j) = he3 {
            mhe += dm * state.x.get(j, k);
        }
    }
    Ok((mhe / m, (m - (mh + mhe)) / m))
}

/// Mass-averaged `Z` in cells `klo..=khi` (`eval_current_z`,
/// `star_utils.f90`).
///
/// # Errors
/// When the network has no `h1` or `he4`, or the cell range is empty.
pub fn eval_current_z_range(
    state: &State,
    species: &Species,
    klo: usize,
    khi: usize,
) -> Result<f64, StarError> {
    let idx = |n: &str| species.names().iter().position(|s| s == n);
    let (Some(h1), Some(he4)) = (idx("h1"), idx("he4")) else {
        return Err(StarError::Model(
            "eval_current_z: the network has no h1 or he4".into(),
        ));
    };
    let (h2, he3) = (idx("h2"), idx("he3"));
    let nz = state.n_zones();
    if klo > khi || khi >= nz {
        return Err(StarError::Model(format!(
            "eval_current_z: invalid cell range {klo}..={khi} for nz={nz}"
        )));
    }
    let (mut m, mut mh, mut mhe) = (0.0, 0.0, 0.0);
    for k in klo..=khi {
        let dm = state.dm[k];
        m += dm;
        mh += dm * state.x.get(h1, k);
        if let Some(j) = h2 {
            mh += dm * state.x.get(j, k);
        }
        mhe += dm * state.x.get(he4, k);
        if let Some(j) = he3 {
            mhe += dm * state.x.get(j, k);
        }
    }
    Ok((m - (mh + mhe)) / m)
}

/// Mass-averaged `Y` (`he3` + `he4`) in cells `klo..=khi` (`eval_current_y`,
/// `star_utils.f90`).
///
/// # Errors
/// When the network has no `he4`, or the cell range is empty.
pub fn eval_current_y_range(
    state: &State,
    species: &Species,
    klo: usize,
    khi: usize,
) -> Result<f64, StarError> {
    let idx = |n: &str| species.names().iter().position(|s| s == n);
    let Some(he4) = idx("he4") else {
        return Err(StarError::Model(
            "eval_current_y: the network has no he4".into(),
        ));
    };
    let he3 = idx("he3");
    let nz = state.n_zones();
    if klo > khi || khi >= nz {
        return Err(StarError::Model(format!(
            "eval_current_y: invalid cell range {klo}..={khi} for nz={nz}"
        )));
    }
    let (mut m, mut mhe) = (0.0, 0.0);
    for k in klo..=khi {
        let dm = state.dm[k];
        m += dm;
        mhe += dm * state.x.get(he4, k);
        if let Some(j) = he3 {
            mhe += dm * state.x.get(j, k);
        }
    }
    Ok(mhe / m)
}

/// Zone index `k` (0-based, surface first) such that `q(k) >= q > q(k)-dq(k)`
/// (`star_utils.f90:309-326`).
#[must_use]
pub fn k_for_q(state: &State, q: f64) -> usize {
    let nz = state.n_zones();
    if nz == 0 {
        return 0;
    }
    let dm_tot: f64 = state.dm.iter().sum();
    if q >= 1.0 || dm_tot <= 0.0 {
        return 0;
    }
    let mut m_below = dm_tot;
    for (k, &dm_k) in state.dm.iter().enumerate().take(nz.saturating_sub(1)) {
        let q_next = (m_below - dm_k) / dm_tot;
        if q > q_next {
            return k;
        }
        m_below -= state.dm[k];
    }
    nz - 1
}

/// Scales the metals of `state` in cells `klo..=khi` to mass-averaged
/// `new_z` (MESA's `set_z`, `adjust_xyz.f90:1223-1353`).
///
/// # Errors
/// Same error conditions as [`set_z`], plus invalid `klo..=khi`.
pub fn set_z_range(
    state: &mut State,
    species: &Species,
    new_z: f64,
    klo: usize,
    khi: usize,
) -> Result<(), StarError> {
    let idx = |n: &str| species.names().iter().position(|s| s == n);
    let (Some(h1), Some(he4)) = (idx("h1"), idx("he4")) else {
        return Err(StarError::Model(
            "set_z: the network has no h1 or he4".into(),
        ));
    };
    let he3 = idx("he3");
    let ns = species.names().len();
    let nz = state.n_zones();
    if klo > khi || khi >= nz {
        return Err(StarError::Model(format!(
            "set_z: invalid cell range {klo}..={khi} for nz={nz}"
        )));
    }
    clean_up_fractions(state, 10.0, 1e-2)
        .map_err(|e| StarError::Model(format!("set_z: {e}")))?;
    let z0 = eval_current_z_range(state, species, klo, khi)?;
    if z0 <= 0.0 && new_z > 0.0 {
        return Err(StarError::Model(format!(
            "set_z: the star has z = {z0}; no metals to scale to {new_z}"
        )));
    }
    let frac_z = new_z / z0;
    if (1.0 - frac_z).abs() < 1e-20 {
        return Ok(());
    }
    let is_xy = |i: usize| i == h1 || i == he4 || Some(i) == he3;
    for k in klo..=khi {
        let mut old_xy = 0.0;
        for i in (0..ns).rev() {
            if is_xy(i) {
                old_xy += state.x.get(i, k);
            }
        }
        let old_z = 1.0 - old_xy;
        let mut sum_z = 0.0;
        for i in (0..ns).rev() {
            if is_xy(i) {
                continue;
            }
            let x = state.x.get(i, k) * frac_z;
            state.x.species_mut(i)[k] = x;
            sum_z += x;
        }
        if old_z < 1.0 {
            let frac_xy = (1.0 - old_z * frac_z) / old_xy;
            for i in [Some(h1), he3, Some(he4)].into_iter().flatten() {
                let x = state.x.get(i, k) * frac_xy;
                state.x.species_mut(i)[k] = x;
            }
        } else {
            state.x.species_mut(h1)[k] = (1.0 - sum_z) / 2.0;
            if let Some(j) = he3 {
                state.x.species_mut(j)[k] = 0.0;
            }
            state.x.species_mut(he4)[k] = (1.0 - sum_z) / 2.0;
        }
        let mut sumfracs = 0.0;
        for i in (0..ns).rev() {
            sumfracs += state.x.get(i, k);
        }
        for i in 0..ns {
            let x = state.x.get(i, k) / sumfracs;
            if !x.is_finite() {
                return Err(StarError::Model(format!(
                    "set_z failed - bad mass fraction in cell {} \
                     (adjust_xyz.f90:1336-1348)",
                    k + 1
                )));
            }
            state.x.species_mut(i)[k] = x;
        }
    }
    let z1 = eval_current_z_range(state, species, klo, khi)?;
    if (z1 - new_z).abs() > 1e-8 || !z1.is_finite() {
        return Err(StarError::Model(format!(
            "set_z failed: z {z1} after scaling {z0} to {new_z} \
             (adjust_xyz.f90:1268-1289)"
        )));
    }
    Ok(())
}

/// Adjusts the `h1`/`he4` ratio in cells `klo..=khi` so the mass-averaged
/// helium fraction equals `y`, holding `he3` and `Z` fixed (MESA's `set_y`,
/// `adjust_xyz.f90:647-713`).
///
/// # Errors
/// When the network has no `h1` or `he4`, or the cell range is invalid.
pub fn set_y_range(
    state: &mut State,
    species: &Species,
    y: f64,
    klo: usize,
    khi: usize,
) -> Result<(), StarError> {
    let idx = |n: &str| species.names().iter().position(|s| s == n);
    let (Some(h1), Some(he4)) = (idx("h1"), idx("he4")) else {
        return Err(StarError::Model(
            "set_y: the network has no h1 or he4".into(),
        ));
    };
    let he3 = idx("he3");
    let nz = state.n_zones();
    if klo > khi || khi >= nz {
        return Err(StarError::Model(format!(
            "set_y: invalid cell range {klo}..={khi} for nz={nz}"
        )));
    }
    let set_ratio = |st: &mut State, ratio: f64| {
        for k in klo..=khi {
            let xsum = st.x.get(h1, k) + st.x.get(he4, k);
            let x2 = xsum / (1.0 + ratio);
            st.x.species_mut(he4)[k] = x2;
            st.x.species_mut(h1)[k] = xsum - x2;
        }
    };
    if y == 0.0 {
        set_ratio(state, 0.0);
    }
    let avg = |st: &State, j: usize| -> f64 {
        let mut m = 0.0;
        let mut mx = 0.0;
        for k in klo..=khi {
            m += st.dm[k];
            mx += st.dm[k] * st.x.get(j, k);
        }
        mx / m
    };
    let xh1 = avg(state, h1);
    let xhe3 = he3.map_or(0.0, |j| avg(state, j));
    let xhe4 = avg(state, he4);
    let z = 1.0 - (xh1 + xhe3 + xhe4);
    let desired_xhe4 = y - xhe3;
    let desired_xh1 = 1.0 - z - y;
    let ratio = if desired_xh1 <= 0.0 {
        0.0
    } else if desired_xhe4 <= 0.0 {
        1.0
    } else {
        desired_xh1 / desired_xhe4
    };
    set_ratio(state, ratio);
    Ok(())
}

/// MESA's `set_z(s, new_z, 1, nz)` (`star/private/adjust_xyz.f90:1223-1353`):
/// the fractions cleaned (`clean_up_fractions` with `max_sum_abs = 10`,
/// `xsum_tol = 1d-2`, `net_eval.f90:822-850`), then, unless `new_z /
/// z = 1` within `1d-20`, every species but `h1`, `he3` and `he4` scaled by
/// `new_z / z` in each cell, `h1`, `he3` and `he4` scaled to fill the rest
/// (or split evenly between `h1` and `he4` in a cell with none), and the
/// cell normalised. `z` is the mass-averaged metallicity of
/// `get_average_Y_and_Z` (`star_utils.f90:215-241`), which counts `h2` as
/// hydrogen, while the scaling counts it as a metal, as MESA does.
///
/// # Errors
/// A cell whose fractions sum away from 1 by more than `1d-2` or whose
/// absolute sum passes 10, a star with no metals asked for some, a
/// network without `h1` or `he4`, a non-finite result, and an end
/// metallicity more than `1d-8` from `new_z`.
pub fn set_z(
    state: &mut State,
    species: &Species,
    new_z: f64,
) -> Result<(), StarError> {
    let nz = state.n_zones();
    if nz == 0 {
        return Err(StarError::Model("set_z: empty star".into()));
    }
    set_z_range(state, species, new_z, 0, nz - 1)
}

/// Applies `ov.uniform_comp` to `state` when set.
///
/// # Errors
/// As [`set_uniform_initial_composition`].
pub fn apply_uniform_initial_composition(
    state: &mut State,
    target: &Species,
    ov: &StartOverrides,
) -> Result<(), StarError> {
    if let Some(comp) = &ov.uniform_comp {
        set_uniform_initial_composition(state, target, comp)?;
    }
    Ok(())
}

pub(crate) fn apply_remove_initial_center(
    loaded: &mut LoadedModel,
    ov: &StartOverrides,
) -> Result<(), StarError> {
    if let Some(temp) = ov.remove_initial_center_by_temperature {
        let adjust_l = ov.remove_center_adjust_l_center.unwrap_or(true);
        let zero_v = ov.remove_center_set_zero_v_center.unwrap_or(false);
        remove_initial_center_by_temperature(loaded, temp, adjust_l, zero_v)?;
    }
    Ok(())
}

pub(crate) fn apply_overrides(loaded: &mut LoadedModel, ov: &StartOverrides) {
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

/// Applies [`StartOverrides`] initial-timestep overrides to `loaded` and
/// records `years_for_initial_dt` directly on `receipts` (before any relax
/// `post_dt` rescaling).
pub fn apply_start_overrides_with_receipts(
    loaded: &mut LoadedModel,
    ov: &StartOverrides,
    receipts: Option<&crate::receipts::ReceiptHandle>,
) {
    apply_overrides(loaded, ov);
    if let Some(rc) = receipts {
        if let Some(yr) = ov.set_initial_dt_yr.filter(|&v| v > 0.0) {
            rc.take(
                "years_for_initial_dt",
                crate::receipts::ReceiptValue::Float(yr),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1711",
            );
        } else if let Some(yr) = ov.limit_initial_dt_yr.filter(|&v| v > 0.0) {
            rc.take(
                "years_for_initial_dt",
                crate::receipts::ReceiptValue::Float(yr),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1720",
            );
        }
        if ov.new_z.is_some() {
            rc.take(
                "new_z",
                crate::receipts::ReceiptValue::Float(loaded.header.initial_z),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1815",
            );
            rc.take(
                "change_initial_z",
                crate::receipts::ReceiptValue::Present,
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1815",
            );
        }
        if let Some(temp) = ov.remove_initial_center_by_temperature {
            rc.take(
                "remove_initial_center_by_temperature",
                crate::receipts::ReceiptValue::Float(temp),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1692",
            );
        }
        if let Some(ent) = ov.remove_initial_center_by_entropy {
            rc.take(
                "remove_initial_center_by_entropy",
                crate::receipts::ReceiptValue::Float(ent),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1765",
            );
        }
        if ov.set_initial_dt_yr.is_some() || ov.set_initial_dt_sec.is_some() {
            rc.take(
                "set_initial_dt",
                crate::receipts::ReceiptValue::Bool(true),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1711",
            );
        }
        if ov.set_initial_age_yr.is_some() {
            rc.take(
                "set_initial_age",
                crate::receipts::ReceiptValue::Bool(true),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1698",
            );
        }
        if ov.set_initial_model_number.is_some() {
            rc.take(
                "set_initial_model_number",
                crate::receipts::ReceiptValue::Bool(true),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1701",
            );
        }
        if ov.set_initial_cumulative_energy_error.is_some() {
            rc.take(
                "set_initial_cumulative_energy_error",
                crate::receipts::ReceiptValue::Bool(true),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1704",
            );
        }
        if ov.uniform_comp.is_some() {
            rc.take(
                "set_uniform_initial_composition",
                crate::receipts::ReceiptValue::Bool(true),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1680",
            );
        }
        if ov.remove_initial_center_by_temperature.is_some()
            || ov.remove_initial_center_by_entropy.is_some()
        {
            let zero_v = ov.remove_center_set_zero_v_center.unwrap_or(false);
            rc.take(
                "remove_center_set_zero_v_center",
                crate::receipts::ReceiptValue::Bool(zero_v),
                "apply_start_overrides_with_receipts",
                "crates/spyres-next-star/src/init_mod.rs:1691",
            );
        }
    }
}

/// Reads whether a MESA ASCII `.mod` header sets `bit_for_u` (bit `9`) in
/// `file_type`, without parsing the zone table.
///
/// # Errors
/// Returns [`StarError::Io`] if the file cannot be read, or [`StarError::Model`]
/// on a malformed header.
pub fn read_mod_has_u_flag(path: &std::path::Path) -> Result<bool, StarError> {
    let text = std::fs::read_to_string(path).map_err(StarError::Io)?;
    let mut lines = text.lines();
    let (_, flags, _) = parse_header(&mut lines)?;
    Ok(flags.has_u())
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
    load_mod_str_with_mlt_d(text, target, overrides, &[])
}

/// As [`load_mod_str`], supplying pre-change convective diffusivities `mlt_d`
/// (cm^2 s^-1, surface first) for `get_test_lgT` during `net_change`.
///
/// # Errors
/// As [`load_mod_str`].
pub fn load_mod_str_with_mlt_d(
    text: &str,
    target: &Species,
    overrides: &StartOverrides,
    mlt_d: &[f64],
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
    let (state, mlt_vc) =
        read_zone_table(&mut lines, &header, &cols, target, overrides, mlt_d)?;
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
    apply_uniform_initial_composition(&mut loaded.state, target, overrides)?;
    if let Some(z) = overrides.new_z {
        set_z(&mut loaded.state, target, z)?;
        // `if (s% doing_first_model_of_run) s% initial_z = new_z`
        // (`adjust_xyz.f90:1291-1294`).
        loaded.header.initial_z = z;
    }
    apply_remove_initial_center(&mut loaded, overrides)?;
    Ok(loaded)
}

/// Reads `net_name` from a MESA ASCII `.mod` header without parsing the zone
/// table.
///
/// # Errors
/// Returns [`StarError::Io`] if the file cannot be read, or [`StarError::Model`]
/// if the header has no non-empty `net_name`.
pub fn read_mod_net_name(path: &std::path::Path) -> Result<String, StarError> {
    let text = std::fs::read_to_string(path).map_err(StarError::Io)?;
    let mut lines = text.lines();
    let (header, _, _) = parse_header(&mut lines)?;
    if header.net_name.trim().is_empty() {
        return Err(StarError::Model(format!(
            "init_mod: '{}' header has no net_name",
            path.display()
        )));
    }
    Ok(header.net_name)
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
