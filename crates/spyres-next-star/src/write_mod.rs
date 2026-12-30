// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` ASCII `.mod` stellar model writer
//! (`star/private/write_model.f90:34-279`).
//!
//! Writes the exact `r26.4.1` header tag, `file_type` bitmask, description
//! suffix order, property list, column headers, `1PD26.16` values via
//! [`spyres_math::double_to_str`], and optional `previous model` footer.
//!
//! Supported `file_type` bits match [`crate::init_mod`]:
//! - bit `2` (`4`): `bit_for_2models` (`previous model` footer)
//! - bit `3` (`8`): `bit_for_velocity` (`v` from `State::vel`)
//! - bit `9` (`512`): `bit_for_u` (`u` from `State::u`, after `omega`
//!   and `j_rot`, before `mlt_vc`: `write_model.f90:79, 203-205, 268`)
//! - bit `4` (`16`) with bit `12` (`4096`): `bit_for_rotation` and
//!   `bit_for_j_rot` (`omega` from [`ModMeta::omega`], `j_rot` from
//!   `State::j_rot`; `write_model.f90:80-81,199-201`)
//! - bit `5` (`32`): `bit_for_mlt_vc` (`mlt_vc` from `State::fields`)
//!
//! Every other MESA `.mod` flag is refused by name rather than silently
//! omitted.
//!
//! Known limit (`#2386`): a restart from a written model takes the run's
//! next step bit for bit, then follows MESA's own restart from the file,
//! not the uninterrupted run. A `.mod` lacks what the engine's photo
//! ([`spyres_next_engine::engine::Engine::snapshot`]) carries:
//! - (a) the remesher's held mesh functions (`ln P`, `eps_nuc`, boundaries);
//! - (b) the step limits' memory (`varcontrol` only, `dt_old`, old powers);
//! - (c) the mixing memory, predictor history and kept microphysics;
//! - (d) exact cell masses: without [`ModMeta::xmstar`], some are 1 ulp off.

use std::path::Path;

use spyres_math::double_to_str;
use spyres_next_engine::state::State;

use crate::consts::{L_SUN, M_SUN, PI, R_SUN, YEAR};
use crate::conv_speed;
use crate::error::ToyError as StarError;
use crate::species::Species;

/// MESA release version tag emitted in the `.mod` property list.
pub const MESA_VERSION_TAG: &str = "r26.4.1";

const BIT_FOR_2MODELS: u32 = 2;
const BIT_FOR_VELOCITY: u32 = 3;
const BIT_FOR_ROTATION: u32 = 4;
const BIT_FOR_MLT_VC: u32 = 5;
const BIT_FOR_RTI: u32 = 7;
const BIT_FOR_U: u32 = 9;
const BIT_FOR_J_ROT: u32 = 12;

/// Optional `previous model` footer (`bit_for_2models`,
/// `write_model.f90:218-231`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrevModelFooter {
    /// Previous model's zone count (`previous n_shells`).
    pub n_shells: usize,
    /// Previous model's total mass (`g`, `previous mass (grams)`).
    pub mass_g: f64,
    /// Previous step duration (`s`, `timestep (seconds)`).
    pub dt_s: f64,
    /// Unclipped next step (`s`, `dt_next (seconds)`).
    pub dt_next_s: f64,
}

/// MESA `.mod` file-type flags not supported by this writer. Setting any field
/// to `true` causes [`format_mod`] to fail closed naming that flag.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct UnsupportedModFlags {
    /// `bit_for_lnPgas` (`lnPgas`).
    pub lnpgas: bool,
    /// `bit_for_RSP2` (`w`, `Hp`).
    pub rsp2: bool,
    /// `bit_for_D_omega` (`D_omega`).
    pub d_omega: bool,
    /// `bit_for_am_nu_rot` (`am_nu_rot`).
    pub am_nu_rot: bool,
    /// `bit_for_RSP` (`et_RSP`, `erad_RSP`, `Fr_RSP`).
    pub rsp: bool,
    /// `bit_for_no_L_basic_variable` (no `L` column).
    pub no_l_basic_variable: bool,
}

impl UnsupportedModFlags {
    fn check(self) -> Result<(), StarError> {
        let checks = [
            (self.lnpgas, "lnPgas (bit_for_lnPgas)"),
            (self.rsp2, "RSP2 (w, Hp; bit_for_RSP2)"),
            (self.d_omega, "D_omega (bit_for_D_omega)"),
            (self.am_nu_rot, "am_nu_rot (bit_for_am_nu_rot)"),
            (self.rsp, "RSP (et_RSP, erad_RSP, Fr_RSP; bit_for_RSP)"),
            (
                self.no_l_basic_variable,
                "no_L_basic_variable (bit_for_no_L_basic_variable)",
            ),
        ];
        for (on, name) in checks {
            if on {
                return Err(StarError::Model(format!(
                    "write_mod: unsupported MESA .mod flag {name}"
                )));
            }
        }
        Ok(())
    }
}

/// Scalar metadata written in the `.mod` property list (`write_model.f90:129-172`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModMeta<'a> {
    /// `version_number` tag (defaults to [`MESA_VERSION_TAG`]).
    pub version_number: &'a str,
    /// `net_name` recorded in the header.
    pub net_name: &'a str,
    /// `initial_z` metallicity.
    pub initial_z: f64,
    /// Inner-boundary velocity `v_center` (`cm s^-1`; omitted when `0.0`).
    pub v_center: f64,
    /// `tau_factor` (omitted when `== 1.0`).
    pub tau_factor: f64,
    /// `Tsurf_factor` (omitted when `== 1.0`).
    pub tsurf_factor: f64,
    /// `opacity_factor` (omitted when `== 1.0`).
    pub opacity_factor: f64,
    /// `crystal_core_boundary_mass` (`Msun`; omitted when `<= 0.0`).
    pub crystal_core_boundary_mass: f64,
    /// Effective temperature `Teff` (`K`).
    pub teff: f64,
    /// `[power_nuc_burn, power_h_burn, power_he_burn, power_z_burn, power_photo]`
    /// (`Lsun`). `-1.0` is MESA's own value for "not set" (`star/private/init.f90:375-379`).
    pub powers: [f64; 5],
    /// Total energy (`erg`).
    pub total_energy: f64,
    /// Cumulative energy error (`erg`).
    pub cumulative_energy_error: f64,
    /// Retry count (`num_retries`).
    pub num_retries: i64,
    /// Optional `previous model` footer (`bit_for_2models`).
    pub prev: Option<PrevModelFooter>,
    /// The envelope mass the model holds (`g`, MESA's `s% xmstar`), when
    /// the caller has one: a model loaded or built in MESA's form, whose
    /// cell masses are `dq * xmstar`. MESA writes the held `xmstar` and
    /// `dq(k)` (`write_model.f90:132, 195`); with it the writer writes this
    /// mass and, per cell, a `dq` whose product with the mass the reader
    /// will rebuild is the cell mass to the bit, so such a model reads back
    /// unchanged. `None` writes the sum of the cell masses and each mass
    /// over it, as before; a cell mass need not then be a product with
    /// that sum, and some read back one unit in the last place off.
    pub xmstar: Option<f64>,
    /// MESA's `s% omega` per face (rad s^-1, `nz`), written with
    /// `State::j_rot` (`write_model.f90:199-201`); required exactly when
    /// the state carries `j_rot` ([`crate::rotation::state_omega`]).
    /// Formed fresh from `j_rot` as MESA's loader forms it
    /// (`read_model.f90:107-116`), not the `omega` of MESA's last transport
    /// solve that MESA writes; both loaders drop the column (`#2225`).
    pub omega: Option<&'a [f64]>,
    /// Unsupported flags (must all be `false`).
    pub unsupported: UnsupportedModFlags,
}

impl<'a> ModMeta<'a> {
    /// Builds minimal metadata with MESA defaults and [`MESA_VERSION_TAG`].
    #[must_use]
    pub const fn new(net_name: &'a str, initial_z: f64) -> Self {
        Self {
            version_number: MESA_VERSION_TAG,
            net_name,
            initial_z,
            v_center: 0.0,
            tau_factor: 1.0,
            tsurf_factor: 1.0,
            opacity_factor: 1.0,
            crystal_core_boundary_mass: 0.0,
            teff: 0.0,
            powers: [-1.0; 5],
            total_energy: 0.0,
            cumulative_energy_error: 0.0,
            num_retries: 0,
            prev: None,
            xmstar: None,
            omega: None,
            unsupported: UnsupportedModFlags {
                lnpgas: false,
                rsp2: false,
                d_omega: false,
                am_nu_rot: false,
                rsp: false,
                no_l_basic_variable: false,
            },
        }
    }
}

/// `Aw` output: right-justified when shorter than `w`, truncated on the left
/// when longer (Fortran 2018 13.7.4).
fn a_field(s: &str, w: usize) -> String {
    let n = s.chars().count();
    if n >= w {
        s.chars().take(w).collect()
    } else {
        format!("{s:>w$}")
    }
}

/// `Iw` output: asterisks when value does not fit (Fortran 2018 13.7.2.2).
fn i_field(v: i64, w: usize) -> String {
    let s = v.to_string();
    if s.len() > w {
        "*".repeat(w)
    } else {
        format!("{s:>w$}")
    }
}

#[inline]
fn write1(out: &mut String, val: f64) {
    out.push_str(&double_to_str(val));
    out.push(' ');
}

fn write_fmt1(out: &mut String, key: &str, val: f64) {
    out.push_str(&a_field(key, 32));
    out.push_str("  ");
    out.push_str(&double_to_str(val));
}

fn write_fmt11(
    out: &mut String,
    key: &str,
    val: f64,
    note: &str,
    extra: &[f64],
) {
    write_fmt1(out, key, val);
    out.push_str("  ");
    out.push_str(note);
    if !extra.is_empty() {
        out.push_str("  ");
        for &x in extra {
            out.push_str(&double_to_str(x));
        }
    }
    out.push('\n');
}

fn write_fmt2(out: &mut String, key: &str, val: i64) {
    out.push_str(&a_field(key, 32));
    out.push_str("  ");
    out.push_str(&i_field(val, 30));
    out.push('\n');
}

fn write_fmt4(out: &mut String, key: &str, val: &str) {
    out.push_str(&a_field(key, 32));
    out.push_str("   ");
    out.push_str(val);
    out.push('\n');
}

/// MESA's `safe_log10` as its `.mod` header prints it: `log10` rounded toward
/// zero (`math/public/math_lib_crmath.f90:65`), so the text equals MESA's.
fn safe_log10(x: f64) -> f64 {
    if x.is_finite() {
        spyres_math::crlibm::log10_rz(x.max(1e-99))
    } else {
        -99.0
    }
}

/// Largest relative difference between a held `xmstar` and the sum of the
/// cell masses: the rounding of a sum of some thousand terms, with room.
const HELD_XMSTAR_REL_TOL: f64 = 1e-12;

/// The `dq` whose product with `x` is `dm` to the bit, searched within two
/// units in the last place of `dm / x`; `dm / x` when none is.
#[allow(clippy::float_cmp)]
fn dq_for(dm: f64, x: f64) -> f64 {
    let d = dm / x;
    let mut lo = d;
    let mut hi = d;
    for _ in 0..=2 {
        if lo * x == dm {
            return lo;
        }
        if hi * x == dm {
            return hi;
        }
        lo = lo.next_down();
        hi = hi.next_up();
    }
    d
}

/// Formats `state` as a MESA `r26.4.1` ASCII `.mod` file
/// (`star/private/write_model.f90:34-279`).
///
/// # Errors
/// Returns [`StarError::Model`] if any unsupported flag is set, if `state`
/// carries `j_rot` without [`ModMeta::omega`] (or the reverse), if a
/// header value is not finite, or if array shapes or
/// masses are invalid.
#[allow(clippy::too_many_lines)]
pub fn format_mod(
    state: &State,
    species: &Species,
    meta: &ModMeta<'_>,
) -> Result<String, StarError> {
    meta.unsupported.check()?;
    for (name, value) in [
        ("initial_z", meta.initial_z),
        ("Teff", meta.teff),
        ("total_energy", meta.total_energy),
        ("cumulative_energy_error", meta.cumulative_energy_error),
    ] {
        if !value.is_finite() {
            return Err(StarError::Model(format!(
                "write_mod: header {name} = {value} is not finite"
            )));
        }
    }
    let nz = state.n_zones();
    let nsp = species.n();
    if nz == 0 {
        return Err(StarError::Model(
            "write_mod: cannot write a 0-zone model".to_owned(),
        ));
    }
    if nsp == 0 || state.x.n_species() != nsp {
        return Err(StarError::Model(format!(
            "write_mod: state has {} species, expected {nsp}",
            state.x.n_species()
        )));
    }
    for (name, len) in [
        ("dm", state.dm.len()),
        ("ln_rho", state.ln_rho.len()),
        ("ln_t", state.ln_t.len()),
        ("ln_r", state.ln_r.len()),
        ("lum", state.lum.len()),
    ] {
        if len != nz {
            return Err(StarError::Model(format!(
                "write_mod: column {name} holds {len} values, nz = {nz}"
            )));
        }
    }
    let u = match state.u.as_deref() {
        Some(u) if u.len() != nz => {
            return Err(StarError::Model(format!(
                "write_mod: column u holds {} values, nz = {nz}",
                u.len()
            )));
        }
        other => other,
    };
    let vel = match state.vel.as_deref() {
        Some(v) if v.len() != nz => {
            return Err(StarError::Model(format!(
                "write_mod: column v holds {} values, nz = {nz}",
                v.len()
            )));
        }
        other => other,
    };
    let rot = match (state.j_rot.as_deref(), meta.omega) {
        (None, None) => None,
        (Some(j), Some(w)) if j.len() == nz && w.len() == nz => Some((w, j)),
        (Some(j), Some(w)) => {
            return Err(StarError::Model(format!(
                "write_mod: columns omega and j_rot hold {} and {} values, \
                 nz = {nz}",
                w.len(),
                j.len()
            )));
        }
        (Some(_), None) => {
            return Err(StarError::Model(
                "write_mod: the state carries j_rot but no omega was given"
                    .to_owned(),
            ));
        }
        (None, Some(_)) => {
            return Err(StarError::Model(
                "write_mod: omega given for a state without j_rot".to_owned(),
            ));
        }
    };
    let mlt_vc = match state.field(conv_speed::MLT_VC) {
        Some(f) if f.values.len() != nz => {
            return Err(StarError::Model(format!(
                "write_mod: column mlt_vc holds {} values, nz = {nz}",
                f.values.len()
            )));
        }
        Some(f) => Some(f.values.as_slice()),
        None => None,
    };
    let sum: f64 = state.dm.iter().sum();
    let xmstar = meta.xmstar.unwrap_or(sum);
    if !xmstar.is_finite() || xmstar <= 0.0 {
        return Err(StarError::Model(format!(
            "write_mod: invalid envelope mass xmstar = {xmstar}"
        )));
    }
    if (xmstar - sum).abs() > HELD_XMSTAR_REL_TOL * xmstar {
        return Err(StarError::Model(format!(
            "write_mod: held xmstar = {xmstar:e} is not the sum of the cell \
             masses ({sum:e})"
        )));
    }
    let m_center = state.inner.m;
    let r_center = state.inner.r;
    let l_center = state.inner.l;
    let star_mass = (m_center + xmstar) / M_SUN;
    let star_age_yr = state.age / YEAR;
    let dq: Vec<f64> = if meta.xmstar.is_some() {
        // The mass the reader rebuilds (`init_mod.rs`, `read_model.f90`):
        // the `xmstar` line when there is a core, else `M/Msun * Msun`.
        let x_read = if m_center == 0.0 {
            star_mass * M_SUN
        } else {
            xmstar
        };
        state.dm.iter().map(|&dm| dq_for(dm, x_read)).collect()
    } else {
        state.dm.iter().map(|&dm| dm / xmstar).collect()
    };

    let alpha_rti = state
        .fields
        .iter()
        .find(|f| f.name == crate::rti::ALPHA_FIELD)
        .map(|f| f.values.as_slice());
    if let Some(a) = alpha_rti {
        if a.len() != nz {
            return Err(StarError::Model(format!(
                "write_mod: column alpha_RTI holds {} values, nz = {nz}",
                a.len()
            )));
        }
    }
    let mut file_type = 0_u32;
    if meta.prev.is_some() {
        file_type += 1_u32 << BIT_FOR_2MODELS;
    }
    if vel.is_some() {
        file_type += 1_u32 << BIT_FOR_VELOCITY;
    }
    if rot.is_some() {
        file_type += 1_u32 << BIT_FOR_ROTATION;
        file_type += 1_u32 << BIT_FOR_J_ROT;
    }
    if u.is_some() {
        file_type += 1_u32 << BIT_FOR_U;
    }
    if alpha_rti.is_some() {
        file_type += 1_u32 << BIT_FOR_RTI;
    }
    if mlt_vc.is_some() {
        file_type += 1_u32 << BIT_FOR_MLT_VC;
    }

    let mut out = String::with_capacity(nz * (6 + 27 * (6 + nsp)) + 4096);
    out.push_str("! note: initial lines of file can contain comments\n!\n");
    out.push_str(&i_field(i64::from(file_type), 14));
    out.push_str(" -- model for mesa/star");
    if vel.is_some() {
        out.push_str(", cell boundary velocities (v)");
    }
    if rot.is_some() {
        out.push_str(", angular velocities (omega)");
        out.push_str(", specific angular momentum (j_rot)");
    }
    if u.is_some() {
        out.push_str(", cell center Riemann velocities (u)");
    }
    if alpha_rti.is_some() {
        out.push_str(", Rayleigh-Taylor instabilities (alpha_RTI)");
    }
    if mlt_vc.is_some() {
        out.push_str(", mlt convection velocity (mlt_vc)");
    }
    out.push_str(
        ". cgs units. lnd=ln(density), lnT=ln(temperature), lnR=ln(radius), L=luminosity",
    );
    if m_center == 0.0 {
        out.push_str(
            ", dq=fraction of total mstar in cell; remaining cols are mass fractions.",
        );
    } else {
        out.push_str(
            ", dq=fraction of xmstar=(mstar-mcenter) in cell; remaining cols are mass fractions.",
        );
    }
    out.push_str("\n\n");

    let model_i64 = i64::try_from(state.model_number).unwrap_or(i64::MAX);
    let nz_i64 = i64::try_from(nz).unwrap_or(i64::MAX);
    let nsp_i64 = i64::try_from(nsp).unwrap_or(i64::MAX);
    write_fmt4(
        &mut out,
        "version_number",
        &format!("'{}'", meta.version_number.trim_end_matches(' ')),
    );
    write_fmt1(&mut out, "M/Msun", star_mass);
    out.push('\n');
    write_fmt2(&mut out, "model_number", model_i64);
    write_fmt1(&mut out, "star_age", star_age_yr);
    out.push('\n');
    write_fmt1(&mut out, "initial_z", meta.initial_z);
    out.push('\n');
    write_fmt2(&mut out, "n_shells", nz_i64);
    write_fmt4(
        &mut out,
        "net_name",
        &format!("'{}'", meta.net_name.trim_end_matches(' ')),
    );
    write_fmt2(&mut out, "species", nsp_i64);
    if m_center != 0.0 {
        write_fmt11(
            &mut out,
            "xmstar",
            xmstar,
            "! above core (g).  core mass: Msun, grams:",
            &[m_center / M_SUN, m_center],
        );
    }
    if r_center != 0.0 {
        let four_thirds_pi = 4.0 * PI / 3.0;
        let r3 = r_center * r_center * r_center;
        write_fmt11(
            &mut out,
            "R_center",
            r_center,
            "! radius of core (cm).  R/Rsun, avg core density (g/cm^3):",
            &[r_center / R_SUN, m_center / (four_thirds_pi * r3)],
        );
    }
    if meta.v_center != 0.0 {
        write_fmt11(
            &mut out,
            "v_center",
            meta.v_center,
            "! velocity of outer edge of core (cm/s)",
            &[],
        );
    }
    if l_center != 0.0 {
        let eps_denom = if m_center > 1.0 { m_center } else { 1.0 };
        write_fmt11(
            &mut out,
            "L_center",
            l_center,
            "! luminosity of core (erg/s). L/Lsun, avg core eps (erg/g/s):",
            &[l_center / L_SUN, l_center / eps_denom],
        );
    }
    for (key, val, show) in [
        ("tau_factor", meta.tau_factor, meta.tau_factor != 1.0),
        ("Tsurf_factor", meta.tsurf_factor, meta.tsurf_factor != 1.0),
        (
            "opacity_factor",
            meta.opacity_factor,
            meta.opacity_factor != 1.0,
        ),
        (
            "crystal_core_boundary_mass",
            meta.crystal_core_boundary_mass,
            meta.crystal_core_boundary_mass > 0.0,
        ),
    ] {
        if show {
            write_fmt1(&mut out, key, val);
            out.push('\n');
        }
    }
    let [p_nuc, p_h, p_he, p_z, p_photo] = meta.powers;
    for (key, val) in [
        ("Teff", meta.teff),
        ("power_nuc_burn", p_nuc),
        ("power_h_burn", p_h),
        ("power_he_burn", p_he),
        ("power_z_burn", p_z),
        ("power_photo", p_photo),
        ("total_energy", meta.total_energy),
        ("cumulative_energy_error", meta.cumulative_energy_error),
    ] {
        write_fmt1(&mut out, key, val);
        out.push('\n');
    }
    if meta.total_energy.abs() > 1.0 {
        let rel = meta.cumulative_energy_error / meta.total_energy;
        write_fmt11(
            &mut out,
            "cumulative_error/total_energy",
            rel,
            "log_rel_run_E_err",
            &[safe_log10(rel.abs())],
        );
    }
    write_fmt2(&mut out, "num_retries", meta.num_retries);
    out.push('\n');

    out.push_str("          ");
    out.push_str(&a_field("lnd", 9));
    out.push(' ');
    for name in ["lnT", "lnR", "L", "dq"] {
        out.push_str(&a_field(name, 26));
        out.push(' ');
    }
    if vel.is_some() {
        out.push_str(&a_field("v", 26));
        out.push(' ');
    }
    if rot.is_some() {
        for name in ["omega", "j_rot"] {
            out.push_str(&a_field(name, 26));
            out.push(' ');
        }
    }
    if u.is_some() {
        out.push_str(&a_field("u", 26));
        out.push(' ');
    }
    if alpha_rti.is_some() {
        out.push_str(&a_field("alpha_RTI", 26));
        out.push(' ');
    }
    if mlt_vc.is_some() {
        out.push_str(&a_field("mlt_vc", 26));
        out.push(' ');
    }
    for name in species.names() {
        out.push_str(&a_field(&format!("{name:<8}"), 26));
        out.push(' ');
    }
    out.push('\n');

    for k in 0..nz {
        out.push_str(&i_field(i64::try_from(k + 1).unwrap_or(i64::MAX), 5));
        out.push(' ');
        write1(&mut out, state.ln_rho[k]);
        write1(&mut out, state.ln_t[k]);
        write1(&mut out, state.ln_r[k]);
        write1(&mut out, state.lum[k]);
        write1(&mut out, dq[k]);
        if let Some(v) = vel {
            write1(&mut out, v[k]);
        }
        if let Some((w, j)) = rot {
            write1(&mut out, w[k]);
            write1(&mut out, j[k]);
        }
        if let Some(u) = u {
            write1(&mut out, u[k]);
        }
        if let Some(a) = alpha_rti {
            write1(&mut out, a[k]);
        }
        if let Some(vc) = mlt_vc {
            write1(&mut out, vc[k]);
        }
        for s in 0..nsp {
            write1(&mut out, state.x.get(s, k));
        }
        out.push('\n');
    }

    if let Some(prev) = meta.prev {
        out.push('\n');
        out.push_str("        previous model\n");
        out.push('\n');
        write_fmt2(
            &mut out,
            "previous n_shells",
            i64::try_from(prev.n_shells).unwrap_or(i64::MAX),
        );
        for (key, val) in [
            ("previous mass (grams)", prev.mass_g),
            ("timestep (seconds)", prev.dt_s),
            ("dt_next (seconds)", prev.dt_next_s),
        ] {
            out.push_str(&a_field(key, 32));
            out.push_str("  ");
            write1(&mut out, val);
            out.push('\n');
        }
        out.push('\n');
    }
    Ok(out)
}

/// Formats and writes `state` as a MESA `r26.4.1` ASCII `.mod` file at `path`,
/// creating parent directories if needed.
///
/// # Errors
/// Returns [`StarError::Model`] on validation/format failure or I/O error.
pub fn write_mod_file(
    path: &Path,
    state: &State,
    species: &Species,
    meta: &ModMeta<'_>,
) -> Result<(), StarError> {
    let text = format_mod(state, species, meta)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                StarError::Model(format!(
                    "write_mod: cannot create {}: {e}",
                    parent.display()
                ))
            })?;
        }
    }
    std::fs::write(path, text).map_err(|e| {
        StarError::Model(format!(
            "write_mod: cannot write {}: {e}",
            path.display()
        ))
    })
}
