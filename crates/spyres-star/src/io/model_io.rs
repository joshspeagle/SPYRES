// SPDX-License-Identifier: GPL-3.0-or-later
//! Stellar model ASCII `.mod` reader/writer (`read_model.f90`, `write_model.f90`)
//! and binary `.photo` restart checkpoint serializer (`photo_in.f90`,
//! `photo_out.f90`).

use spyres_chem::NuclideCatalog;
use std::sync::OnceLock;

use spyres_const::{FOUR_THIRDS_PI, LSUN, MSUN, M_SUN, RSUN};
use spyres_math::{pow3, safe_log10};
use spyres_utils::fortran_format::{FortranFormat, FortranValue};

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::init::zams::parse_fortran_f64;
use crate::io::read_model_extra::{
    match_keyword, match_keyword_for_string, parse_property_line,
    SavedModelProperties,
};
use crate::io::report::MESA_REF_VERSION_NUMBER;
use crate::state::model::StarModel;

/// Binary `.photo` schema version matching `star_def_version = 19` in
/// `star_data/public/star_data_def.f90`.
pub const STAR_DEF_VERSION: i32 = 19;

// `file_type` bit positions (`star/private/read_model.f90:27-43`).
const BIT_FOR_LNPGAS: u32 = 1;
const BIT_FOR_2MODELS: u32 = 2;
const BIT_FOR_VELOCITY: u32 = 3;
const BIT_FOR_ROTATION: u32 = 4;
const BIT_FOR_MLT_VC: u32 = 5;
const BIT_FOR_RSP2: u32 = 6;
const BIT_FOR_RTI: u32 = 7;
const BIT_FOR_U: u32 = 9;
const BIT_FOR_D_OMEGA: u32 = 10;
const BIT_FOR_AM_NU_ROT: u32 = 11;
const BIT_FOR_J_ROT: u32 = 12;
const BIT_FOR_RSP: u32 = 15;
const BIT_FOR_NO_L_BASIC_VARIABLE: u32 = 16;

/// `write1` (`star/private/write_model.f90:243-251`): the value through
/// `double_to_str` (`1PD26.16` with `ROUND='COMPATIBLE'`,
/// `math/private/math_io.f90:95-105`) written as `(a26,1x)`.
#[inline]
fn write1(out: &mut String, val: f64) {
    out.push_str(&spyres_math::double_to_str(val));
    out.push(' ');
}

/// `1PD26.16` with gfortran's default rounding, the real field of formats
/// `1` and `11` (`star/private/write_model.f90:48-49`).
fn fmt_1pd26_16(val: f64) -> Result<String, StarError> {
    static FMT: OnceLock<FortranFormat> = OnceLock::new();
    let fmt = FMT.get_or_init(|| {
        FortranFormat::parse("(1pd26.16)")
            .unwrap_or_else(|e| unreachable!("constant format: {e}"))
    });
    let mut s = String::with_capacity(26);
    fmt.write(&mut s, FortranValue::Real(val))
        .map_err(StarError::IoError)?;
    Ok(s)
}

/// `Aw` output: a value shorter than `w` is right-justified, a longer one
/// keeps its leftmost `w` characters (Fortran 2018 13.7.4).
fn a_field(s: &str, w: usize) -> String {
    let n = s.chars().count();
    if n >= w {
        s.chars().take(w).collect()
    } else {
        format!("{s:>w$}")
    }
}

/// `Iw` output for a nonnegative or negative integer, asterisks when it does
/// not fit (Fortran 2018 13.7.2.2).
fn i_field(v: i64, w: usize) -> String {
    let s = v.to_string();
    if s.len() > w {
        "*".repeat(w)
    } else {
        format!("{s:>w$}")
    }
}

/// Format `1`: `(a32, 2x, 1pd26.16)` (`star/private/write_model.f90:48`).
fn write_fmt1(out: &mut String, key: &str, val: f64) -> Result<(), StarError> {
    out.push_str(&a_field(key, 32));
    out.push_str("  ");
    out.push_str(&fmt_1pd26_16(val)?);
    Ok(())
}

/// Format `11`: `(a32, 2x, 1pd26.16, 2x, a, 2x, 99(1pd26.16))`
/// (`star/private/write_model.f90:49`). With no extra values, format control
/// stops at `99(...)`, so the `2x` before it writes nothing.
fn write_fmt11(
    out: &mut String,
    key: &str,
    val: f64,
    note: &str,
    extra: &[f64],
) -> Result<(), StarError> {
    write_fmt1(out, key, val)?;
    out.push_str("  ");
    out.push_str(note);
    if !extra.is_empty() {
        out.push_str("  ");
        for &x in extra {
            out.push_str(&fmt_1pd26_16(x)?);
        }
    }
    out.push('\n');
    Ok(())
}

/// Format `2`: `(a32, 2x, i30)` (`star/private/write_model.f90:50`).
fn write_fmt2(out: &mut String, key: &str, val: i64) {
    out.push_str(&a_field(key, 32));
    out.push_str("  ");
    out.push_str(&i_field(val, 30));
    out.push('\n');
}

/// Format `4`: `(a32, 3x, a)` (`star/private/write_model.f90:52`).
fn write_fmt4(out: &mut String, key: &str, val: &str) {
    out.push_str(&a_field(key, 32));
    out.push_str("   ");
    out.push_str(val);
    out.push('\n');
}

/// `trim` of a Fortran `character(len=n)` variable holding `s`.
fn f_trim(s: &str) -> &str {
    s.trim_end_matches(' ')
}

/// Everything `do_write_model` (`star/private/write_model.f90:34-279`) reads
/// from `star_info`, gathered so the writer is a pure function of it.
///
/// Zone columns are ordered as upstream writes them and hold `nz` values
/// each; `xa` is cell-major (`xa[k * species + j]`).
pub struct ModWriteData<'a> {
    /// `version_number` (`<mesa_data_dir>/version_number`).
    pub version_number: &'a str,
    /// `s% star_mass` (Msun).
    pub star_mass: f64,
    /// `s% model_number`.
    pub model_number: i64,
    /// `s% star_age` (yr).
    pub star_age: f64,
    /// `s% initial_z`.
    pub initial_z: f64,
    /// `s% net_name`.
    pub net_name: &'a str,
    /// `chem_isos% name(chem_id(i))`, one per species.
    pub iso_names: &'a [String],
    /// `s% M_center` (g).
    pub m_center: f64,
    /// `s% xmstar` (g).
    pub xmstar: f64,
    /// `s% R_center` (cm).
    pub r_center: f64,
    /// `s% v_center` (cm/s).
    pub v_center: f64,
    /// `s% L_center` (erg/s).
    pub l_center: f64,
    /// `s% tau_factor`.
    pub tau_factor: f64,
    /// `s% Tsurf_factor`.
    pub tsurf_factor: f64,
    /// `s% opacity_factor`.
    pub opacity_factor: f64,
    /// `s% crystal_core_boundary_mass` (Msun).
    pub crystal_core_boundary_mass: f64,
    /// `s% Teff` (K).
    pub teff: f64,
    /// `s% power_nuc_burn`, `power_h_burn`, `power_he_burn`,
    /// `power_z_burn`, `power_photo` (Lsun).
    pub powers: [f64; 5],
    /// `s% total_energy` (erg).
    pub total_energy: f64,
    /// `s% cumulative_energy_error` (erg).
    pub cumulative_energy_error: f64,
    /// `s% num_retries`.
    pub num_retries: i64,
    /// `s% RTI_flag`, `v_flag`, `u_flag`, `rotation_flag`, `RSP_flag`,
    /// `RSP2_flag`, `have_mlt_vc`.
    pub rti_flag: bool,
    /// `s% v_flag`.
    pub v_flag: bool,
    /// `s% u_flag`.
    pub u_flag: bool,
    /// `s% rotation_flag`.
    pub rotation_flag: bool,
    /// `s% RSP_flag` (also `s% i_lum == 0`, `star/private/alloc.f90:2317-2321`).
    pub rsp_flag: bool,
    /// `s% RSP2_flag`.
    pub rsp2_flag: bool,
    /// `s% have_mlt_vc`.
    pub write_mlt_vc: bool,
    /// `s% nz_old == s% nz .and. s% generations > 1`, with
    /// `(nz_old, mstar_old (g), dt (s), dt_next_unclipped (s))`.
    pub prev: Option<(i64, f64, f64, f64)>,
    /// Zone columns in upstream order after `lnd`, `lnT`, `lnR`, with their
    /// header names: the RSP or RSP2 columns, `L`, `dq`, then `v`, `omega`,
    /// `j_rot`, `u`, `alpha_RTI`, `mlt_vc` as the flags select.
    pub cols: Vec<(&'a str, &'a [f64])>,
    /// `s% lnd`, `s% lnT`, `s% lnR`.
    pub lnd: &'a [f64],
    /// `s% lnT`.
    pub ln_t: &'a [f64],
    /// `s% lnR`.
    pub ln_r: &'a [f64],
    /// `s% xa`, cell-major.
    pub xa: &'a [f64],
    /// `s% nz`.
    pub nz: usize,
}

/// Serializes `d` exactly as `do_write_model` writes it
/// (`star/private/write_model.f90:34-279`), byte for byte as gfortran
/// formats it.
///
/// # Errors
/// [`StarError::IoError`] when a column does not hold `nz` values or a
/// value cannot be formatted.
#[allow(clippy::too_many_lines)]
pub fn write_mod_data(d: &ModWriteData<'_>) -> Result<String, StarError> {
    let nz = d.nz;
    let species = d.iso_names.len();
    for (name, col) in [("lnd", d.lnd), ("lnT", d.ln_t), ("lnR", d.ln_r)]
        .into_iter()
        .chain(d.cols.iter().copied())
    {
        if col.len() != nz {
            return Err(StarError::IoError(format!(
                "do_write_model: column {name} holds {} values, nz = {nz}",
                col.len()
            )));
        }
    }
    if d.xa.len() != nz * species {
        return Err(StarError::IoError(format!(
            "do_write_model: xa holds {} values, nz*species = {}",
            d.xa.len(),
            nz * species
        )));
    }

    // `star/private/write_model.f90:72-87`.
    let prev_flag = d.prev.is_some();
    let mut file_type = 0_u32;
    for (on, bit) in [
        (d.rti_flag, BIT_FOR_RTI),
        (prev_flag, BIT_FOR_2MODELS),
        (d.v_flag, BIT_FOR_VELOCITY),
        (d.u_flag, BIT_FOR_U),
        (d.rotation_flag, BIT_FOR_ROTATION),
        (d.rotation_flag, BIT_FOR_J_ROT),
        (d.rsp_flag, BIT_FOR_RSP),
        (d.rsp2_flag, BIT_FOR_RSP2),
        (d.write_mlt_vc, BIT_FOR_MLT_VC),
    ] {
        if on {
            file_type += 1 << bit;
        }
    }

    let mut out = String::with_capacity(nz * (6 + 27 * (5 + species)) + 4096);
    out.push_str("! note: initial lines of file can contain comments\n!\n");
    // `write_model.f90:89-127`.
    out.push_str(&i_field(i64::from(file_type), 14));
    out.push_str(" -- model for mesa/star");
    for (bit, desc) in [
        (BIT_FOR_VELOCITY, ", cell boundary velocities (v)"),
        (BIT_FOR_ROTATION, ", angular velocities (omega)"),
        (BIT_FOR_J_ROT, ", specific angular momentum (j_rot)"),
        (BIT_FOR_D_OMEGA, ", omega diffusion coefficients (D_omega)"),
        (BIT_FOR_AM_NU_ROT, ", am_nu_rot diffusion coefficients"),
        (BIT_FOR_U, ", cell center Riemann velocities (u)"),
        (BIT_FOR_RTI, ", Rayleigh-Taylor instabilities (alpha_RTI)"),
        (BIT_FOR_MLT_VC, ", mlt convection velocity (mlt_vc)"),
        (
            BIT_FOR_RSP,
            ", RSP luminosity (L), turbulent energy (et_RSP), and radiative flux (erad_RSP)",
        ),
        (
            BIT_FOR_RSP2,
            ", RSP2 turbulent energy (w^2) and pressure scale height (Hp)",
        ),
    ] {
        if file_type & (1 << bit) != 0 {
            out.push_str(desc);
        }
    }
    out.push_str(
        ". cgs units. lnd=ln(density), lnT=ln(temperature), lnR=ln(radius)",
    );
    if !d.rsp_flag {
        out.push_str(", L=luminosity");
    }
    if d.m_center == 0.0 {
        out.push_str(
            ", dq=fraction of total mstar in cell; remaining cols are mass fractions.",
        );
    } else {
        out.push_str(
            ", dq=fraction of xmstar=(mstar-mcenter) in cell; remaining cols are mass fractions.",
        );
    }
    out.push_str("\n\n");

    // Property list (`write_model.f90:128-172`).
    write_fmt4(
        &mut out,
        "version_number",
        &format!("'{}'", f_trim(d.version_number)),
    );
    write_fmt1(&mut out, "M/Msun", d.star_mass)?;
    out.push('\n');
    write_fmt2(&mut out, "model_number", d.model_number);
    write_fmt1(&mut out, "star_age", d.star_age)?;
    out.push('\n');
    write_fmt1(&mut out, "initial_z", d.initial_z)?;
    out.push('\n');
    write_fmt2(&mut out, "n_shells", i64::try_from(nz).unwrap_or(i64::MAX));
    write_fmt4(&mut out, "net_name", &format!("'{}'", f_trim(d.net_name)));
    write_fmt2(
        &mut out,
        "species",
        i64::try_from(species).unwrap_or(i64::MAX),
    );
    if d.m_center != 0.0 {
        write_fmt11(
            &mut out,
            "xmstar",
            d.xmstar,
            "! above core (g).  core mass: Msun, grams:",
            &[d.m_center / MSUN, d.m_center],
        )?;
    }
    if d.r_center != 0.0 {
        write_fmt11(
            &mut out,
            "R_center",
            d.r_center,
            "! radius of core (cm).  R/Rsun, avg core density (g/cm^3):",
            &[
                d.r_center / RSUN,
                d.m_center / (FOUR_THIRDS_PI * pow3(d.r_center)),
            ],
        )?;
    }
    if d.v_center != 0.0 {
        write_fmt11(
            &mut out,
            "v_center",
            d.v_center,
            "! velocity of outer edge of core (cm/s)",
            &[],
        )?;
    }
    if d.l_center != 0.0 {
        let eps_denom = if d.m_center > 1.0 { d.m_center } else { 1.0 };
        write_fmt11(
            &mut out,
            "L_center",
            d.l_center,
            "! luminosity of core (erg/s). L/Lsun, avg core eps (erg/g/s):",
            &[d.l_center / LSUN, d.l_center / eps_denom],
        )?;
    }
    for (key, val, show) in [
        ("tau_factor", d.tau_factor, d.tau_factor != 1.0),
        ("Tsurf_factor", d.tsurf_factor, d.tsurf_factor != 1.0),
        ("opacity_factor", d.opacity_factor, d.opacity_factor != 1.0),
        (
            "crystal_core_boundary_mass",
            d.crystal_core_boundary_mass,
            d.crystal_core_boundary_mass > 0.0,
        ),
    ] {
        if show {
            write_fmt1(&mut out, key, val)?;
            out.push('\n');
        }
    }
    let [p_nuc, p_h, p_he, p_z, p_photo] = d.powers;
    for (key, val) in [
        ("Teff", d.teff),
        ("power_nuc_burn", p_nuc),
        ("power_h_burn", p_h),
        ("power_he_burn", p_he),
        ("power_z_burn", p_z),
        ("power_photo", p_photo),
        ("total_energy", d.total_energy),
        ("cumulative_energy_error", d.cumulative_energy_error),
    ] {
        write_fmt1(&mut out, key, val)?;
        out.push('\n');
    }
    if d.total_energy.abs() > 1.0 {
        let rel = d.cumulative_energy_error / d.total_energy;
        write_fmt11(
            &mut out,
            "cumulative_error/total_energy",
            rel,
            "log_rel_run_E_err",
            &[safe_log10(rel.abs())],
        )?;
    }
    write_fmt2(&mut out, "num_retries", d.num_retries);
    out.push('\n');

    // `header` (`write_model.f90:253-276`): `(10x, a9, 1x, 99(a26, 1x))`
    // for lnd, lnT, lnR, then `(a26, 1x)` per column.
    out.push_str("          ");
    out.push_str(&a_field("lnd", 9));
    out.push(' ');
    for name in ["lnT", "lnR"]
        .into_iter()
        .chain(d.cols.iter().map(|(n, _)| *n))
    {
        out.push_str(&a_field(name, 26));
        out.push(' ');
    }
    for name in d.iso_names {
        // `chem_isos% name` is `character(len=iso_name_length)`, 8
        // (`chem/public/chem_def.f90:63`), so the name is blank-padded to 8
        // before `a26` right-justifies it.
        out.push_str(&a_field(&format!("{name:<8}"), 26));
        out.push(' ');
    }
    out.push('\n');

    // Zones (`write_model.f90:174-216`).
    for k in 0..nz {
        out.push_str(&i_field(i64::try_from(k + 1).unwrap_or(i64::MAX), 5));
        out.push(' ');
        write1(&mut out, d.lnd[k]);
        write1(&mut out, d.ln_t[k]);
        write1(&mut out, d.ln_r[k]);
        for (_, col) in &d.cols {
            write1(&mut out, col[k]);
        }
        for &x in &d.xa[k * species..(k + 1) * species] {
            write1(&mut out, x);
        }
        out.push('\n');
    }

    // `write_model.f90:218-231`.
    if let Some((nz_old, mstar_old, dt, dt_next_unclipped)) = d.prev {
        out.push('\n');
        out.push_str("        previous model\n");
        out.push('\n');
        write_fmt2(&mut out, "previous n_shells", nz_old);
        for (key, val) in [
            ("previous mass (grams)", mstar_old),
            ("timestep (seconds)", dt),
            ("dt_next (seconds)", dt_next_unclipped),
        ] {
            // `write(iounit, 1, advance='no') key` stops at the `1pd26.16`
            // with no item, leaving the `2x` position; `write1_eol` follows.
            out.push_str(&a_field(key, 32));
            out.push_str("  ");
            write1(&mut out, val);
            out.push('\n');
        }
        out.push('\n');
    }
    Ok(out)
}

/// Serializes a [`StarModel`] as `do_write_model` does
/// (`star/private/write_model.f90:34-279`); see [`write_mod_data`].
///
/// # Errors
/// [`StarError::IoError`] when a flagged column is missing or formatting
/// fails.
pub fn write_mod_string(model: &StarModel) -> Result<String, StarError> {
    let c = &model.controls;
    let (rsp, rsp2) = (c.rsp_flag, c.rsp2_flag);
    // RSP2 `s% w` (`get_w`, `star/private/auto_diff_support.f90:415-419`
    // stores `w`; SPYRES keeps `etrb = w**2` and `w = sqrt(max(0, etrb))`).
    let w: Vec<f64> = if rsp2 {
        (0..model.nz)
            .map(|k| crate::io::profile_getval_extra::get_w(model, k))
            .collect()
    } else {
        Vec::new()
    };
    let mut cols: Vec<(&str, &[f64])> = Vec::new();
    if rsp {
        cols.push(("et_RSP", &model.aux.rsp.et_rsp));
        cols.push(("erad_RSP", &model.aux.rsp.erad_rsp));
        cols.push(("Fr_RSP", &model.aux.rsp.fr_rsp));
    } else if rsp2 {
        cols.push(("w", &w));
        cols.push(("Hp", &model.aux.rsp.hp_face));
    }
    cols.push(("L", &model.lum));
    cols.push(("dq", &model.dq));
    if c.v_flag {
        cols.push(("v", &model.v));
    }
    if c.rotation_flag {
        cols.push(("omega", &model.omega));
        cols.push(("j_rot", &model.j_rot));
    }
    if c.u_flag {
        cols.push(("u", &model.u));
    }
    if c.rti_flag {
        cols.push(("alpha_RTI", &model.aux.alpha_rti));
    }
    if model.aux.have_mlt_vc {
        cols.push(("mlt_vc", &model.mlt_vc));
    }
    // `prev_flag = (s% nz_old == s% nz .and. s% generations > 1)`
    // (`write_model.f90:74`); `dq_old` is copied with the other old-model
    // vectors when upstream sets `s% nz_old = s% nz`
    // (`evolve_support.f90:81`), so its length stands for `nz_old`.
    let prev =
        (model.generations > 1 && model.dq_old.len() == model.nz).then(|| {
            (
                i64::try_from(model.dq_old.len()).unwrap_or(i64::MAX),
                model.mstar_old,
                model.dt,
                model.aux.step_hist.dt_next_unclipped,
            )
        });
    let sh = &model.aux.step_hist;
    // `s% Tsurf_factor` (`star/private/write_model.f90:153-155`).
    let tsurf_factor = c.misc.tsurf_factor;
    let data = ModWriteData {
        version_number: MESA_REF_VERSION_NUMBER,
        star_mass: model.mstar / MSUN,
        model_number: i64::try_from(model.model_number).unwrap_or(i64::MAX),
        star_age: model.star_age,
        initial_z: c.initial_z,
        net_name: &model.job.net_name,
        iso_names: &model.iso_names,
        m_center: model.m_center,
        xmstar: model.xmstar,
        r_center: model.r_center,
        v_center: model.v_center,
        l_center: model.l_center,
        tau_factor: c.tau_factor,
        tsurf_factor,
        opacity_factor: c.opacity_factor,
        crystal_core_boundary_mass: model.aux.crystal_core_boundary_mass,
        teff: model.teff,
        powers: [
            sh.power_nuc_burn,
            sh.power_h_burn,
            sh.power_he_burn,
            sh.power_z_burn,
            sh.power_photo,
        ],
        total_energy: model.aux.total_energy,
        cumulative_energy_error: model.aux.cumulative_energy_error,
        num_retries: i64::try_from(model.num_retries).unwrap_or(i64::MAX),
        rti_flag: c.rti_flag,
        v_flag: c.v_flag,
        u_flag: c.u_flag,
        rotation_flag: c.rotation_flag,
        rsp_flag: rsp,
        rsp2_flag: rsp2,
        write_mlt_vc: model.aux.have_mlt_vc,
        prev,
        cols,
        lnd: &model.lnd,
        ln_t: &model.ln_t,
        ln_r: &model.ln_r,
        xa: &model.xa,
        nz: model.nz,
    };
    write_mod_data(&data)
}

/// Parsed `.mod` scalar header state produced by [`read_properties`].
struct ParsedModHeader {
    props: SavedModelProperties,
    total_energy: f64,
    mod_powers: [f64; 5],
    file_type_opt: Option<u32>,
    header_line: String,
    header_cols: Vec<String>,
}

/// Tokenizes `.mod` header column names for species matching
/// (`get_chem_col_names`, `star/private/read_model.f90:918-984`), handling
/// spaces, tabs, parentheses, and commas and checking net permutations.
fn get_chem_col_names(
    header_line: &str,
    header_cols: &[String],
    header_species: usize,
    net_name: &str,
    search_dir: Option<&std::path::Path>,
) -> Result<(Vec<String>, Vec<usize>, Vec<usize>), StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    let mut iso_names = Vec::new();
    let mut col_chem_id = Vec::new();
    let mut start = None;
    for (idx, ch) in header_line.char_indices() {
        let is_sep =
            ch == ' ' || ch == '\t' || ch == '(' || ch == ')' || ch == ',';
        if is_sep {
            if let Some(s) = start.take() {
                let tok = &header_line[s..idx];
                let capped = if tok.len() > 20 { &tok[..20] } else { tok };
                if let Some(cid) = catalog.get_nuclide_index(capped) {
                    iso_names.push(capped.to_string());
                    col_chem_id.push(cid);
                }
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        let tok = &header_line[s..];
        let capped = if tok.len() > 20 { &tok[..20] } else { tok };
        if let Some(cid) = catalog.get_nuclide_index(capped) {
            iso_names.push(capped.to_string());
            col_chem_id.push(cid);
        }
    }

    let sp = header_species;
    if sp == 0 {
        // `job_init`'s net hook runs `set_net` before `get_chem_col_names`
        // (`star/private/read_model.f90:381,405`), whereas standalone
        // `read_mod_str_with_dir` without a net hook hits `sp == 0` before
        // loading `net_name` (both error).
        if iso_names.is_empty() {
            return Err(StarError::IoError(String::from(
                "get_chem_col_names: failed to find all of the names (`star/private/read_model.f90:941-943`)",
            )));
        }
        return Err(StarError::IoError(String::from(
            "get_chem_col_names: species == 0 with isotope columns writes names(1)/perm(1) past zero-length names/perm (`star/private/read_model.f90:405,975-976`; #169, deferred #1955)",
        )));
    }
    if iso_names.len() < sp {
        if header_cols.len() > sp {
            for tok in &header_cols[(header_cols.len() - sp)..] {
                if catalog.get_nuclide_index(tok).is_none() {
                    return Err(StarError::IoError(format!(
                        "unknown isotope '{tok}' in .mod header (`star/private/read_model.f90:414-420`)"
                    )));
                }
            }
        }
        return Err(StarError::IoError(String::from(
            "get_chem_col_names: failed to find all of the names (`star/private/read_model.f90:941-943`)",
        )));
    }
    if iso_names.len() > sp {
        let extra = iso_names.len() - sp;
        iso_names.drain(..extra);
        col_chem_id.drain(..extra);
    }

    let species = iso_names.len();
    let (chem_id, perm): (Vec<usize>, Vec<usize>) = if net_name
        .trim()
        .is_empty()
    {
        (col_chem_id, (0..species).collect())
    } else {
        let net = crate::micro::micro::get_or_load_net(net_name, search_dir)?;
        let net_chem_id = net.chem_id.clone();
        let mut perm = Vec::with_capacity(species);
        for (n, cid) in iso_names.iter().zip(&col_chem_id) {
            let j = net_chem_id.iter().position(|c| c == cid).ok_or_else(
                || {
                    StarError::IoError(format!(
                        "Mod file has isotope {n} but that is not in the net {net_name} (`star/private/read_model.f90:412-420`)"
                    ))
                },
            )?;
            perm.push(j);
        }
        // #169, deferred #472: with fewer columns than net species upstream
        // leaves the remaining `xa` rows unset (`set_net` sets
        // `s% species` from the net, `star/private/net.f90:626`, while
        // only `species` columns are read).
        if net_chem_id.len() != species {
            return Err(StarError::IoError(format!(
                ".mod has {species} isotope columns but net {net_name} has {} species; upstream reads unset abundances here (`star/private/read_model.f90:405-420`, `star/private/net.f90:626`; #169, deferred #472)",
                net_chem_id.len()
            )));
        }
        (net_chem_id, perm)
    };
    Ok((iso_names, chem_id, perm))
}

/// Parses `.mod` header scalars and locates the zone column header line
/// (`read_properties`, `star/private/read_model.f90:240-290, 791-845`).
fn read_properties<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    controls: &StarControls,
    net_name: &str,
) -> Result<ParsedModHeader, StarError> {
    let mut props = SavedModelProperties {
        net_name: net_name.to_string(),
        m_div_msun: controls.initial_mass,
        initial_z: controls.initial_z,
        initial_y: controls.initial_y,
        mixing_length_alpha: controls.mixing_length_alpha,
        tau_factor: controls.tau_factor,
        tsurf_factor: 1.0,
        opacity_factor: controls.opacity_factor,
        xmstar: -1.0,
        // `read_properties` updates `s% Teff` in place, which
        // `set_starting_star_data` left at `-1`
        // (`star/private/read_model.f90:284`, `star/private/init.f90:708`).
        teff: -1.0,
        crystal_core_boundary_mass: -1.0,
        model_number: 1,
        power_h_burn: -1.0,
        power_he_burn: -1.0,
        power_z_burn: -1.0,
        power_photo: -1.0,
        power_nuc_burn: -1.0,
        ..SavedModelProperties::default()
    };
    let mut total_energy = 0.0_f64;
    let mut saw_species = false;
    let mut file_type_opt: Option<u32> = None;
    let mut header_line = String::new();
    let mut header_cols = Vec::new();

    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('!') {
            continue;
        }
        if file_type_opt.is_none() {
            let first_tok = trimmed.split_whitespace().next().unwrap_or("");
            if let Ok(ft) = first_tok.parse::<u32>() {
                file_type_opt = Some(ft);
                // Reject obsolete lnPgas-variable models (`read_model.f90:264-270`).
                if (ft & (1 << BIT_FOR_LNPGAS)) != 0 {
                    return Err(StarError::IoError(String::from(
                        "MESA no longer supports models using lnPgas as a \
                         structure variable (`star/private/read_model.f90:264-270`)",
                    )));
                }
                continue;
            }
        }
        if trimmed.starts_with("lnd ") {
            header_line = line.to_string();
            header_cols = trimmed
                .split_whitespace()
                .map(ToString::to_string)
                .collect();
            break;
        }
        let Some((key, rest)) = trimmed.split_once(char::is_whitespace) else {
            continue;
        };
        let Some(v) = rest.split_whitespace().next() else {
            continue;
        };
        match key {
            "model_number" => {
                let parsed = v.parse::<usize>().map_err(|e| {
                    StarError::IoError(format!(
                        "invalid .mod model_number '{v}': {e}"
                    ))
                })?;
                props.model_number = i64::try_from(parsed).unwrap_or(i64::MAX);
            }
            "n_shells" => {
                let parsed = v.parse::<usize>().map_err(|e| {
                    StarError::IoError(format!(
                        "invalid .mod n_shells '{v}': {e}"
                    ))
                })?;
                props.n_shells = i64::try_from(parsed).unwrap_or(i64::MAX);
            }
            "species" => {
                let sp = v.parse::<i64>().map_err(|e| {
                    StarError::IoError(format!(
                        "invalid .mod species '{v}': {e}"
                    ))
                })?;
                if sp < 0 {
                    return Err(StarError::IoError(String::from(
                        "do_read_model: missing required properties \
                         (species < 0, star/private/read_model.f90:290)",
                    )));
                }
                props.species = sp;
                saw_species = true;
            }
            "num_retries" => {
                let parsed = v.parse::<usize>().map_err(|e| {
                    StarError::IoError(format!(
                        "invalid .mod num_retries '{v}': {e}"
                    ))
                })?;
                props.num_retries = i64::try_from(parsed).unwrap_or(i64::MAX);
            }
            "power_h_burn" | "power_he_burn" | "power_z_burn"
            | "power_photo" | "power_nuc_burn" => {
                let val = parse_fortran_f64(v)?;
                if !val.is_finite() {
                    return Err(StarError::IoError(format!(
                        "non-finite .mod {key} '{v}'"
                    )));
                }
                let _ = parse_property_line(trimmed, &mut props);
            }
            "net_name" => {
                if !match_keyword_for_string(
                    "net_name",
                    trimmed,
                    &mut props.net_name,
                ) {
                    props.net_name = v.trim_matches(['\'', '"']).to_string();
                }
            }
            // `read_properties` has no `year_for_time_step` keyword, so the
            // line is skipped and never sets a timestep
            // (`star/private/read_model.f90:811-843`).
            "year_for_time_step" => {}
            "total_energy" => {
                if !match_keyword("total_energy", trimmed, &mut total_energy) {
                    total_energy = parse_fortran_f64(v)?;
                }
            }
            _ => {
                let _ = parse_property_line(trimmed, &mut props);
            }
        }
    }
    if !saw_species {
        return Err(StarError::IoError(String::from(
            "missing species in .mod header; upstream leaves species unset \
             (star/private/read_model.f90:281,817; #169, deferred #1949)",
        )));
    }

    let mod_powers = [
        props.power_h_burn,
        props.power_he_burn,
        props.power_z_burn,
        props.power_photo,
        props.power_nuc_burn,
    ];
    Ok(ParsedModHeader {
        props,
        total_energy,
        mod_powers,
        file_type_opt,
        header_line,
        header_cols,
    })
}

/// Column indices precomputed for [`read1_model`].
struct ModZoneColumns {
    total_cols: usize,
    iso_start_idx: usize,
    lnd_idx: usize,
    lnt_idx: usize,
    lnr_idx: usize,
    lum_idx: usize,
    dq_idx: usize,
    v_idx: Option<usize>,
    u_idx: Option<usize>,
    omega_idx: Option<usize>,
    j_rot_idx: Option<usize>,
    w_div_wc_idx: Option<usize>,
    w_idx: Option<usize>,
    hp_idx: Option<usize>,
    et_rsp_idx: Option<usize>,
    erad_rsp_idx: Option<usize>,
    fr_rsp_idx: Option<usize>,
    rti_idx: Option<usize>,
    vc_idx: Option<usize>,
}

/// Parses 1-based zone index `tok` matching `j = int(vec(1))` (`read_model.f90:585`).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn parse_zone_index(tok: &str) -> Option<usize> {
    if let Ok(u) = tok.parse::<usize>() {
        return Some(u);
    }
    let val = parse_fortran_f64(tok).ok()?;
    if val.is_finite() && val >= 0.0 && val <= (usize::MAX as f64) {
        Some(val as usize)
    } else {
        None
    }
}

/// Reads the zone table (`1..=nz`) and enforces rotation diffusion zeroing
/// (`read1_model`, `star/private/read_model.f90:524-670`).
fn read1_model<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    model: &mut StarModel,
    cols: &ModZoneColumns,
    perm: &[usize],
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    let mut k = 0_usize;
    while k < nz {
        let Some(line) = lines.next() else {
            return Err(StarError::IoError(format!(
                "unexpected EOF at zone {k}/{nz}"
            )));
        };
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        if toks.len() < 1 + cols.total_cols {
            return Err(StarError::IoError(format!(
                "short zone row in .mod at zone {}: expected {}, got {}",
                k + 1,
                1 + cols.total_cols,
                toks.len()
            )));
        }
        let j = parse_zone_index(toks[0]).unwrap_or(0);
        if j != k + 1 {
            return Err(StarError::IoError(format!(
                "error in reading model data j /= k (got {j}, expected {}; \
                 star/private/read_model.f90:585-594)",
                k + 1
            )));
        }
        let offset = 1;
        for (opt_idx, dst) in [
            (Some(cols.lnd_idx), &mut model.lnd[k]),
            (Some(cols.lnt_idx), &mut model.ln_t[k]),
            (Some(cols.lnr_idx), &mut model.ln_r[k]),
            (Some(cols.lum_idx), &mut model.lum[k]),
            (Some(cols.dq_idx), &mut model.dq[k]),
            (cols.v_idx, &mut model.v[k]),
            (cols.u_idx, &mut model.u[k]),
            (cols.omega_idx, &mut model.omega[k]),
            (cols.j_rot_idx, &mut model.j_rot[k]),
            (cols.w_div_wc_idx, &mut model.aux.w_div_wc[k]),
            (cols.rti_idx, &mut model.aux.alpha_rti[k]),
            (cols.erad_rsp_idx, &mut model.aux.rsp.erad_rsp[k]),
            (cols.fr_rsp_idx, &mut model.aux.rsp.fr_rsp[k]),
        ] {
            if let Some(idx) = opt_idx {
                *dst = parse_fortran_f64(toks[offset + idx])?;
            }
        }
        // `xh(i_alpha_RTI,k) = vec(j)` (`star/private/read_model.f90:633`);
        // `alpha_RTI = max(0d0, xh)` follows when the variables are unpacked.
        if cols.rti_idx.is_some() {
            model.aux.alpha_rti_xh.resize(model.nz, 0.0);
            model.aux.alpha_rti_xh[k] = model.aux.alpha_rti[k];
            model.aux.alpha_rti[k] = model.aux.alpha_rti_xh[k].max(0.0);
        }
        if let Some(idx) = cols.w_idx {
            // `xh(i_w,k)` read as `s% w(k)` (`star/private/read_model.f90`).
            let w_val = parse_fortran_f64(toks[offset + idx])?;
            model.aux.rsp.w[k] = w_val;
            model.aux.etrb[k] = spyres_math::pow2(w_val);
        } else if let Some(idx) = cols.et_rsp_idx {
            let et = parse_fortran_f64(toks[offset + idx])?;
            model.aux.etrb[k] = et;
            model.aux.rsp.et_rsp[k] = et;
        }
        if let Some(idx) = cols.hp_idx {
            let hp = parse_fortran_f64(toks[offset + idx])?;
            model.aux.rsp.hp_face[k] = hp;
            model.scale_height[k] = hp;
        }
        if let Some(idx) = cols.vc_idx {
            let vc = parse_fortran_f64(toks[offset + idx])?;
            (model.mlt_vc[k], model.conv_vel[k]) = (vc, vc);
        }
        for (ii, &p) in perm.iter().enumerate() {
            model.xa[k * species + p] =
                parse_fortran_f64(toks[offset + cols.iso_start_idx + ii])?;
        }
        k += 1;
    }

    // `star/private/read_model.f90:658-662`.
    if model.controls.rotation_flag && !model.controls.d_omega_flag {
        let n_d_omega = model.aux.rotmix.d_omega.len().min(nz);
        model.aux.rotmix.d_omega[..n_d_omega].fill(0.0);
    }
    if model.controls.rotation_flag && !model.controls.am_nu_rot_flag {
        let n_nu = model.aux.am_nu_rot.len().min(nz);
        model.aux.am_nu_rot[..n_nu].fill(0.0);
    }
    Ok(())
}

/// Parses the `previous model` property block (`read_prev_properties`,
/// `star/private/read_model.f90:468-518`).
fn read_prev_properties<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    model: &mut StarModel,
) -> Result<f64, StarError> {
    let mut prev_mass_opt = None;
    let mut prev_dt_opt = None;
    let mut prev_dt_next_opt = None;
    let mut parsed_mstar_old = model.mstar_old;
    let mut tmp = 0.0_f64;

    for line in lines {
        let t = line.trim();
        if t.is_empty() || t.starts_with("previous model") {
            continue;
        }
        if match_keyword("previous n_shells", t, &mut tmp)
            || match_keyword("year_month_day_when_created", t, &mut tmp)
        {
            continue;
        }
        if match_keyword("previous mass (grams)", t, &mut tmp) {
            parsed_mstar_old = tmp;
            prev_mass_opt = Some(tmp);
        } else if match_keyword("timestep (seconds)", t, &mut tmp) {
            // `read_model.f90:490`: `timestep (seconds)` unconditionally sets `s% dt`.
            model.dt = tmp;
            prev_dt_opt = Some(tmp);
        } else if match_keyword("dt_next (seconds)", t, &mut tmp) {
            model.dt_next = tmp;
            prev_dt_next_opt = Some(tmp);
        }
    }

    let missing_or_neg =
        |opt: Option<f64>| !matches!(opt, Some(v) if v.is_finite() && v >= 0.0);
    if missing_or_neg(prev_dt_opt) {
        return Err(StarError::IoError(String::from(
            "missing or negative dt for previous model \
             (`star/private/read_model.f90:505-508`)",
        )));
    }
    if missing_or_neg(prev_mass_opt) {
        return Err(StarError::IoError(String::from(
            "missing or negative mstar_old for previous model \
             (`star/private/read_model.f90:509-512`)",
        )));
    }
    if missing_or_neg(prev_dt_next_opt) {
        return Err(StarError::IoError(String::from(
            "missing or negative dt_next for previous model \
             (`star/private/read_model.f90:513-516`)",
        )));
    }
    Ok(parsed_mstar_old)
}

/// Reads the trailing previous-model block when `bit_for_2models` is set
/// (`read_prev`, `star/private/read_model.f90:433-465`).
fn read_prev<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    model: &mut StarModel,
    do_read_prev: bool,
) -> Result<f64, StarError> {
    if !do_read_prev {
        model.generations = 1;
        return Ok(model.mstar_old);
    }
    let res = read_prev_properties(lines, model)?;
    // `read_model.f90:463`: `read_prev` restores `dt`/`mstar_old`/`dt_next`
    // while keeping `generations = 1`.
    model.generations = 1;
    Ok(res)
}

/// Parses an upstream MESA ASCII `.mod` string into a [`StarModel`]
/// (`read_model.f90`), supporting all standard, `RSP` (`32812`), and `RSP2`
/// `.mod` column layouts.
///
/// # Errors
/// Returns [`StarError::IoError`] if the `.mod` text is malformed.
pub fn read_mod_str(
    text: &str,
    controls: StarControls,
    job: StarJobControls,
) -> Result<StarModel, StarError> {
    read_mod_str_with_dir(text, controls, job, None)
}

/// `write(*,'(A)'); write(*,1) 'WARNING: changing to saved <name> =', x;
/// write(*,'(A)')` (`star/private/read_model.f90:309-311, 319-321,
/// 329-331`).
fn write_saved_factor_warning(name: &str, x: f64) {
    println!();
    for r in crate::evolve::timestep_checks::mesa_format_records(
        &format!("WARNING: changing to saved {name} ="),
        &[],
        &[x],
    ) {
        println!("{r}");
    }
    println!();
}

/// Hook invoked inside [`read_mod_str_with_net_hook`] at the upstream
/// `do_read_saved_model` `set_net` site (`star/private/read_model.f90:381`).
pub(crate) type ModNetSetupHook<'a> =
    &'a mut dyn FnMut(
        &StarControls,
        &StarJobControls,
        usize,
        f64,
        f64,
        f64,
    ) -> Result<StarModel, StarError>;

/// Parses a MESA `.mod` text file (`star/private/read_model.f90`), resolving
/// any non-empty network name against `search_dir` before falling back to the
/// built-in network bundle (`net/private/net_initialize.f90:286-302`).
///
/// # Errors
/// Returns [`StarError`] if headers, zone columns, or the requested network
/// fail validation.
pub fn read_mod_str_with_dir(
    text: &str,
    controls: StarControls,
    job: StarJobControls,
    search_dir: Option<&std::path::Path>,
) -> Result<StarModel, StarError> {
    read_mod_str_with_net_hook(text, controls, job, search_dir, None, false)
}

/// [`read_mod_str_with_dir`] with an optional `set_net` hook invoked at the
/// upstream `do_read_saved_model` site (`star/private/read_model.f90:381`)
/// after header `species`/`mstar`/`xmstar`/`M_center` and `file_type` bits are
/// set and before `get_chem_col_names` / array allocation.
///
/// When `only_if_rsp` is `true`, `net_hook` runs only if the `.mod` carries
/// `RSP_flag = true`, preventing duplicate `set_rate_factors` invocations when
/// the caller skips non-RSP models.
///
/// # Errors
/// Returns [`StarError`] if headers, zone columns, `net_hook`, or network setup fail.
pub(crate) fn read_mod_str_with_net_hook(
    text: &str,
    mut controls: StarControls,
    mut job: StarJobControls,
    search_dir: Option<&std::path::Path>,
    mut net_hook: Option<ModNetSetupHook<'_>>,
    only_if_rsp: bool,
) -> Result<StarModel, StarError> {
    let mut lines = text.lines();
    let parsed = read_properties(&mut lines, &controls, &job.net_name)?;
    let props = parsed.props;
    let nz = usize::try_from(props.n_shells).unwrap_or(0);
    let header_species = usize::try_from(props.species).map_err(|_| {
        StarError::IoError(String::from("invalid .mod species"))
    })?;
    let m_msun = props.m_div_msun;
    controls.initial_z = props.initial_z;
    job.net_name = props.net_name;

    if nz == 0
        || parsed.header_cols.len() < 5
        || !m_msun.is_finite()
        || m_msun < 0.0
        || !controls.initial_z.is_finite()
        || controls.initial_z < 0.0
    {
        return Err(StarError::IoError(String::from("malformed .mod header")));
    }

    // Apply saved atmosphere/opacity scaling factors (`read_model.f90:307-335`).
    let mut force_tau_factor = 0.0_f64;
    if (props.tau_factor - controls.tau_factor).abs()
        > props.tau_factor * 1.0e-9
        && controls.tau_factor != job.set_to_this_tau_factor
    {
        write_saved_factor_warning("tau_factor", props.tau_factor);
        controls.tau_factor = props.tau_factor;
        force_tau_factor = props.tau_factor;
    }
    // `star/private/read_model.f90:317-325`, with the WARNING lines.
    let mut force_tsurf_factor = 0.0_f64;
    if (props.tsurf_factor - controls.misc.tsurf_factor).abs()
        > props.tsurf_factor * 1.0e-9
        && controls.misc.tsurf_factor != job.set_to_this_tsurf_factor
    {
        write_saved_factor_warning("Tsurf_factor", props.tsurf_factor);
        controls.misc.tsurf_factor = props.tsurf_factor;
        force_tsurf_factor = props.tsurf_factor;
    }
    let mut force_opacity_factor = 0.0_f64;
    // `.and. s% opacity_factor /= s% job% relax_to_this_opacity_factor`:
    // not when the inlist just set it (`read_model.f90:327-328`).
    if (props.opacity_factor - controls.opacity_factor).abs()
        > props.opacity_factor * 1.0e-9
        && controls.opacity_factor != job.relax_to_this_opacity_factor
    {
        write_saved_factor_warning("opacity_factor", props.opacity_factor);
        controls.opacity_factor = props.opacity_factor;
        force_opacity_factor = props.opacity_factor;
    }
    // `read_model.f90:337-342`: a warning only.
    if (props.mixing_length_alpha - controls.mixing_length_alpha).abs()
        > props.mixing_length_alpha * 1.0e-9
    {
        println!();
        for (label, x) in [
            (
                "WARNING: model saved with mixing_length_alpha =",
                props.mixing_length_alpha,
            ),
            (
                "but current setting for mixing_length_alpha =",
                controls.mixing_length_alpha,
            ),
        ] {
            for r in crate::evolve::timestep_checks::mesa_format_records(
                label,
                &[],
                &[x],
            ) {
                println!("{r}");
            }
        }
        println!();
    }

    let find_col = |name: &str| -> Result<usize, StarError> {
        parsed
            .header_cols
            .iter()
            .position(|c| c == name)
            .ok_or_else(|| StarError::IoError(format!("missing {name} col")))
    };
    let (lnd_idx, lnt_idx) = (find_col("lnd")?, find_col("lnT")?);
    let (lnr_idx, lum_idx, dq_idx) =
        (find_col("lnR")?, find_col("L")?, find_col("dq")?);

    // `read_model.f90:344-353`: apply `file_type` bits before `set_net`
    // (`:381`) when the `.mod` header provides them.
    if let Some(ft) = parsed.file_type_opt {
        let bit = |b: u32| (ft & (1 << b)) != 0;
        controls.v_flag = bit(BIT_FOR_VELOCITY);
        controls.u_flag = bit(BIT_FOR_U);
        controls.rotation_flag = bit(BIT_FOR_ROTATION);
        controls.d_omega_flag = bit(BIT_FOR_D_OMEGA);
        controls.am_nu_rot_flag = bit(BIT_FOR_AM_NU_ROT);
        controls.rti_flag = bit(BIT_FOR_RTI);
        // `s% RSP_flag = BTEST(file_type, bit_for_RSP)` and likewise
        // `RSP2_flag` (`read_model.f90:352-353`).
        controls.rsp_flag = bit(BIT_FOR_RSP);
        controls.rsp2_flag = bit(BIT_FOR_RSP2);
        let _ = ft & (1 << BIT_FOR_NO_L_BASIC_VARIABLE);
    }

    let pre_mstar = m_msun * M_SUN;
    let (pre_xmstar, pre_m_center) = if props.xmstar >= 0.0 {
        (props.xmstar, pre_mstar - props.xmstar)
    } else {
        (pre_mstar, 0.0)
    };
    // Structural SPYRES guard (no upstream line): `rsp/driver.rs` peeks at
    // `load_saved_model` before `job_init.rs`, so run `net_hook` there only
    // when the parsed `rsp_flag` matches `rsp/driver.rs`'s handled check.
    let will_set_rsp_flag = if parsed.file_type_opt.is_some() {
        controls.rsp_flag
    } else {
        parsed.header_cols.iter().any(|c| c == "et_RSP")
    };
    let should_run_net_hook =
        net_hook.is_some() && (!only_if_rsp || will_set_rsp_flag);
    let net_shell = if should_run_net_hook {
        let hook = net_hook.as_mut().expect("checked Some");
        Some(hook(
            &controls,
            &job,
            header_species,
            pre_mstar,
            pre_xmstar,
            pre_m_center,
        )?)
    } else {
        None
    };
    if let Some(ref ns) = net_shell {
        controls = ns.controls.get().clone();
        job = ns.job.get().clone();
    }

    let (iso_names, chem_id, perm) = get_chem_col_names(
        &parsed.header_line,
        &parsed.header_cols,
        header_species,
        &job.net_name,
        search_dir,
    )?;
    let species = iso_names.len();
    let iso_start_idx = parsed.header_cols.len() - species;
    let pre_iso_cols = &parsed.header_cols[..iso_start_idx];
    let col_pos = |name: &str| pre_iso_cols.iter().position(|c| c == name);
    let (v_idx, u_idx) = (col_pos("v"), col_pos("u"));
    let (omega_idx, j_rot_idx) = (col_pos("omega"), col_pos("j_rot"));
    let (w_div_wc_idx, w_idx, hp_idx) =
        (col_pos("w_div_wc"), col_pos("w"), col_pos("Hp"));
    let (et_rsp_idx, erad_rsp_idx, fr_rsp_idx) =
        (col_pos("et_RSP"), col_pos("erad_RSP"), col_pos("Fr_RSP"));
    let rti_idx = pre_iso_cols
        .iter()
        .position(|c| c.eq_ignore_ascii_case("alpha_rti"));
    let vc_idx = col_pos("conv_vel").or_else(|| col_pos("mlt_vc"));

    let had_non_rsp_mod = et_rsp_idx.is_none();
    if parsed.file_type_opt.is_none() {
        controls.v_flag = v_idx.is_some();
        controls.u_flag = u_idx.is_some();
        controls.rotation_flag = omega_idx.is_some();
        controls.rti_flag = rti_idx.is_some();
        controls.rsp_flag = et_rsp_idx.is_some();
        controls.rsp2_flag = w_idx.is_some() && hp_idx.is_some();
    }

    let mut model = StarModel::new(nz, chem_id, job.clone(), controls);
    if let Some(ns) = net_shell {
        crate::init::job_init::apply_model_builder_net_state(&mut model, ns);
    }
    model.aux.have_j_rot = j_rot_idx.is_some()
        || parsed
            .file_type_opt
            .is_some_and(|ft| ft & (1 << BIT_FOR_J_ROT) != 0);
    model.mstar = m_msun * M_SUN;
    (model.mstar_start, model.mstar_old) = (model.mstar, model.mstar);
    if props.xmstar >= 0.0 {
        model.xmstar = props.xmstar;
        model.m_center = model.mstar - props.xmstar;
    } else {
        model.m_center = 0.0;
        model.xmstar = model.mstar;
    }
    (model.m_center_old, model.xmstar_old) = (model.m_center, model.xmstar);
    (model.r_center, model.l_center, model.v_center) =
        (props.r_center, props.l_center, props.v_center);
    model.aux.total_energy = parsed.total_energy;
    model.aux.cumulative_energy_error = props.cumulative_energy_error;
    let mod_num = usize::try_from(props.model_number).unwrap_or(1);
    let mod_retries = usize::try_from(props.num_retries).unwrap_or(0);
    let eff_num_retries = if model.job.set_initial_number_retries {
        model.job.initial_number_retries
    } else {
        mod_retries
    };
    (model.model_number, model.num_retries) = (mod_num, eff_num_retries);
    (model.star_age, model.teff) = (props.star_age, props.teff);
    // `model_builder` sets `s% dt = 0` and `s% dt_next = -1` before
    // `do_read_saved_model` (`star/private/init.f90:896, 925`); only the
    // previous-model block below changes them (`read_prev_properties`,
    // `star/private/read_model.f90:474-498`). `dt_old` is not set.
    (model.dt, model.dt_next) = (0.0, -1.0);

    let cols = ModZoneColumns {
        total_cols: parsed.header_cols.len(),
        iso_start_idx,
        lnd_idx,
        lnt_idx,
        lnr_idx,
        lum_idx,
        dq_idx,
        v_idx,
        u_idx,
        omega_idx,
        j_rot_idx,
        w_div_wc_idx,
        w_idx,
        hp_idx,
        et_rsp_idx,
        erad_rsp_idx,
        fr_rsp_idx,
        rti_idx,
        vc_idx,
    };
    read1_model(&mut lines, &mut model, &cols, &perm)?;

    // `read_model.f90:433-465`: the previous-model properties are read only
    // when the header sets `bit_for_2models` (2).
    let do_read_prev = parsed
        .file_type_opt
        .is_some_and(|ft| ft & (1 << BIT_FOR_2MODELS) != 0);
    let parsed_mstar_old = read_prev(&mut lines, &mut model, do_read_prev)?;

    let saved_dq = model.dq.clone();
    let saved_vc = vc_idx.map(|_| model.mlt_vc.clone());
    let saved_hp = hp_idx.map(|_| model.aux.rsp.hp_face.clone());
    let sh = &mut model.aux.step_hist;
    sh.power_h_burn = parsed.mod_powers[0];
    sh.power_he_burn = parsed.mod_powers[1];
    sh.power_z_burn = parsed.mod_powers[2];
    sh.power_photo = parsed.mod_powers[3];
    sh.power_nuc_burn = parsed.mod_powers[4];
    sh.force_tau_factor = force_tau_factor;
    sh.force_tsurf_factor = force_tsurf_factor;
    sh.force_opacity_factor = force_opacity_factor;
    if model.controls.rsp_flag {
        if (saved_dq.iter().sum::<f64>() - 1.0).abs() <= 1.0e-12 {
            model.dq.clone_from(&saved_dq);
            model.dq_old = saved_dq;
        }
        model.set_qs()?;
        model.set_xqs()?;
        model.set_m_and_dm();
        model.pack_xh();
        model.set_m_grav_and_grav()?;
        model.try_unpack_xh()?;
        crate::micro::micro::set_basic_vars(&mut model)?;
        model.save_start_values()?;
        model.save_old_values();
        model.generations = 1;
    } else {
        model.finish_init_model()?;
        if (saved_dq.iter().sum::<f64>() - 1.0).abs() <= 1.0e-12 {
            model.dq.clone_from(&saved_dq);
            model.dq_old = saved_dq;
            model.set_qs()?;
            model.set_xqs()?;
            model.set_m_and_dm();
            model.set_m_grav_and_grav()?;
        }
    }
    if let Some(vc) = saved_vc {
        model.conv_vel.clone_from(&vc);
        model.aux.mlt_vc_old.clone_from(&vc);
        model.mlt_vc = vc;
        model.aux.have_mlt_vc = true;
        // Upstream `init.f90:541` + `read_model.f90:157-162`: keep `.mod`
        // `mlt_vc` intact across startup `set_vars` until `set_current_to_old`.
        model.aux.okay_to_set_mlt_vc = false;
    } else {
        model.aux.okay_to_set_mlt_vc = true;
    }
    if let Some(hp) = saved_hp {
        model.scale_height.clone_from(&hp);
        model.aux.rsp.hp_face = hp;
    }
    model.mstar_old = parsed_mstar_old;
    model.init_model_number = model.model_number as isize;
    // `s% time = s% star_age*secyer` (`star/private/read_model.f90:305`);
    // `finish_load_model` then derives `star_age = time/secyer` back from
    // it (`do_report`, `read_model.f90:198`).
    model.time_sec = model.star_age * spyres_const::SECYER;
    model.time_old_sec = model.star_age_old * spyres_const::SECYER;
    model.m_center_old = model.m_center;
    model.xmstar_old = model.xmstar;
    model.r_center_old = model.r_center;
    model.l_center_old = model.l_center;
    model.v_center_old = model.v_center;
    model.aux.crystal_core_boundary_mass = props.crystal_core_boundary_mass;
    model.aux.burn_zone_mass_non_rsp_computed = had_non_rsp_mod;

    Ok(model)
}

/// Alias of [`read_mod_str_with_dir`] matching upstream `do_read_saved_model`
/// (`star/private/read_model.f90:208-443`).
///
/// # Errors
/// Returns [`StarError`] if headers, zone columns, or the requested network
/// fail validation.
pub fn do_read_saved_model(
    text: &str,
    controls: StarControls,
    job: StarJobControls,
    search_dir: Option<&std::path::Path>,
) -> Result<StarModel, StarError> {
    read_mod_str_with_dir(text, controls, job, search_dir)
}

pub use crate::io::photo_io::{
    compute_photo_checksum, load_photo_bytes, output_star_photo,
    photo_numerics_mode, read_photo_bytes, read_photo_bytes_with_extras,
    read_star_photo, try_write_photo_bytes, write_photo_bytes,
    PHOTO_FORMAT_VERSION,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_mod_places_u_after_omega_j_rot_and_reads_properties_smoke() {
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_nuclide_index("h1").expect("h1");
        let he4 = cat.get_nuclide_index("he4").expect("he4");
        let mut model = StarModel::new(
            2,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls {
                v_flag: true,
                u_flag: true,
                rotation_flag: true,
                opacity_factor: 1.4,
                tau_factor: 0.5,
                ..StarControls::default()
            },
        );
        model.override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.net_name.clear();
        }).unwrap();
        model.dq = vec![0.6, 0.4];
        model.xa = vec![0.7, 0.3, 0.7, 0.3];
        model.lnd = vec![-20.0, -10.0];
        model.ln_t = vec![10.0, 14.0];
        model.ln_r = vec![24.0, 23.0];
        model.lum = vec![1.0e33, 0.5e33];
        model.v = vec![1.0, 2.0];
        model.u = vec![3.0, 4.0];
        model.omega = vec![5.0e-5, 6.0e-5];
        model.j_rot = vec![7.0e14, 8.0e14];
        model.aux.total_energy = -1.0e48;
        model.aux.cumulative_energy_error = 1.0e42;

        let text = write_mod_string(&model).expect("write_mod_string");
        let col_line = text
            .lines()
            .find(|l| l.trim_start().starts_with("lnd "))
            .expect("header line");
        let cols: Vec<&str> = col_line.split_whitespace().collect();
        let pos_v = cols.iter().position(|&c| c == "v").expect("v");
        let pos_om = cols.iter().position(|&c| c == "omega").expect("omega");
        let pos_j = cols.iter().position(|&c| c == "j_rot").expect("j_rot");
        let pos_u = cols.iter().position(|&c| c == "u").expect("u");
        assert!(pos_v < pos_om && pos_om < pos_j && pos_j < pos_u);
        assert!(text.contains("cumulative_error/total_energy"));

        let mut match_ctrl = StarControls {
            opacity_factor: 1.4,
            tau_factor: 0.5,
            ..StarControls::default()
        };
        let mut loaded =
            read_mod_str(&text, match_ctrl.clone(), StarJobControls::default())
                .expect("reload mod");
        assert_eq!(loaded.aux.step_hist.force_opacity_factor, 0.0);
        assert_eq!(loaded.aux.step_hist.force_tau_factor, 0.0);

        match_ctrl.opacity_factor = 1.0;
        loaded = do_read_saved_model(
            &text,
            match_ctrl,
            StarJobControls::default(),
            None,
        )
        .expect("reload saved opacity_factor");
        assert!((loaded.controls.opacity_factor - 1.4).abs() < 1.0e-12);
        assert!(
            (loaded.aux.step_hist.force_opacity_factor - 1.4).abs() < 1.0e-12
        );
        assert!(!loaded.controls.d_omega_flag);
        assert!(loaded.aux.rotmix.d_omega.iter().all(|&x| x == 0.0));
        assert!(loaded.aux.am_nu_rot.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn read_ignores_year_for_time_step_and_leaves_dt_old_unset() {
        // `read_properties` has no `year_for_time_step` keyword
        // (`star/private/read_model.f90:811-843`); `model_builder` sets
        // `dt = 0`, `dt_next = -1` before the read
        // (`star/private/init.f90:896, 925`), and only the previous-model
        // block sets them (`read_model.f90:474-498`).
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_nuclide_index("h1").expect("h1");
        let he4 = cat.get_nuclide_index("he4").expect("he4");
        let mut model = StarModel::new(
            2,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.net_name.clear();
        }).unwrap();
        model.dq = vec![0.6, 0.4];
        model.xa = vec![0.7, 0.3, 0.7, 0.3];
        model.lnd = vec![-20.0, -10.0];
        model.ln_t = vec![10.0, 14.0];
        model.ln_r = vec![24.0, 23.0];
        model.lum = vec![1.0e33, 0.5e33];
        model.dt = 7.0e7;
        model.dt_next = 9.0e7;
        let written = write_mod_string(&model).expect("write_mod_string");
        // `write_model` writes no `year_for_time_step`
        // (`star/private/write_model.f90`); add the line by hand to check
        // that the reader skips it.
        assert!(!written.contains("year_for_time_step"));
        let n_shells_line = written
            .lines()
            .find(|l| l.trim_start().starts_with("n_shells"))
            .expect("n_shells line");
        let text = written.replacen(
            n_shells_line,
            &format!(
                "{n_shells_line}\n                    year_for_time_step    \
                 1.0000000000000000D+03"
            ),
            1,
        );
        assert!(text.contains("year_for_time_step"));
        let loaded = read_mod_str(
            &text,
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect("reload mod");
        if text.contains("previous model") {
            assert_eq!(loaded.dt.to_bits(), 7.0e7_f64.to_bits());
        } else {
            assert_eq!(loaded.dt.to_bits(), 0.0_f64.to_bits());
            assert_eq!(loaded.dt_next.to_bits(), (-1.0_f64).to_bits());
        }
        assert_eq!(loaded.dt_old.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn read_mod_str_rejects_missing_species_header_key() {
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_nuclide_index("h1").expect("h1");
        let he4 = cat.get_nuclide_index("he4").expect("he4");
        let mut model = StarModel::new(
            2,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.net_name.clear();
        }).unwrap();
        model.dq = vec![0.6, 0.4];
        model.xa = vec![0.7, 0.3, 0.7, 0.3];
        model.lnd = vec![-20.0, -10.0];
        model.ln_t = vec![10.0, 14.0];
        model.ln_r = vec![24.0, 23.0];
        model.lum = vec![1.0e33, 0.5e33];
        let written = write_mod_string(&model).expect("write_mod_string");
        let mut stripped: String = written
            .lines()
            .filter(|l| !l.trim_start().starts_with("species "))
            .collect::<Vec<_>>()
            .join("\n");
        stripped.push('\n');
        let err = read_mod_str(
            &stripped,
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect_err("missing species key must return explicit error");
        let msg = err.to_string();
        assert!(msg.contains("read_model.f90:281,817"), "{msg}");
        assert!(msg.contains("#1949"), "{msg}");
    }

    fn mod_string_with_species_zero() -> String {
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_nuclide_index("h1").expect("h1");
        let he4 = cat.get_nuclide_index("he4").expect("he4");
        let mut model = StarModel::new(
            2,
            vec![h1, he4],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.override_job_with("test", "test setup", |ctl_mut| {
            ctl_mut.net_name.clear();
        }).unwrap();
        model.dq = vec![0.6, 0.4];
        model.xa = vec![0.7, 0.3, 0.7, 0.3];
        model.lnd = vec![-20.0, -10.0];
        model.ln_t = vec![10.0, 14.0];
        model.ln_r = vec![24.0, 23.0];
        model.lum = vec![1.0e33, 0.5e33];
        let written = write_mod_string(&model).expect("write_mod_string");
        let mut out = Vec::new();
        for line in written.lines() {
            if line.trim_start().starts_with("species ") {
                out.push("  species           0");
            } else {
                out.push(line);
            }
        }
        let mut joined = out.join("\n");
        joined.push('\n');
        joined
    }

    #[test]
    fn read_mod_str_species_zero_with_iso_cols_errors_for_oob_write() {
        let mod_str = mod_string_with_species_zero();
        let err = read_mod_str(
            &mod_str,
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect_err(
            "species 0 with isotope cols must error in get_chem_col_names",
        );
        let msg = err.to_string();
        assert!(!msg.contains("invalid .mod species 0"), "{msg}");
        assert!(msg.contains("read_model.f90:405,975-976"), "{msg}");
        assert!(msg.contains("names(1)/perm(1)"), "{msg}");
        assert!(msg.contains("#1955"), "{msg}");
    }

    #[test]
    fn read_mod_str_species_zero_without_iso_cols_errors_in_get_chem_col_names()
    {
        let with_zero = mod_string_with_species_zero();
        let mut mod_str = with_zero
            .lines()
            .map(|line| {
                if line.trim_start().starts_with("lnd ") {
                    "                lnd lnT lnR L dq"
                } else {
                    line
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        mod_str.push('\n');
        let err = read_mod_str(
            &mod_str,
            StarControls::default(),
            StarJobControls::default(),
        )
        .expect_err(
            "species 0 without isotope cols must error in get_chem_col_names",
        );
        let msg = err.to_string();
        assert!(msg.contains("read_model.f90:941-943"), "{msg}");
        assert!(!msg.contains("#1955"), "{msg}");
    }
}
