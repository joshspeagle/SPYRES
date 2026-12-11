// SPDX-License-Identifier: GPL-3.0-or-later
//! Stellar model ASCII `.mod` reader/writer (`read_model.f90`, `write_model.f90`)
//! and binary `.photo` restart checkpoint serializer (`photo_in.f90`,
//! `photo_out.f90`).

use std::fmt::Write as _;

use spyres_chem::NuclideCatalog;
use spyres_const::{M_SUN, SECYER};
use spyres_math::safe_log10;

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::init::zams::parse_fortran_f64;
use crate::io::read_model_extra::{
    match_keyword, match_keyword_for_string, parse_property_line,
    SavedModelProperties,
};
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

/// Formats one real column entry matching `write1` (`star/private/write_model.f90:243-251`).
#[inline]
fn write1_field(out: &mut String, val: f64) {
    write!(out, "  {val:>24.16E}").unwrap();
}

/// Formats one real entry followed by a newline matching `write1_eol`
/// (`star/private/write_model.f90:236-241`).
#[inline]
fn write1_eol(out: &mut String, val: f64) {
    write1_field(out, val);
    writeln!(out).unwrap();
}

/// Column selection flags for [`write_mod_string`] and [`write_mod_column_header`].
#[derive(Clone, Copy)]
struct WriteModCols {
    rsp: bool,
    rsp2: bool,
    v: bool,
    rot: bool,
    u: bool,
    rti: bool,
    mlt_vc: bool,
}

/// Writes the zone-table column header line matching `header`
/// (`star/private/write_model.f90:253-276`).
fn write_mod_column_header(
    out: &mut String,
    model: &StarModel,
    cols: WriteModCols,
) {
    write!(
        out,
        "        lnd                       lnT                       lnR"
    )
    .unwrap();
    if cols.rsp {
        for col in ["et_RSP", "erad_RSP", "Fr_RSP"] {
            write!(out, "  {col:>24}").unwrap();
        }
    } else if cols.rsp2 {
        for col in ["w", "Hp"] {
            write!(out, "  {col:>24}").unwrap();
        }
    }
    for col in ["L", "dq"] {
        write!(out, "  {col:>24}").unwrap();
    }
    for (col_name, show) in [
        ("v", cols.v),
        ("omega", cols.rot),
        ("j_rot", cols.rot),
        ("u", cols.u),
        ("alpha_RTI", cols.rti),
        ("mlt_vc", cols.mlt_vc),
    ] {
        if show {
            write!(out, "  {col_name:>24}").unwrap();
        }
    }
    for name in &model.iso_names {
        write!(out, "  {name:>24}").unwrap();
    }
    writeln!(out).unwrap();
}

/// Serializes a [`StarModel`] into an upstream MESA ASCII `.mod` string
/// (`write_model.f90`), preserving the exact `file_type` bitmask (`32812` for
/// `RSP` with a stored previous model), core boundary headers, and `RSP` /
/// `RSP2` zone columns.
///
/// # Errors
/// Returns [`StarError::IoError`] if formatting fails.
pub fn write_mod_string(model: &StarModel) -> Result<String, StarError> {
    let nz = model.nz;
    let write_v = model.controls.v_flag && model.v.len() == nz;
    let write_u = model.controls.u_flag && model.u.len() == nz;
    let write_rot = model.controls.rotation_flag
        && model.omega.len() == nz
        && model.j_rot.len() == nz;
    let write_rti = model.controls.rti_flag && model.aux.alpha_rti.len() == nz;
    let write_rsp = model.controls.rsp_flag
        && model.aux.rsp.et_rsp.len() == nz
        && model.aux.rsp.erad_rsp.len() == nz
        && model.aux.rsp.fr_rsp.len() == nz;
    let write_rsp2 = !write_rsp
        && model.controls.rsp2_flag
        && model.aux.rsp.hp_face.len() == nz;
    let write_mlt_vc = model.mlt_vc.len() == nz
        && (write_rsp
            || model.aux.have_mlt_vc
            || model.mlt_vc.iter().any(|&x| x != 0.0));

    // `write_model.f90:74-77`: `prev_flag = (s% nz_old == s% nz .and.
    // s% generations > 1)` sets `bit_for_2models` (2) and gates the
    // "previous model" block (`:218-231`). `dq_old` is copied with the other
    // old-model vectors when upstream sets `s% nz_old = s% nz`
    // (`evolve_support.f90:81`), so its length stands for `nz_old`.
    let prev_flag = model.generations > 1 && model.dq_old.len() == nz;
    let mut file_type = 0_u32;
    if write_rti {
        file_type |= 1 << BIT_FOR_RTI;
    }
    if prev_flag {
        file_type |= 1 << BIT_FOR_2MODELS;
    }
    if write_v {
        file_type |= 1 << BIT_FOR_VELOCITY;
    }
    if write_u {
        file_type |= 1 << BIT_FOR_U;
    }
    if write_rot {
        file_type |= (1 << BIT_FOR_ROTATION) | (1 << BIT_FOR_J_ROT);
    }
    if write_rsp {
        file_type |= 1 << BIT_FOR_RSP;
    }
    if write_rsp2 {
        file_type |= 1 << BIT_FOR_RSP2;
    }
    if write_mlt_vc {
        file_type |= 1 << BIT_FOR_MLT_VC;
    }

    let mut out = String::with_capacity(nz * 260 + 1200);
    writeln!(
        out,
        "! note: initial lines of file can contain comments\n! spyres math_backend: {}\n!",
        spyres_math::numerics_mode().as_str()
    )
    .unwrap();
    write!(out, "{file_type:14} -- model for mesa/star").unwrap();
    for (bit, desc) in [
        (BIT_FOR_VELOCITY, ", cell boundary velocities (v)"),
        (BIT_FOR_ROTATION, ", angular velocities (omega)"),
        (BIT_FOR_J_ROT, ", specific angular momentum (j_rot)"),
        (BIT_FOR_D_OMEGA, ", omega diffusion coefficients (D_omega)"),
        (BIT_FOR_AM_NU_ROT, ", am_nu_rot diffusion coefficients"),
        (BIT_FOR_U, ", cell center Riemann velocities (u)"),
        (
            BIT_FOR_RTI,
            ", Rayleigh-Taylor instabilities (alpha_RTI)",
        ),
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
        ". cgs units. lnd=ln(density), lnT=ln(temperature), lnR=ln(radius), L=luminosity",
    );
    if model.m_center == 0.0 {
        out.push_str(
            ", dq=fraction of total mstar in cell; remaining cols are mass fractions.",
        );
    } else {
        out.push_str(
            ", dq=fraction of xmstar=(mstar-mcenter) in cell; remaining cols are mass fractions.",
        );
    }
    writeln!(out, "\n").unwrap();

    let (m_msun, dt_yrs, z_init) = (
        model.mstar / M_SUN,
        model.dt / SECYER,
        model.controls.initial_z,
    );
    let (mn, age, sp) = (model.model_number, model.star_age, model.species);
    writeln!(out, "             M/Msun      {m_msun:26.16E}").unwrap();
    writeln!(out, "       model_number      {mn:26}").unwrap();
    writeln!(out, "           star_age      {age:26.16E}").unwrap();
    writeln!(out, "          initial_z      {z_init:26.16E}").unwrap();
    writeln!(out, "           n_shells      {nz:26}").unwrap();
    writeln!(out, "           net_name   '{}'", model.job.net_name).unwrap();
    writeln!(out, "            species      {sp:26}").unwrap();
    let c_err = model.aux.cumulative_energy_error;
    for (k_str, val, show) in [
        // `if (s% M_center /= 0)`, `if (s% R_center /= 0)`,
        // `if (s% L_center /= 0)` (`star/private/write_model.f90:131, 136,
        // 145`): a negative `L_center` (a core that absorbs energy, as in
        // `ccsn_IIp`) is written too.
        ("xmstar", model.xmstar, model.m_center != 0.0),
        (
            "M_center",
            model.m_center,
            model.m_center != 0.0 && !write_rsp,
        ),
        ("R_center", model.r_center, model.r_center != 0.0),
        ("L_center", model.l_center, model.l_center != 0.0),
        ("v_center", model.v_center, model.v_center != 0.0),
        (
            "tau_factor",
            model.controls.tau_factor,
            model.controls.tau_factor != 1.0,
        ),
        (
            "opacity_factor",
            model.controls.opacity_factor,
            model.controls.opacity_factor != 1.0,
        ),
        (
            "total_energy",
            model.aux.total_energy,
            write_rsp && model.aux.total_energy != 0.0,
        ),
        ("cumulative_energy_error", c_err, c_err != 0.0),
        (
            "crystal_core_boundary_mass",
            model.aux.crystal_core_boundary_mass,
            model.aux.crystal_core_boundary_mass > 0.0,
        ),
    ] {
        if show {
            writeln!(out, "{k_str:>19}      {val:26.16E}").unwrap();
        }
    }
    writeln!(out, "               Teff      {:26.16E}", model.teff).unwrap();
    let sh = &model.aux.step_hist;
    for (k_str, val) in [
        ("power_nuc_burn", sh.power_nuc_burn),
        ("power_h_burn", sh.power_h_burn),
        ("power_he_burn", sh.power_he_burn),
        ("power_z_burn", sh.power_z_burn),
        ("power_photo", sh.power_photo),
    ] {
        writeln!(out, "{k_str:>19}      {val:26.16E}").unwrap();
    }
    if model.aux.total_energy.abs() > 1.0 {
        let rel_err = c_err / model.aux.total_energy;
        writeln!(
            out,
            "cumulative_error/total_energy   {rel_err:26.16E}  log_rel_run_E_err  {:26.16E}",
            safe_log10(rel_err.abs())
        )
        .unwrap();
    }
    if model.num_retries > 0 || write_rsp {
        writeln!(out, "        num_retries      {:26}", model.num_retries)
            .unwrap();
    }
    if !write_rsp {
        writeln!(out, "   year_for_time_step      {dt_yrs:26.16E}").unwrap();
    }
    writeln!(out).unwrap();

    write_mod_column_header(
        &mut out,
        model,
        WriteModCols {
            rsp: write_rsp,
            rsp2: write_rsp2,
            v: write_v,
            rot: write_rot,
            u: write_u,
            rti: write_rti,
            mlt_vc: write_mlt_vc,
        },
    );

    for k in 0..nz {
        write!(out, "{:5}", k + 1).unwrap();
        write1_field(&mut out, model.lnd[k]);
        write1_field(&mut out, model.ln_t[k]);
        write1_field(&mut out, model.ln_r[k]);
        if write_rsp {
            write1_field(&mut out, model.aux.rsp.et_rsp[k]);
            write1_field(&mut out, model.aux.rsp.erad_rsp[k]);
            write1_field(&mut out, model.aux.rsp.fr_rsp[k]);
        } else if write_rsp2 {
            let w_k = model
                .aux
                .etrb
                .get(k)
                .copied()
                .unwrap_or(0.0)
                .max(0.0)
                .sqrt();
            let hp_k = if model.aux.rsp.hp_face[k] > 0.0 {
                model.aux.rsp.hp_face[k]
            } else {
                model.scale_height.get(k).copied().unwrap_or(0.0)
            };
            write1_field(&mut out, w_k);
            write1_field(&mut out, hp_k);
        }
        write1_field(&mut out, model.lum[k]);
        write1_field(&mut out, model.dq[k]);
        for (val, show) in [
            (model.v.get(k).copied().unwrap_or(0.0), write_v),
            (model.omega.get(k).copied().unwrap_or(0.0), write_rot),
            (model.j_rot.get(k).copied().unwrap_or(0.0), write_rot),
            (model.u.get(k).copied().unwrap_or(0.0), write_u),
            (
                model.aux.alpha_rti.get(k).copied().unwrap_or(0.0),
                write_rti,
            ),
            (model.mlt_vc.get(k).copied().unwrap_or(0.0), write_mlt_vc),
        ] {
            if show {
                write1_field(&mut out, val);
            }
        }
        for &x_j in model.cell_xa(k) {
            write1_field(&mut out, x_j);
        }
        writeln!(out).unwrap();
    }

    if !prev_flag {
        return Ok(out);
    }
    let dt_next_to_write = if model.aux.step_hist.dt_next_unclipped > 0.0 {
        model.aux.step_hist.dt_next_unclipped
    } else {
        model.dt_next
    };
    // `write_model.f90:223-229`: `timestep (seconds)` records `s% dt`, not `dt_old`.
    let (m_old, dt_cur, dt_next) =
        (model.mstar_old, model.dt, dt_next_to_write);
    writeln!(out, "\n        previous model\n").unwrap();
    writeln!(out, "   previous n_shells      {nz:26}").unwrap();
    write!(out, "  previous mass (grams)   ").unwrap();
    write1_eol(&mut out, m_old);
    write!(out, "   timestep (seconds)     ").unwrap();
    write1_eol(&mut out, dt_cur);
    write!(out, "    dt_next (seconds)     ").unwrap();
    write1_eol(&mut out, dt_next);
    Ok(out)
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
    header_species: Option<usize>,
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

    if let Some(sp) = header_species {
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
    } else if iso_names.is_empty() {
        return Err(StarError::IoError(String::from(
            "get_chem_col_names: no isotope columns found (`star/private/read_model.f90:941-943`)",
        )));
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
                let sp = v.parse::<usize>().map_err(|e| {
                    StarError::IoError(format!(
                        "invalid .mod species '{v}': {e}"
                    ))
                })?;
                if sp == 0 {
                    return Err(StarError::IoError(String::from(
                        "invalid .mod species 0",
                    )));
                }
                props.species = i64::try_from(sp).unwrap_or(i64::MAX);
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
            let w_val = parse_fortran_f64(toks[offset + idx])?;
            let et = w_val * w_val;
            model.aux.etrb[k] = et;
            model.aux.rsp.et_rsp[k] = et;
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

/// Parses a MESA `.mod` text file (`star/private/read_model.f90`), resolving
/// any non-empty network name against `search_dir` before falling back to the
/// built-in network bundle (`net/private/net_initialize.f90:286-302`).
///
/// # Errors
/// Returns [`StarError`] if headers, zone columns, or the requested network
/// fail validation.
pub fn read_mod_str_with_dir(
    text: &str,
    mut controls: StarControls,
    mut job: StarJobControls,
    search_dir: Option<&std::path::Path>,
) -> Result<StarModel, StarError> {
    let mut lines = text.lines();
    let parsed = read_properties(&mut lines, &controls, &job.net_name)?;
    let props = parsed.props;
    let nz = usize::try_from(props.n_shells).unwrap_or(0);
    let header_species = usize::try_from(props.species).ok().filter(|&s| s > 0);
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
        controls.tau_factor = props.tau_factor;
        force_tau_factor = props.tau_factor;
    }
    let mut force_tsurf_factor = 0.0_f64;
    if (props.tsurf_factor - 1.0).abs() > props.tsurf_factor * 1.0e-9 {
        force_tsurf_factor = props.tsurf_factor;
    }
    let mut force_opacity_factor = 0.0_f64;
    if (props.opacity_factor - controls.opacity_factor).abs()
        > props.opacity_factor * 1.0e-9
    {
        controls.opacity_factor = props.opacity_factor;
        force_opacity_factor = props.opacity_factor;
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
    controls.v_flag |= v_idx.is_some() && !job.change_v_flag;
    controls.u_flag |= u_idx.is_some() && !job.change_u_flag;
    controls.rotation_flag |= omega_idx.is_some() && !job.change_rotation_flag;
    controls.rti_flag |= rti_idx.is_some() && !job.change_initial_rti_flag;
    if let Some(ft) = parsed.file_type_opt {
        controls.d_omega_flag |=
            (ft & (1 << BIT_FOR_D_OMEGA)) != 0 && !job.change_d_omega_flag;
        controls.am_nu_rot_flag |=
            (ft & (1 << BIT_FOR_AM_NU_ROT)) != 0 && !job.change_am_nu_rot_flag;
        // `bit_for_no_L_basic_variable` still carries the `L` column (`read_model.f90:354, 610`).
        let _ = ft & (1 << BIT_FOR_NO_L_BASIC_VARIABLE);
    }
    controls.rsp_flag = if controls.rsp2.change_rsp_flag {
        controls.rsp2.new_rsp_flag
    } else {
        controls.rsp_flag || et_rsp_idx.is_some()
    };
    controls.rsp2_flag = if controls.rsp2.change_rsp2_flag {
        controls.rsp2.new_rsp2_flag
    } else {
        controls.rsp2_flag || (w_idx.is_some() && hp_idx.is_some())
    };
    if controls.rsp2_flag {
        controls.rsp_flag = false;
    }

    let mut model = StarModel::new(nz, chem_id, job.clone(), controls);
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
        model.set_qs();
        model.set_xqs();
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
            model.set_qs();
            model.set_xqs();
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
    photo_numerics_mode, read_photo_bytes, read_star_photo,
    try_write_photo_bytes, write_photo_bytes, PHOTO_FORMAT_VERSION,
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
        model.job.net_name.clear();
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
        model.job.net_name.clear();
        model.dq = vec![0.6, 0.4];
        model.xa = vec![0.7, 0.3, 0.7, 0.3];
        model.lnd = vec![-20.0, -10.0];
        model.ln_t = vec![10.0, 14.0];
        model.ln_r = vec![24.0, 23.0];
        model.lum = vec![1.0e33, 0.5e33];
        model.dt = 7.0e7;
        model.dt_next = 9.0e7;
        let text = write_mod_string(&model).expect("write_mod_string");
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
}
