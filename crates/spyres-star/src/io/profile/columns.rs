// SPDX-License-Identifier: GPL-3.0-or-later
//! `LOGS/profileN.data` column schema and `profile_columns.list` parser
//! (`star/defaults/profile_columns.list` and `star/private/profile.f90`).

use std::fs;
use std::path::{Path, PathBuf};

use spyres_chem::{category_id, NuclideCatalog, NUM_CATEGORIES};
use spyres_schema::strip_fortran_comment;

use crate::controls::StarError;
use crate::io::report::parse_quoted_include_arg;
use crate::state::model::StarModel;

/// Active column declarations from upstream MESA `26.4.1`
/// `star/defaults/profile_columns.list` (`12` columns).
pub const DEFAULT_STAR_PROFILE_COLUMNS_TEXT: &str = "\
zone
mass
logR
logT
logRho
logP
x_mass_fraction_H
y_mass_fraction_He
z_mass_fraction_metals
pp
cno
tri_alpha
";

/// Resolved column specification from `profile_columns.list`
/// (`star/private/profile.f90:43-258` and `star/private/profile_getval.f90:39-216`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileColumnSpec {
    /// Built-in scalar profile column with canonical output header name.
    Scalar(&'static str),
    /// `add_abundances` directive expanding to all active `model.chem_id` nuclides (`profile.f90:160-165`).
    AddAbundances,
    /// `add_log_abundances` directive expanding to `log_<iso>` for all active nuclides (`profile.f90:167-172`).
    AddLogAbundances,
    /// Specific nuclide mass fraction `<iso>` (`abundance_offset`, `profile_getval.f90:161-165, 378-381`).
    Nuclide(usize, String),
    /// Base-10 logarithm of specific nuclide mass fraction `log <iso>` (`log_abundance_offset`, `profile_getval.f90:131-132, 370-377`).
    LogNuclide(usize, String),
    /// Linear nuclear reaction category energy rate in $\mathrm{erg\,g^{-1}\,s^{-1}}$ (`category_offset`, `profile_getval.f90:166-170, 382-385`).
    CategoryEps(usize),
}

const MAX_INCLUDE_LEVEL: usize = 20;

const SUPPORTED_PROFILE_SCALARS: &[&str] = &[
    "zone",
    "k",
    "mass",
    "log_mass",
    "logM",
    "mass_grams",
    "mmid",
    "dm",
    "dm_bar",
    "m_grav",
    "m_grav_div_m_baryonic",
    "mass_correction_factor",
    "q",
    "log_q",
    "dq",
    "log_dq",
    "logdq",
    "dq_ratio",
    "xm",
    "logxm",
    "xq",
    "logxq",
    "radius",
    "radius_cm",
    "radius_km",
    "rmid",
    "logR_cm",
    "logR",
    "r_div_R",
    "dr",
    "log_dr",
    "dlogR",
    "xr",
    "xr_cm",
    "xr_div_R",
    "temperature",
    "logT",
    "logT_face",
    "logT_bb",
    "density",
    "rho",
    "logRho",
    "pgas",
    "logPgas",
    "prad",
    "pressure",
    "logP",
    "pgas_div_ptotal",
    "pgas_div_p",
    "prad_div_pgas",
    "energy",
    "logE",
    "entropy",
    "logS",
    "grada",
    "dE_dRho",
    "cv",
    "cp",
    "chiRho",
    "chiT",
    "gamma1",
    "gamma3",
    "eta",
    "gam",
    "mu",
    "abar",
    "zbar",
    "z2bar",
    "ye",
    "free_e",
    "logfree_e",
    "csound",
    "csound_face",
    "cs_at_cell_bdy",
    "log_csound",
    "dr_div_cs",
    "log_dr_div_cs",
    "dt_cs_div_dr",
    "log_dt_cs_div_dr",
    "x",
    "log_x",
    "x_mass_fraction_H",
    "y",
    "log_y",
    "y_mass_fraction_He",
    "z",
    "log_z",
    "z_mass_fraction_metals",
    "luminosity",
    "logL",
    "lum_erg_s",
    "log_abs_lum_erg_s",
    "eps_nuc",
    "log_abs_eps_nuc",
    "eps_nuc_neu_total",
    "non_nuc_neu",
    "nonnucneu_plas",
    "nonnucneu_brem",
    "nonnucneu_phot",
    "nonnucneu_pair",
    "nonnucneu_reco",
    "eps_grav",
    "dm_eps_grav",
    "signed_log_eps_grav",
    "eps_mdot",
    "ergs_mdot",
    "ergs_error",
    "eps_grav_plus_eps_mdot",
    "ergs_eps_grav_plus_eps_mdot",
    "extra_heat",
    "net_nuclear_energy",
    "net_energy",
    "signed_log_power",
    "opacity",
    "log_opacity",
    "log_kap",
    "kap_frac_lowT",
    "kap_frac_highT",
    "kap_frac_Type2",
    "kap_frac_Compton",
    "eos_frac_OPAL_SCVH",
    "eos_frac_HELM",
    "eos_frac_Skye",
    "eos_frac_PC",
    "eos_frac_FreeEOS",
    "eos_frac_CMS",
    "eos_frac_ideal",
    "tau",
    "logtau",
    "xtau",
    "xlogtau",
    "logtau_sub_xlogtau",
    "gradT",
    "gradr",
    "gradL",
    "diff_grads",
    "log_diff_grads",
    "gradT_sub_grada",
    "grada_sub_gradT",
    "gradr_sub_grada",
    "gradT_div_grada",
    "scale_height",
    "pressure_scale_height",
    "pressure_scale_height_cm",
    "mlt_mixing_length",
    "mlt_mixing_type",
    "mixing_type",
    "mix_type",
    "conv_vel",
    "log_conv_vel",
    "conv_vel_div_csound",
    "log_D_mix",
    "log_mlt_D_mix",
    "log_mlt_Gamma",
    "log_sig_mix",
    "log_D_conv",
    "log_D_semi",
    "log_D_ovr",
    "log_D_thrm",
    "log_D_minimum",
    "brunt_B",
    "brunt_A",
    "brunt_N2",
    "brunt_N2_composition_term",
    "brunt_N2_structure_term",
    "brunt_N2_dimensionless",
    "brunt_N_dimensionless",
    "brunt_N",
    "brunt_frequency",
    "log_brunt_nu",
    "sign_brunt_N2",
    "lamb_S",
    "lamb_S2",
    "log_lamb_Sl1",
    "log_lamb_Sl2",
    "log_lamb_Sl3",
    "log_lamb_Sl10",
    "grav",
    "log_g",
    "v",
    "velocity",
    "v_kms",
    "vel_km_per_s",
    "u",
    "u_face",
    "v_div_csound",
    "v_div_cs",
    "v_div_r",
    "v_div_vesc",
    "v_div_v_escape",
    "omega",
    "log_omega",
    "omega_crit",
    "omega_div_omega_crit",
    "j_rot",
    "log_j_rot",
    "i_rot",
    "v_rot",
    "fp_rot",
    "ft_rot",
    "r_equatorial",
    "r_polar",
    "r_e_div_r_p",
    "log_r_equatorial",
    "log_r_polar",
    "alpha_RTI",
    "log_alpha_RTI",
    "eta_RTI",
    "log_eta_RTI",
    "log_sig_RTI",
    "dPdr_dRhodr_info",
    "log_source_plus_alpha_RTI",
    "log_source_minus_alpha_RTI",
    "dudt_RTI",
    "dedt_RTI",
    "boost_for_eta_RTI",
    "log_boost_for_eta_RTI",
    "lambda_RTI",
    "log_lambda_RTI_div_Hrho",
    "dPdr_info",
    "dRhodr_info",
    "log_D_rayleigh_taylor",
    "RTI_du_diffusion_kick",
    "log_du_kick_div_du",
    "log_L_div_Ledd",
    "log_Ledd",
    "Frad_div_cUrad",
    "log_J_inside",
    "log_am_nu",
    "log_Lrad_div_Ledd",
    "logQ",
    "logS_per_baryon",
    "total_energy",
    "acoustic_depth",
    "log_acoustic_depth",
    "acoustic_radius",
    "log_acoustic_radius",
    "acoustic_r_div_R_phot",
    "eps_nuc_plus_nuc_neu",
    "cgrav_factor",
    "rsp_Hp_face",
    "rsp_Y_face",
    "rsp_Lc_div_L",
    "rsp_Lr_div_L",
    "rsp_Lt_div_L",
    "rsp_Et",
    "rsp_Pt",
    "rsp_Eq",
    "rsp_src_snk",
    "rsp_Uq",
    "rsp_Pvsc",
];

pub(crate) fn match_profile_scalar(tok: &str) -> Option<&'static str> {
    SUPPORTED_PROFILE_SCALARS
        .iter()
        .copied()
        .find(|c| c.eq_ignore_ascii_case(tok))
}

fn push_unique_prof(specs: &mut Vec<ProfileColumnSpec>, sp: ProfileColumnSpec) {
    if !specs.contains(&sp) {
        specs.push(sp);
    }
}

/// Parses `profile_columns.list` text recursively into deduplicated
/// [`ProfileColumnSpec`] entries (`add_profile_columns` in `star/private/profile.f90:43-258`).
pub fn parse_star_profile_columns(
    text: &str,
    base_dir: Option<&Path>,
) -> Result<Vec<ProfileColumnSpec>, StarError> {
    let mut specs = Vec::new();
    parse_profile_columns_inner(text, base_dir, 1, &mut specs)?;
    if specs.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "profile_columns.list produced zero active columns",
        )));
    }
    Ok(specs)
}

fn parse_profile_columns_inner(
    text: &str,
    base_dir: Option<&Path>,
    level: usize,
    specs: &mut Vec<ProfileColumnSpec>,
) -> Result<(), StarError> {
    if level > MAX_INCLUDE_LEVEL {
        return Err(StarError::InvalidInput(format!(
            "profile_columns.list exceeded max include depth ({MAX_INCLUDE_LEVEL})"
        )));
    }
    let cat = NuclideCatalog::builtin_ref();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let (code, _) = strip_fortran_comment(raw_line);
        if code.is_empty() {
            continue;
        }
        if let Some(rest) = code.strip_prefix("include") {
            if rest.is_empty()
                || rest.starts_with(char::is_whitespace)
                || rest.starts_with(['\'', '"'])
            {
                let Some(inc_target) = parse_quoted_include_arg(rest) else {
                    return Err(StarError::InvalidInput(format!(
                        "profile_columns.list line {line_no}: malformed include directive {code:?}"
                    )));
                };
                if inc_target.trim().is_empty() {
                    parse_profile_columns_inner(
                        DEFAULT_STAR_PROFILE_COLUMNS_TEXT,
                        base_dir,
                        level + 1,
                        specs,
                    )?;
                } else {
                    let inc_path = match base_dir {
                        Some(d) => d.join(inc_target.trim()),
                        None => PathBuf::from(inc_target.trim()),
                    };
                    let inc_text =
                        fs::read_to_string(&inc_path).map_err(|e| {
                            StarError::IoError(format!(
                            "failed to read included profile columns {}: {e}",
                            inc_path.display()
                        ))
                        })?;
                    parse_profile_columns_inner(
                        &inc_text,
                        inc_path.parent().or(base_dir),
                        level + 1,
                        specs,
                    )?;
                }
                continue;
            }
        }

        let parts: Vec<&str> = code.split_whitespace().collect();
        if parts.len() == 1 {
            let tok = parts[0];
            let low = tok.to_ascii_lowercase();
            match low.as_str() {
                "add_abundances" => {
                    push_unique_prof(specs, ProfileColumnSpec::AddAbundances);
                    continue;
                }
                "add_log_abundances" => {
                    push_unique_prof(
                        specs,
                        ProfileColumnSpec::AddLogAbundances,
                    );
                    continue;
                }
                "add_reaction_categories" => {
                    for cid in 1..=NUM_CATEGORIES {
                        push_unique_prof(
                            specs,
                            ProfileColumnSpec::CategoryEps(cid),
                        );
                    }
                    continue;
                }
                _ => {}
            }
            if let Some(canon) = match_profile_scalar(tok) {
                push_unique_prof(specs, ProfileColumnSpec::Scalar(canon));
                continue;
            }
            if let Some(cid) = cat.get_nuclide_index(&low) {
                let canon = cat
                    .get_by_id(cid)
                    .map_or_else(|| low.clone(), |n| n.name.clone());
                push_unique_prof(specs, ProfileColumnSpec::Nuclide(cid, canon));
                continue;
            }
            let rc = category_id(&low);
            if rc > 0 {
                push_unique_prof(specs, ProfileColumnSpec::CategoryEps(rc));
                continue;
            }
            return Err(StarError::InvalidInput(format!(
                "profile_columns.list line {line_no}: unsupported or unknown profile column {tok:?}"
            )));
        }

        if parts.len() == 2 && parts[0].eq_ignore_ascii_case("log") {
            let iso_str = parts[1].trim();
            let Some(cid) = cat.get_nuclide_index(iso_str) else {
                return Err(StarError::InvalidInput(format!(
                    "profile_columns.list line {line_no}: unknown nuclide {iso_str:?} after 'log'"
                )));
            };
            let canon = cat.get_by_id(cid).map_or_else(
                || iso_str.to_ascii_lowercase(),
                |n| n.name.clone(),
            );
            push_unique_prof(specs, ProfileColumnSpec::LogNuclide(cid, canon));
            continue;
        }

        return Err(StarError::InvalidInput(format!(
            "profile_columns.list line {line_no}: unsupported profile directive {code:?}"
        )));
    }
    Ok(())
}

/// Resolves `profile_columns_file` for `model` relative to `case_dir`
/// (`set_profile_columns` in `star/private/profile.f90:261-294`).
pub fn resolve_star_profile_columns(
    model: &StarModel,
    case_dir: Option<&Path>,
) -> Result<Vec<ProfileColumnSpec>, StarError> {
    let requested = model.job.profile_columns_file.trim();
    if !requested.is_empty() {
        let p = match case_dir {
            Some(d) => d.join(requested),
            None => PathBuf::from(requested),
        };
        let text = fs::read_to_string(&p).map_err(|e| {
            StarError::IoError(format!(
                "failed to open profile_columns_file {}: {e}",
                p.display()
            ))
        })?;
        return parse_star_profile_columns(&text, p.parent().or(case_dir));
    }
    if let Some(d) = case_dir {
        let local = d.join("profile_columns.list");
        if local.is_file() {
            let text = fs::read_to_string(&local).map_err(|e| {
                StarError::IoError(format!(
                    "failed to open {}: {e}",
                    local.display()
                ))
            })?;
            return parse_star_profile_columns(&text, Some(d));
        }
    }
    if let Some(mesa_dir) = crate::controls::star_job::resolve_star_mesa_dir(
        &model.job.mesa_dir,
        case_dir,
    ) {
        let default_list = mesa_dir
            .join("star")
            .join("defaults")
            .join("profile_columns.list");
        let text = fs::read_to_string(&default_list).map_err(|e| {
            StarError::IoError(format!(
                "failed to open profile_columns.list {}: {e}",
                default_list.display()
            ))
        })?;
        return parse_star_profile_columns(&text, default_list.parent());
    }
    parse_star_profile_columns(DEFAULT_STAR_PROFILE_COLUMNS_TEXT, case_dir)
}

/// Returns the default 12 [`ProfileColumnSpec`] items of MESA `26.4.1`.
#[must_use]
pub fn default_star_profile_specs() -> Vec<ProfileColumnSpec> {
    parse_star_profile_columns(DEFAULT_STAR_PROFILE_COLUMNS_TEXT, None)
        .expect("embedded default star profile_columns.list is valid")
}
