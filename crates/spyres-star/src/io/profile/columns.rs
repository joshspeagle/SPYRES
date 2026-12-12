// SPDX-License-Identifier: GPL-3.0-or-later
//! `LOGS/profileN.data` column schema and `profile_columns.list` parser
//! (`star/defaults/profile_columns.list` and `star/private/profile.f90`).

use std::path::Path;
use std::sync::{Arc, OnceLock};

use spyres_chem::{category_id, NuclideCatalog, NUM_CATEGORIES};
use spyres_net::types::NetGeneralInfo;
use spyres_utils::{Token, Tokenizer};

use crate::controls::StarError;
use crate::io::columns_list::{ColumnsListFiles, LIST_STRLEN, MAX_LIST_LEVEL};
use crate::io::star_profile_def::{
    do_get_profile_id, profile_column_names_init, ProfileColumnRegistry,
};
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

/// Maximum `extra <N>` slot supported by `do1_profile_spec`
/// (`max_num_profile_extras = 100` in `star_data/public/star_data_def.inc:367`).
pub const MAX_NUM_PROFILE_EXTRAS: usize = 100;

/// Nuclide-indexed profile column family resolved by `do1_profile_spec::do1_nuclide`
/// (`star/private/profile_getval.f90:98-129, 181-195`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NuclideProfileProp {
    /// Abundance change over the step `xa - xa_start` (`xadot`, `star/private/profile_getval.f90:98, 366-369`).
    Xadot,
    /// Start-of-step abundance `xa_start` (`xaprev`, `star/private/profile_getval.f90:101, 362-365`).
    Xaprev,
    /// Average ionization state via `eval_typical_charge` (`ionization`, `star/private/profile_getval.f90:104, 356-361`).
    Ionization,
    /// Element-diffusion typical ionic charge `typical_charge` (`star/private/profile_getval.f90:107, 352-355`).
    TypicalCharge,
    /// Element-diffusion drift velocity `edv` (`star/private/profile_getval.f90:110, 348-351`).
    Edv,
    /// Extra element-diffusion multiplier (`extra_diffusion_factor`, `star/private/profile_getval.f90:113, 344-347`).
    ExtraDiffusionFactor,
    /// Radiative levitation velocity `v_rad` (`star/private/profile_getval.f90:116, 340-343`).
    VRad,
    /// $\log_{10} g_{\mathrm{rad}}$ (`log_g_rad`, `star/private/profile_getval.f90:119, 336-339`).
    LogGRad,
    /// Electron-normalized $\log_{10}$ concentration (`log_concentration`, `star/private/profile_getval.f90:122, 332-335`).
    LogConcentration,
    /// Element-diffusion abundance delta `diffusion_dX` (`star/private/profile_getval.f90:125, 328-331`).
    DiffusionDx,
    /// Self-diffusion coefficient `diffusion_D_self` (`diffusion_D`, `star/private/profile_getval.f90:128, 324-327`).
    DiffusionD,
}

impl NuclideProfileProp {
    /// Parses the `profile_columns.list` prefix keyword case-insensitively
    /// (`star/private/profile_getval.f90:98-129`).
    #[must_use]
    pub fn from_keyword(tok: &str) -> Option<Self> {
        match tok.to_ascii_lowercase().as_str() {
            "xadot" => Some(Self::Xadot),
            "xaprev" => Some(Self::Xaprev),
            "ionization" => Some(Self::Ionization),
            "typical_charge" => Some(Self::TypicalCharge),
            "edv" => Some(Self::Edv),
            "extra_diffusion_factor" => Some(Self::ExtraDiffusionFactor),
            "v_rad" => Some(Self::VRad),
            "log_g_rad" => Some(Self::LogGRad),
            "log_concentration" => Some(Self::LogConcentration),
            "diffusion_dx" => Some(Self::DiffusionDx),
            "diffusion_d" => Some(Self::DiffusionD),
            _ => None,
        }
    }

    /// Output header prefix used in `do_profile_info::do_col`
    /// (`star/private/profile.f90:834-867`).
    #[must_use]
    pub const fn header_prefix(self) -> &'static str {
        match self {
            Self::Xadot => "xadot_",
            Self::Xaprev => "xaprev_",
            Self::Ionization => "ionization_",
            Self::TypicalCharge => "typical_charge_",
            Self::Edv => "edv_",
            Self::ExtraDiffusionFactor => "extra_diffusion_factor_",
            Self::VRad => "v_rad_",
            Self::LogGRad => "log_g_rad_",
            Self::LogConcentration => "log_concentration_",
            Self::DiffusionDx => "diffusion_dX_",
            Self::DiffusionD => "diffusion_D_",
        }
    }
}

/// Per-reaction profile rate family (`do1_profile_spec::do1_rate` and
/// `add_profile_columns`, `star/private/profile_getval.f90:134-145` and `star/private/profile.f90:136-158`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RateProfileKind {
    /// Unscreened reaction rate $\times\,\mathrm{d}m$ (`raw_rate` / `add_raw_rates`).
    Raw,
    /// Screened reaction rate $\times\,\mathrm{d}m$ (`screened_rate` / `add_screened_rates`).
    Screened,
    /// Reaction nuclear energy release rate $\times\,\mathrm{d}m$ (`eps_nuc_rate` / `add_eps_nuc_rates`).
    EpsNuc,
    /// Reaction neutrino loss rate $\times\,\mathrm{d}m$ (`eps_neu_rate` / `add_eps_neu_rates`).
    EpsNeu,
}

impl RateProfileKind {
    /// Parses a single-reaction rate prefix (`raw_rate`, `screened_rate`,
    /// `eps_nuc_rate`, `eps_neu_rate`, `star/private/profile_getval.f90:134-145`).
    #[must_use]
    pub fn from_prefix(tok: &str) -> Option<Self> {
        match tok.to_ascii_lowercase().as_str() {
            "raw_rate" => Some(Self::Raw),
            "screened_rate" => Some(Self::Screened),
            "eps_nuc_rate" => Some(Self::EpsNuc),
            "eps_neu_rate" => Some(Self::EpsNeu),
            _ => None,
        }
    }

    /// Parses an `add_*_rates` bulk directive (`star/private/profile.f90:136-158`).
    #[must_use]
    pub fn from_add_keyword(tok: &str) -> Option<Self> {
        match tok.to_ascii_lowercase().as_str() {
            "add_raw_rates" => Some(Self::Raw),
            "add_screened_rates" => Some(Self::Screened),
            "add_eps_nuc_rates" => Some(Self::EpsNuc),
            "add_eps_neu_rates" => Some(Self::EpsNeu),
            _ => None,
        }
    }

    /// Output header prefix in `do_profile_info::do_col`
    /// (`star/private/profile.f90:818-833`).
    #[must_use]
    pub const fn header_prefix(self) -> &'static str {
        match self {
            Self::Raw => "raw_rate_",
            Self::Screened => "screened_rate_",
            Self::EpsNuc => "eps_nuc_rate_",
            Self::EpsNeu => "eps_neu_rate_",
        }
    }
}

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
    /// Nuclide-indexed profile property (`<prop> <iso>`, `star/private/profile_getval.f90:98-129, 324-369`).
    NuclideProp(NuclideProfileProp, usize, String),
    /// Single-reaction profile rate (`<kind> <reaction>`, `star/private/profile_getval.f90:134-145, 312-323`).
    RateProp(RateProfileKind, String),
    /// All active reactions in `net` for `<kind>` (`add_*_rates`, `star/private/profile.f90:136-158`).
    AddRates(RateProfileKind),
    /// Indexed `profile_extra` slot (`extra <1..=100>`, `star/private/profile_getval.f90:146-157, 308-310`).
    Extra(usize),
}

const SUPPORTED_PROFILE_SCALARS: &[&str] = &[
    "zone",
    "k",
    "luminosity",
    "logL",
    "L",
    "log_Lrad_div_L",
    "lum_plus_lum_adv",
    "lum_adv",
    "lum_rad",
    "lum_conv",
    "lum_conv_MLT",
    "lum_conv_div_lum_Edd",
    "lum_rad_div_L_Edd",
    "lum_rad_div_L",
    "lum_conv_div_L",
    "lum_conv_div_lum_rad",
    "log_Lrad",
    "log_Lconv",
    "log_Lconv_div_L",
    "lum_erg_s",
    "log_abs_lum_erg_s",
    "r_div_g",
    "g_div_r",
    "eps_nuc_minus_non_nuc_neu",
    "eps_nuc_plus_nuc_neu",
    "signed_log_power",
    "net_nuclear_energy",
    "net_energy",
    "eps_nuc",
    "log_abs_eps_nuc",
    "signed_log_eps_grav",
    "eps_grav",
    "dm_eps_grav",
    "log_abs_eps_grav_dm_div_L",
    "eps_grav_plus_eps_mdot",
    "ergs_eps_grav_plus_eps_mdot",
    "eps_mdot",
    "ergs_mdot",
    "ergs_error",
    "lum_div_Ledd",
    "log_L_div_Ledd",
    "log_Ledd",
    "velocity",
    "v",
    "vel_km_per_s",
    "v_kms",
    "u",
    "u_face",
    "log_abs_v",
    "v_div_csound",
    "v_div_cs",
    "gradT_excess_effect",
    "superad_reduction_factor",
    "radius_km",
    "radius_cm",
    "radius",
    "rmid",
    "logR_cm",
    "logR",
    "psi_roche",
    "log_q",
    "q",
    "dq",
    "log_dq",
    "logdq",
    "dq_ratio",
    "logtau_sub_xlogtau",
    "xlogtau",
    "logtau",
    "tau",
    "xtau",
    "gradT",
    "gradr",
    "gradL",
    "gradT_sub_grada",
    "grada_sub_gradT",
    "gradT_div_grada",
    "gradr_sub_grada",
    "prad_div_pgas_div_L_div_Ledd",
    "m_div_r",
    "dmbar_m_div_r",
    "log_dmbar_m_div_r",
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
    "xr",
    "xr_cm",
    "xr_div_R",
    "log_xr",
    "log_xr_cm",
    "log_xr_div_R",
    "xm",
    "logxm",
    "xq",
    "logxq",
    "r_div_R",
    "log_radial_depth",
    "log_column_depth",
    "dRstar_div_dr",
    "dr_div_R",
    "log_dr_div_R",
    "dr",
    "log_dr",
    "dr_div_rmid",
    "log_dr_div_rmid",
    "dlogR",
    "cell_internal_energy_fraction_start",
    "cell_internal_energy_fraction",
    "log_rel_E_err",
    "ergs_error_integral",
    "ergs_rel_error_integral",
    "t_rad",
    "log_t_rad",
    "dr_div_cs",
    "log_dr_div_cs",
    "dr_div_cs_yr",
    "log_dr_div_cs_yr",
    "cell_collapse_time",
    "log_cell_collapse_time",
    "dt_cs_div_dr",
    "log_dt_cs_div_dr",
    "acoustic_depth",
    "log_acoustic_depth",
    "acoustic_radius",
    "log_acoustic_radius",
    "acoustic_r_div_R_phot",
    "compression_gradient",
    "tau_eff",
    "tau_eff_div_tau",
    "opacity",
    "log_opacity",
    "log_kap",
    "extra_opacity_factor",
    "log_kap_times_factor",
    "kap_frac_op_mono",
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
    "temperature",
    "logT",
    "logT_face",
    "logT_bb",
    "logT_face_div_logT_bb",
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
    "logS_per_baryon",
    "thermal_time_to_surface",
    "log_thermal_time_to_surface",
    "log_CpT",
    "log_CpT_absMdot_div_L",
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
    "logQ",
    "log_rho_times_r3",
    "rho_times_r3",
    "v_times_t_div_r",
    "csound",
    "csound_face",
    "cs_at_cell_bdy",
    "log_csound",
    "v_div_r",
    "v_div_vesc",
    "v_div_v_escape",
    "log_v_escape",
    "log_c_div_tau",
    "scale_height",
    "pressure_scale_height",
    "pressure_scale_height_cm",
    "grav",
    "log_g",
    "cgrav_factor",
    "omega",
    "log_omega",
    "omega_div_omega_crit",
    "omega_crit",
    "j_rot",
    "log_j_rot",
    "i_rot",
    "v_rot",
    "log_J_inside",
    "log_J_div_M53",
    "shear",
    "log_abs_shear",
    "log_abs_dlnR_domega",
    "fp_rot",
    "ft_rot",
    "ft_rot_div_fp_rot",
    "w_div_w_crit_roche",
    "w_div_w_crit_roche2",
    "log_am_nu",
    "log_am_nu_rot",
    "log_am_nu_non_rot",
    "r_equatorial",
    "log_r_equatorial",
    "r_polar",
    "log_r_polar",
    "r_e_div_r_p",
    "eps_phase_separation",
    "eps_WD_sedimentation",
    "log_eps_WD_sedimentation",
    "eps_diffusion",
    "log_eps_diffusion",
    "log_e_field",
    "e_field",
    "log_g_field_element_diffusion",
    "g_field_element_diffusion",
    "log_eE_div_mg_element_diffusion",
    "eE_div_mg_element_diffusion",
    "am_log_sig",
    "am_log_sig_omega",
    "am_log_sig_j",
    "am_log_nu_omega",
    "am_log_nu_j",
    "am_log_nu_rot",
    "am_log_nu_non_rot",
    "am_domega_dlnR",
    "richardson_number",
    "am_log_D_visc",
    "am_log_D_DSI",
    "am_log_D_SH",
    "am_log_D_SSI",
    "am_log_D_ES",
    "am_log_D_GSF",
    "am_log_D_ST",
    "am_log_nu_ST",
    "dynamo_log_B_r",
    "dynamo_log_B_phi",
    "grada_face",
    "gradr_div_grada",
    "QQ",
    "eos_phase",
    "latent_ddlnT",
    "latent_ddlnRho",
    "chiRho_for_partials",
    "chiT_for_partials",
    "rel_diff_chiRho_for_partials",
    "rel_diff_chiT_for_partials",
    "dkap_dlnrho_face",
    "dkap_dlnT_face",
    "eps_nuc_start",
    "signed_log_eps_nuc",
    "d_epsnuc_dlnd",
    "d_epsnuc_dlnT",
    "d_lnepsnuc_dlnd",
    "d_lnepsnuc_dlnT",
    "deps_dlnd_face",
    "deps_dlnT_face",
    "non_nuc_neu",
    "nonnucneu_plas",
    "nonnucneu_brem",
    "nonnucneu_phot",
    "nonnucneu_pair",
    "nonnucneu_reco",
    "eps_nuc_neu_total",
    "log_irradiation_heat",
    "extra_heat",
    "extra_L",
    "log_extra_L",
    "extra_jdot",
    "extra_omegadot",
    "extra_grav",
    "alpha_mlt",
    "div_v",
    "d_v_div_r_dm",
    "d_v_div_r_dr",
    "dvdt_grav",
    "grav_eff",
    "dvdt_dPdm",
    "du",
    "P_face",
    "log_P_face",
    "dlnP_dlnR",
    "dlnRho_dlnR",
    "gradP_div_rho",
    "dPdr_div_grav",
    "log_abs_eps_grav_dm_div_L",
    "eps_grav_composition_term",
    "log_xm_div_delta_m",
    "xm_div_delta_m",
    "env_eps_grav",
    "log_conv_L_div_L",
    "conv_L_div_L",
    "mlt_Zeta",
    "mlt_Gamma",
    "log_mlt_Gamma",
    "mlt_Pturb",
    "gradT_sub_a",
    "diff_grads",
    "log_diff_grads",
    "gradT_rel_err",
    "gradr_sub_gradT",
    "gradT_sub_gradr",
    "gradT_div_gradr",
    "log_gradT_div_gradr",
    "log_mlt_vc",
    "conv_vel_div_mlt_vc",
    "mlt_vc",
    "mlt_D",
    "mlt_gradT",
    "mlt_Y_face",
    "mlt_log_abs_Y",
    "tdc_num_iters",
    "dvc_dt_TDC_div_g",
    "mlt_mixing_length",
    "mlt_mixing_type",
    "mixing_type",
    "mix_type",
    "delta_r",
    "delta_L",
    "delta_cell_vol",
    "delta_entropy",
    "delta_T",
    "delta_rho",
    "delta_eps_nuc",
    "delta_mu",
    "log_D_mix",
    "log_mlt_D_mix",
    "log_sig_mix",
    "log_D_conv",
    "log_D_leftover",
    "log_D_semi",
    "log_D_ovr",
    "log_D_anon",
    "log_D_thrm",
    "log_D_minimum",
    "log_D_mix_non_rotation",
    "log_D_mix_rotation",
    "log_D_omega",
    "alpha_RTI",
    "log_alpha_RTI",
    "eta_RTI",
    "log_eta_RTI",
    "source_plus_alpha_RTI",
    "log_source_plus_alpha_RTI",
    "source_minus_alpha_RTI",
    "log_source_minus_alpha_RTI",
    "log_source_RTI",
    "dudt_RTI",
    "dedt_RTI",
    "etamid_RTI",
    "log_etamid_RTI",
    "sig_RTI",
    "log_sig_RTI",
    "sigmid_RTI",
    "log_sigmid_RTI",
    "log_sig_raw_mix",
    "burn_avg_epsnuc",
    "log_burn_avg_epsnuc",
    "burn_num_iters",
    "boost_for_eta_RTI",
    "log_boost_for_eta_RTI",
    "lambda_RTI",
    "log_lambda_RTI_div_Hrho",
    "dPdr_info",
    "dRhodr_info",
    "dPdr_dRhodr_info",
    "log_D_rayleigh_taylor",
    "RTI_du_diffusion_kick",
    "log_du_kick_div_du",
    "conv_vel",
    "log_conv_vel",
    "conv_vel_div_csound",
    "conv_vel_div_L_vel",
    "dt_times_conv_vel_div_mixing_length",
    "log_dt_times_conv_vel_div_mixing_length",
    "log_cp_T_div_t_sound",
    "log_t_thermal",
    "log_t_sound",
    "log_L_div_Ledd",
    "log_Lrad_div_Ledd",
    "Frad_div_cUrad",
    "x",
    "y",
    "z",
    "log_x",
    "log_y",
    "log_z",
    "x_mass_fraction_H",
    "y_mass_fraction_He",
    "z_mass_fraction_metals",
    "cno_div_z",
    "dE",
    "dv",
    "dr_ratio",
    "dt_dv_div_dr",
    "dlog_h1_dlogP",
    "dlog_he3_dlogP",
    "dlog_he4_dlogP",
    "dlog_c12_dlogP",
    "dlog_c13_dlogP",
    "dlog_n14_dlogP",
    "dlog_o16_dlogP",
    "dlog_ne20_dlogP",
    "dlog_mg24_dlogP",
    "dlog_si28_dlogP",
    "dlog_pp_dlogP",
    "dlog_cno_dlogP",
    "dlog_3alf_dlogP",
    "dlog_burn_c_dlogP",
    "dlog_burn_n_dlogP",
    "dlog_burn_o_dlogP",
    "dlog_burn_ne_dlogP",
    "dlog_burn_na_dlogP",
    "dlog_burn_mg_dlogP",
    "dlog_cc_dlogP",
    "dlog_co_dlogP",
    "dlog_oo_dlogP",
    "dlog_burn_si_dlogP",
    "dlog_burn_s_dlogP",
    "dlog_burn_ar_dlogP",
    "dlog_burn_ca_dlogP",
    "dlog_burn_ti_dlogP",
    "dlog_burn_cr_dlogP",
    "dlog_burn_fe_dlogP",
    "dlog_pnhe4_dlogP",
    "dlog_photo_dlogP",
    "dlog_other_dlogP",
    "total_energy",
    "total_energy_sign",
    "dwork_dm",
    "Ptrb",
    "log_Ptrb",
    "w",
    "log_w",
    "etrb",
    "log_etrb",
    "Pvsc",
    "Hp_face",
    "Y_face",
    "PII_face",
    "Chi",
    "COUPL",
    "SOURCE",
    "DAMP",
    "DAMPR",
    "Eq",
    "Uq",
    "Lr",
    "Lr_div_L",
    "Lc",
    "Lc_div_L",
    "Lt",
    "Lt_div_L",
    "rsp_logEt",
    "rsp_Et",
    "rsp_Pt",
    "rsp_erad",
    "rsp_log_erad",
    "rsp_Lr",
    "rsp_Lr_div_L",
    "rsp_Lc",
    "rsp_Lc_div_L",
    "rsp_Lt",
    "rsp_Lt_div_L",
    "rsp_src",
    "rsp_sink",
    "rsp_damp",
    "rsp_dampR",
    "rsp_Eq",
    "rsp_Chi",
    "rsp_src_snk",
    "rsp_heat_exchange_timescale",
    "rsp_log_dt_div_heat_exchange_timescale",
    "rsp_log_heat_exchange_timescale",
    "rsp_Hp_face",
    "rsp_Y_face",
    "rsp_Uq",
    "rsp_Pvsc",
    "rsp_gradT",
    "d_u_div_rmid",
    "d_u_div_rmid_start",
    "cell_specific_IE",
    "cell_ie_div_star_ie",
    "log_cell_specific_IE",
    "log_cell_ie_div_star_ie",
    "cell_specific_PE",
    "cell_specific_KE",
    "cell_IE_div_IE_plus_KE",
    "cell_KE_div_IE_plus_KE",
    "log_L_div_CpTMdot",
    "log_mdot_cs",
    "log_mdot_v",
    "grad_density",
    "grad_temperature",
    "grada_sub_gradr",
    "gradL_sub_gradr",
    "sch_stable",
    "ledoux_stable",
    "dominant_isoA_for_thermohaline",
    "dominant_isoZ_for_thermohaline",
    "gradL_composition_term",
    "brunt_B",
    "log_brunt_B",
    "log_brunt_nonB",
    "brunt_nonB",
    "log_brunt_N2_structure_term",
    "log_brunt_N2_composition_term",
    "brunt_A",
    "brunt_A_div_x2",
    "brunt_N2",
    "brunt_N2_structure_term",
    "brunt_N2_composition_term",
    "log_brunt_N2_dimensionless",
    "brunt_N2_dimensionless",
    "brunt_N_dimensionless",
    "brunt_N",
    "brunt_frequency",
    "brunt_nu",
    "log_brunt_N",
    "log_brunt_N2",
    "log_brunt_nu",
    "sign_brunt_N2",
    "lamb_Sl1",
    "lamb_Sl2",
    "lamb_Sl3",
    "lamb_Sl10",
    "log_lamb_Sl1",
    "log_lamb_Sl2",
    "log_lamb_Sl3",
    "log_lamb_Sl10",
    "lamb_S",
    "lamb_S2",
    "brunt_N_div_r_integral",
    "brunt_N2_sub_omega2",
    "sl2_sub_omega2",
    "k_r_integral",
    "logR_kap",
    "logW",
    "logV",
    "dlnX_dr",
    "dlnY_dr",
    "dlnRho_dr",
    "log_zFe",
    "zFe",
    "max_abs_xa_corr",
    "log_dt_div_tau_conv",
    "dt_div_tau_conv",
    "tau_conv",
    "tau_qhse",
    "tau_epsnuc",
    "tau_cool",
    "lum_rad_div_L_Edd_sub_fourPrad_div_PchiT",
    "flux_limit_R",
    "flux_limit_lambda",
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

/// Where the net of rate items comes from.
enum RateNet<'a> {
    /// A given net; `None` rejects rate items.
    Given(Option<&'a NetGeneralInfo>),
    /// The net of the model, loaded at the first rate item.
    Model(&'a StarModel, Option<Arc<NetGeneralInfo>>),
}

impl RateNet<'_> {
    fn get(&mut self) -> Result<&NetGeneralInfo, StarError> {
        match self {
            Self::Given(Some(g)) => Ok(g),
            Self::Given(None) => Err(StarError::InvalidInput(String::from(
                "profile_columns.list: a rate item needs the net \
                 (star/private/profile_getval.f90:83-84)",
            ))),
            Self::Model(model, cached) => {
                if cached.is_none() {
                    *cached =
                        Some(crate::micro::micro::resolve_model_net(model)?);
                }
                Ok(cached.as_deref().expect("net loaded above"))
            }
        }
    }
}

/// Parses the text of a level-1 `profile_columns.list` into deduplicated
/// [`ProfileColumnSpec`] entries (`add_profile_columns` in
/// `star/private/profile.f90:43-258`). `base_dir` is the run directory:
/// included files are opened relative to it. Rate items are rejected
/// because no net is given; use [`parse_star_profile_columns_with_net`].
///
/// # Errors
/// See [`parse_star_profile_columns_with_net`].
pub fn parse_star_profile_columns(
    text: &str,
    base_dir: Option<&Path>,
) -> Result<Vec<ProfileColumnSpec>, StarError> {
    parse_star_profile_columns_with_net(text, base_dir, None)
}

/// Parses the text of a level-1 `profile_columns.list` with rate names
/// checked against `net` (`add_profile_columns` and `do1_profile_spec`,
/// `star/private/profile.f90:43-258` and
/// `star/private/profile_getval.f90:65-216`). An `include ''` reads the
/// MESA default list shipped with `26.4.1`. An empty list is not an error:
/// `do_profile_info` then writes nothing (`star/private/profile.f90:411-414`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for every item upstream rejects (a
/// token that is not a name, an `include` without a quoted file name,
/// unknown names, bad nuclide or rate names, a bad `extra` number, a rate
/// item without `net`, nesting past 20 levels) and [`StarError::IoError`]
/// when an included file cannot be opened.
pub fn parse_star_profile_columns_with_net(
    text: &str,
    base_dir: Option<&Path>,
    net: Option<&NetGeneralInfo>,
) -> Result<Vec<ProfileColumnSpec>, StarError> {
    let files = ColumnsListFiles::with_mesa_dir(
        None,
        base_dir,
        "profile_columns.list",
        DEFAULT_STAR_PROFILE_COLUMNS_TEXT,
    );
    let mut specs = Vec::new();
    add_profile_columns_text(
        text,
        &files,
        1,
        &mut RateNet::Given(net),
        &mut specs,
    )?;
    Ok(specs)
}

/// `add_profile_columns` (`star/private/profile.f90:43-258`) for the file
/// `filename` at nesting `level`.
fn add_profile_columns(
    files: &ColumnsListFiles<'_>,
    level: usize,
    filename: &str,
    net: &mut RateNet<'_>,
    specs: &mut Vec<ProfileColumnSpec>,
) -> Result<(), StarError> {
    if level > MAX_LIST_LEVEL {
        return Err(StarError::InvalidInput(format!(
            "too many levels of nesting for log column files {level} \
             (star/private/profile.f90:66-70)"
        )));
    }
    let text = files.open(level, filename)?;
    add_profile_columns_text(&text, files, level, net, specs)
}

/// The token loop of `add_profile_columns`
/// (`star/private/profile.f90:106-195`).
fn add_profile_columns_text(
    text: &str,
    files: &ColumnsListFiles<'_>,
    level: usize,
    net: &mut RateNet<'_>,
    specs: &mut Vec<ProfileColumnSpec>,
) -> Result<(), StarError> {
    let mut tz = Tokenizer::with_lengths(text, LIST_STRLEN, LIST_STRLEN);
    loop {
        let string = match tz.next_token() {
            Token::Eof => return Ok(()),
            Token::Name(s) => s,
            other => {
                return Err(StarError::InvalidInput(format!(
                    "profile_columns.list: expected a name, found {other:?} \
                     (star/private/profile.f90:114-116)"
                )))
            }
        };
        let add = match string.as_str() {
            "include" => {
                let Token::String(name) = tz.next_token() else {
                    return Err(StarError::InvalidInput(String::from(
                        "profile_columns.list: include must be followed by a \
                         quoted file name (star/private/profile.f90:120-126)",
                    )));
                };
                add_profile_columns(files, level + 1, &name, net, specs)
                    .map_err(|e| {
                        StarError::InvalidInput(format!(
                            "failed for included profile columns list: {name}: {e}"
                        ))
                    })?;
                continue;
            }
            // `star/private/profile.f90:134-174`.
            "add_eps_neu_rates" => {
                ProfileColumnSpec::AddRates(RateProfileKind::EpsNeu)
            }
            "add_eps_nuc_rates" => {
                ProfileColumnSpec::AddRates(RateProfileKind::EpsNuc)
            }
            "add_screened_rates" => {
                ProfileColumnSpec::AddRates(RateProfileKind::Screened)
            }
            "add_raw_rates" => {
                ProfileColumnSpec::AddRates(RateProfileKind::Raw)
            }
            "add_abundances" => ProfileColumnSpec::AddAbundances,
            "add_log_abundances" => ProfileColumnSpec::AddLogAbundances,
            "add_reaction_categories" => {
                for k in 1..=NUM_CATEGORIES {
                    push_unique_prof(specs, ProfileColumnSpec::CategoryEps(k));
                }
                continue;
            }
            _ => do1_profile_spec_tokens(&mut tz, &string, net)?,
        };
        push_unique_prof(specs, add);
    }
}

fn profile_registry() -> &'static ProfileColumnRegistry {
    static REG: OnceLock<ProfileColumnRegistry> = OnceLock::new();
    REG.get_or_init(|| {
        profile_column_names_init()
            .expect("embedded profile column names are valid")
    })
}

/// The nuclide-indexed items of `do1_profile_spec`, matched with their
/// exact case (`select case(string)`, `star/private/profile_getval.f90:95-128`).
fn nuclide_prop_keyword(string: &str) -> Option<NuclideProfileProp> {
    match string {
        "xadot" => Some(NuclideProfileProp::Xadot),
        "xaprev" => Some(NuclideProfileProp::Xaprev),
        "ionization" => Some(NuclideProfileProp::Ionization),
        "typical_charge" => Some(NuclideProfileProp::TypicalCharge),
        "edv" => Some(NuclideProfileProp::Edv),
        "extra_diffusion_factor" => {
            Some(NuclideProfileProp::ExtraDiffusionFactor)
        }
        "v_rad" => Some(NuclideProfileProp::VRad),
        "log_g_rad" => Some(NuclideProfileProp::LogGRad),
        "log_concentration" => Some(NuclideProfileProp::LogConcentration),
        "diffusion_dX" => Some(NuclideProfileProp::DiffusionDx),
        "diffusion_D" => Some(NuclideProfileProp::DiffusionD),
        _ => None,
    }
}

/// The rate items of `do1_profile_spec` (`star/private/profile_getval.f90:134-144`).
fn rate_keyword(string: &str) -> Option<RateProfileKind> {
    match string {
        "eps_neu_rate" => Some(RateProfileKind::EpsNeu),
        "eps_nuc_rate" => Some(RateProfileKind::EpsNuc),
        "screened_rate" => Some(RateProfileKind::Screened),
        "raw_rate" => Some(RateProfileKind::Raw),
        _ => None,
    }
}

fn next_profile_name(
    tz: &mut Tokenizer<'_>,
    after: &str,
) -> Result<String, StarError> {
    match tz.next_token() {
        Token::Name(s) => Ok(s),
        other => Err(StarError::InvalidInput(format!(
            "profile_columns.list: expected a name after {after:?}, found \
             {other:?} (star/private/profile_getval.f90:148-151, 184-187)"
        ))),
    }
}

/// `chem_get_iso_id` with the exact case of `iso`.
fn nuclide_exact(iso: &str) -> Result<(usize, String), StarError> {
    let cat = NuclideCatalog::builtin_ref();
    let cid = cat.get_nuclide_index(iso).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "bad iso name: {iso} (star/private/profile_getval.f90:193)"
        ))
    })?;
    let canon = cat
        .get_by_id(cid)
        .map_or_else(|| iso.to_owned(), |n| n.name.clone());
    Ok((cid, canon))
}

/// `read(string,fmt=*) num` with `1 <= num <= max_num_profile_extras`
/// (`star/private/profile_getval.f90:152-157`).
fn extra_number(string: &str) -> Result<usize, StarError> {
    string
        .trim()
        .parse::<i64>()
        .ok()
        .filter(|&n| n > 0 && n <= MAX_NUM_PROFILE_EXTRAS as i64)
        .map(|n| n as usize)
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "failed to find valid integer for extra: {string} \
                 (star/private/profile_getval.f90:152-157)"
            ))
        })
}

/// `do1_profile_spec` (`star/private/profile_getval.f90:65-216`) for the
/// name token `string`, reading the item's argument from `tz`.
fn do1_profile_spec_tokens(
    tz: &mut Tokenizer<'_>,
    string: &str,
    net: &mut RateNet<'_>,
) -> Result<ProfileColumnSpec, StarError> {
    // Profile names, case ignored (`:86-90`).
    let reg = profile_registry();
    let id = do_get_profile_id(reg, string);
    if id > 0 {
        let canon = reg.names[id - 1];
        return match_profile_scalar(canon)
            .map(ProfileColumnSpec::Scalar)
            .ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "profile column {canon:?} has no evaluation in SPYRES"
                ))
            });
    }
    if let Some(prop) = nuclide_prop_keyword(string) {
        let iso = next_profile_name(tz, string)?;
        let (cid, canon) = nuclide_exact(&iso)?;
        return Ok(ProfileColumnSpec::NuclideProp(prop, cid, canon));
    }
    if string == "log" {
        let iso = next_profile_name(tz, string)?;
        let (cid, canon) = nuclide_exact(&iso)?;
        return Ok(ProfileColumnSpec::LogNuclide(cid, canon));
    }
    if let Some(kind) = rate_keyword(string) {
        // `do1_rate` (`:197-213`).
        let rate = next_profile_name(tz, string)?;
        let g = net.get()?;
        if g.reaction_index_by_name(&rate).is_none() {
            return Err(StarError::InvalidInput(format!(
                "bad rate name: {rate} (star/private/profile_getval.f90:203-211; \
                 a name that is no reaction reads net_reaction(0), #169)"
            )));
        }
        return Ok(ProfileColumnSpec::RateProp(kind, rate));
    }
    if string == "extra" {
        let num = next_profile_name(tz, string)?;
        return Ok(ProfileColumnSpec::Extra(extra_number(&num)?));
    }
    // `case default` (`:159-175`): a nuclide, then a reaction category, with
    // their exact case.
    let cat = NuclideCatalog::builtin_ref();
    if let Some(cid) = cat.get_nuclide_index(string) {
        let canon = cat
            .get_by_id(cid)
            .map_or_else(|| string.to_owned(), |n| n.name.clone());
        return Ok(ProfileColumnSpec::Nuclide(cid, canon));
    }
    let rc = category_id(string);
    if rc > 0 {
        return Ok(ProfileColumnSpec::CategoryEps(rc));
    }
    Err(StarError::InvalidInput(format!(
        "failed to recognize item for profile columns: {string} \
         (star/private/profile_getval.f90:170-175)"
    )))
}

/// `do1_profile_spec` on the tokens of `text` (`get_profile_id`,
/// `star/private/profile_getval.f90:219-246`): `None` when the first token
/// is not a name, otherwise the item and the number of tokens it used.
pub(crate) fn do1_profile_spec_text(
    text: &str,
    net: &NetGeneralInfo,
) -> Option<Result<(ProfileColumnSpec, usize), StarError>> {
    let mut tz = Tokenizer::with_lengths(text, LIST_STRLEN, LIST_STRLEN);
    let Token::Name(first) = tz.next_token() else {
        return None;
    };
    let spec = do1_profile_spec_tokens(
        &mut tz,
        &first,
        &mut RateNet::Given(Some(net)),
    );
    Some(spec.map(|s| {
        let used = match s {
            ProfileColumnSpec::Scalar(_)
            | ProfileColumnSpec::Nuclide(..)
            | ProfileColumnSpec::CategoryEps(_) => 1,
            _ => 2,
        };
        (s, used)
    }))
}

/// Resolves `profile_columns_file` for `model` in the run directory
/// `case_dir` (`set_profile_columns` in `star/private/profile.f90:261-294`,
/// called with `s% job% profile_columns_file` at
/// `star/job/run_star_support.f90:1935`).
///
/// # Errors
/// As [`parse_star_profile_columns_with_net`], with rate names checked
/// against the model's net.
pub fn resolve_star_profile_columns(
    model: &StarModel,
    case_dir: Option<&Path>,
) -> Result<Vec<ProfileColumnSpec>, StarError> {
    resolve_profile_columns_file(
        model,
        case_dir,
        &model.job.profile_columns_file,
    )
}

/// `set_profile_columns(id, profile_columns_file, report, ierr)`
/// (`star/private/profile.f90:261-294`) for an explicit
/// `profile_columns_file`, read in the run directory `case_dir`. The
/// `report` lines (`failed to recognize item for profile columns`) are not
/// printed; the error carries the same text.
///
/// # Errors
/// As [`parse_star_profile_columns_with_net`], with rate names checked
/// against the model's net.
pub fn resolve_profile_columns_file(
    model: &StarModel,
    case_dir: Option<&Path>,
    profile_columns_file: &str,
) -> Result<Vec<ProfileColumnSpec>, StarError> {
    let files = ColumnsListFiles::new(
        model,
        case_dir,
        "profile_columns.list",
        DEFAULT_STAR_PROFILE_COLUMNS_TEXT,
    );
    let mut specs = Vec::new();
    add_profile_columns(
        &files,
        1,
        profile_columns_file,
        &mut RateNet::Model(model, None),
        &mut specs,
    )?;
    Ok(specs)
}

/// Returns the default 12 [`ProfileColumnSpec`] items of MESA `26.4.1`.
#[must_use]
pub fn default_star_profile_specs() -> Vec<ProfileColumnSpec> {
    parse_star_profile_columns(DEFAULT_STAR_PROFILE_COLUMNS_TEXT, None)
        .expect("embedded default star profile_columns.list is valid")
}
