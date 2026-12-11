// SPDX-License-Identifier: GPL-3.0-or-later
//! `LOGS/history.data` column enum specs and supported scalar catalog
//! (`star/defaults/history_columns.list` and `star/private/history_specs.f90`).

use std::sync::Arc;

use spyres_chem::category_name;
use spyres_colors::ColorsContext;

/// Active column declarations from upstream MESA `26.4.1`
/// `star/defaults/history_columns.list` (`60` columns).
pub const DEFAULT_STAR_HISTORY_COLUMNS_TEXT: &str = "\
model_number
num_zones
star_age
log_dt
star_mass
log_xmstar
log_abs_mdot
mass_conv_core
conv_mx1_top
conv_mx1_bot
conv_mx2_top
conv_mx2_bot
mx1_top
mx1_bot
mx2_top
mx2_bot
log_power_nuc_burn
power_nuc_burn
log_LH
log_LHe
log_LZ
log_Lnuc
Lnuc
pp
cno
tri_alpha
epsnuc_M_1
epsnuc_M_2
epsnuc_M_3
epsnuc_M_4
epsnuc_M_5
epsnuc_M_6
epsnuc_M_7
epsnuc_M_8
he_core_mass
co_core_mass
one_core_mass
fe_core_mass
neutron_rich_core_mass
log_Teff
log_L
log_R
log_g
v_div_csound_surf
log_cntr_P
log_cntr_Rho
log_cntr_T
center_mu
center_ye
center_abar
center h1
center he4
center c12
center o16
surface c12
surface o16
total_mass h1
total_mass he4
num_retries
num_iters
";

/// Typed cell value written to a MESA `history.data`, `profileN.data`, or
/// `binary_history.data` table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MesaCellValue {
    /// Integer column (`(i40, 1x)` / `(i32, 1x)`).
    Int(i64),
    /// Double-precision column (`(1pes40.16e3, 1x)` / `(1pes32.16e3, 1x)`).
    Float(f64),
}

impl MesaCellValue {
    /// Returns the numeric value as `f64`.
    #[must_use]
    #[inline]
    pub const fn as_f64(self) -> f64 {
        match self {
            Self::Int(v) => v as f64,
            Self::Float(v) => v,
        }
    }
}

/// Nuclide query kind in `history_columns.list` (`star/private/history_specs.f90:35-46`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryIsoQuery {
    /// `center <iso>` (`center_xa_offset`, `history.f90:1384-1386`).
    Center,
    /// `surface <iso>` (`surface_xa_offset`, `history.f90:1381-1383`).
    Surface,
    /// `average <iso>` (`average_xa_offset`, `history.f90:1378-1380`).
    Average,
    /// `total_mass <iso>` (`total_mass_offset`, `history.f90:1372-1374`).
    TotalMass,
    /// `log_center <iso>` (`log_center_xa_offset`, `history.f90:1363-1365`).
    LogCenter,
    /// `log_surface <iso>` (`log_surface_xa_offset`, `history.f90:1360-1362`).
    LogSurface,
    /// `log_average <iso>` (`log_average_xa_offset`, `history.f90:1366-1368`).
    LogAverage,
    /// `log_total_mass <iso>` (`log_total_mass_offset`, `history.f90:1369-1371`).
    LogTotalMass,
    /// `max_eps_nuc_log_xa <iso>` (`max_eps_nuc_offset`, `history.f90:1351-1353`).
    MaxEpsNucLog,
    /// `cz_top_log_xa <iso>` (`cz_top_max_offset`, `history.f90:1354-1356`).
    CzTopLog,
    /// `cz_log_xa <iso>` (`cz_max_offset`, `history.f90:1357-1359`).
    CzLog,
}

/// Resolved column specification from `history_columns.list`
/// (`star/private/history_specs.f90` and `star/private/history.f90`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryColumnSpec {
    /// Built-in scalar history column with canonical output header name.
    Scalar(&'static str),
    /// Nuclear reaction category luminosity $\log_{10}(L_c / L_\odot)$ (`1`-based `cat_id`, `history.f90:1375-1377, 3057-3065`).
    CategoryLuminosity(usize),
    /// Central `dq`-averaged category energy rate `c_log_eps_burn_<cat>` (`1`-based `cat_id`, `history.f90:1348-1350`).
    CenterLogEpsBurn(usize),
    /// Nuclide-indexed abundance/mass query `(query, chem_id, canonical_iso_name)`.
    Nuclide(HistoryIsoQuery, usize, String),
    /// `mix_type_<ii>` from `mixing_regions <N>` (`1`-based `ii`, `history.f90:983-998, 1129-1147`).
    MixType(usize),
    /// `mix_qtop_<ii>` from `mixing_regions <N>`.
    MixQtop(usize),
    /// `mix_relr_type_<ii>` from `mix_relr_regions <N>` (`history.f90:967-982, 1109-1128`).
    MixRelrType(usize),
    /// `mix_relr_top_<ii>` from `mix_relr_regions <N>`.
    MixRelrTop(usize),
    /// `burn_type_<ii>` from `burning_regions <N>` (`history.f90:951-966, 1095-1108`).
    BurnType(usize),
    /// `burn_qtop_<ii>` from `burning_regions <N>`.
    BurnQtop(usize),
    /// `burn_relr_type_<ii>` from `burn_relr_regions <N>` (`history.f90:935-950, 1081-1094`).
    BurnRelrType(usize),
    /// `burn_relr_top_<ii>` from `burn_relr_regions <N>`.
    BurnRelrTop(usize),
    /// `raw_rate_<rxn>`, `screened_rate_<rxn>`, `eps_nuc_rate_<rxn>` or
    /// `eps_neu_rate_<rxn>`: `sum(rate(i, 1:nz) * dm(1:nz))` for 1-based net
    /// reaction `i` (`star/private/history.f90:1272-1302`), with the
    /// reaction name for the header (`:1023-1038`).
    Rate(crate::state::zone_rates::ZoneRateKind, usize, String),
    /// `&colors` bolometric magnitude (`Mag_bol`, `colors_history.f90:102-103`).
    ColorBolMag(Arc<ColorsContext>),
    /// `&colors` bolometric flux in $\mathrm{erg\,s^{-1}\,cm^{-2}}$ (`Flux_bol`).
    ColorBolFlux(Arc<ColorsContext>),
    /// `&colors` normalized nearest-grid distance (`Interp_rad`).
    ColorInterpRad(Arc<ColorsContext>),
    /// `&colors` synthetic magnitude for passband at 0-based index `idx`.
    ColorBand(Arc<ColorsContext>, usize),
}

/// Column-name prefix of a rate column (`star/private/history.f90:1023-1038`).
pub(super) const fn rate_column_prefix(
    kind: crate::state::zone_rates::ZoneRateKind,
) -> &'static str {
    use crate::state::zone_rates::ZoneRateKind;
    match kind {
        ZoneRateKind::Raw => "raw_rate_",
        ZoneRateKind::Screened => "screened_rate_",
        ZoneRateKind::EpsNuc => "eps_nuc_rate_",
        ZoneRateKind::EpsNeu => "eps_neu_rate_",
    }
}

impl HistoryColumnSpec {
    /// Returns the exact header label written on line 6 of `history.data`
    /// (`do_col_pass2` in `star/private/history.f90:927-1070`).
    #[must_use]
    pub fn column_name(&self) -> String {
        match self {
            Self::Scalar(name) => (*name).to_owned(),
            Self::CategoryLuminosity(cid) => {
                category_name(*cid).unwrap_or("unknown").to_owned()
            }
            Self::CenterLogEpsBurn(cid) => {
                format!(
                    "c_log_eps_burn_{}",
                    category_name(*cid).unwrap_or("unknown")
                )
            }
            Self::Nuclide(q, _, iso) => match q {
                HistoryIsoQuery::Center => format!("center_{iso}"),
                HistoryIsoQuery::Surface => format!("surface_{iso}"),
                HistoryIsoQuery::Average => format!("average_{iso}"),
                HistoryIsoQuery::TotalMass => format!("total_mass_{iso}"),
                HistoryIsoQuery::LogCenter => format!("log_center_{iso}"),
                HistoryIsoQuery::LogSurface => format!("log_surface_{iso}"),
                HistoryIsoQuery::LogAverage => format!("log_average_{iso}"),
                HistoryIsoQuery::LogTotalMass => {
                    format!("log_total_mass_{iso}")
                }
                HistoryIsoQuery::MaxEpsNucLog => {
                    format!("max_eps_nuc_log_{iso}")
                }
                HistoryIsoQuery::CzTopLog => format!("cz_top_log_{iso}"),
                HistoryIsoQuery::CzLog => format!("cz_log_{iso}"),
            },
            Self::MixType(ii) => format!("mix_type_{ii}"),
            Self::MixQtop(ii) => format!("mix_qtop_{ii}"),
            Self::MixRelrType(ii) => format!("mix_relr_type_{ii}"),
            Self::MixRelrTop(ii) => format!("mix_relr_top_{ii}"),
            Self::BurnType(ii) => format!("burn_type_{ii}"),
            Self::BurnQtop(ii) => format!("burn_qtop_{ii}"),
            Self::BurnRelrType(ii) => format!("burn_relr_type_{ii}"),
            Self::BurnRelrTop(ii) => format!("burn_relr_top_{ii}"),
            Self::Rate(kind, _, rxn) => {
                format!("{}{}", rate_column_prefix(*kind), rxn.trim())
            }
            Self::ColorBolMag(_) => String::from("Mag_bol"),
            Self::ColorBolFlux(_) => String::from("Flux_bol"),
            Self::ColorInterpRad(_) => String::from("Interp_rad"),
            Self::ColorBand(ctx, idx) => ctx
                .filters
                .get(*idx)
                .map_or_else(|| String::from("unknown"), |f| f.name.clone()),
        }
    }

    #[inline]
    pub(super) const fn is_colors(&self) -> bool {
        matches!(
            self,
            Self::ColorBolMag(_)
                | Self::ColorBolFlux(_)
                | Self::ColorInterpRad(_)
                | Self::ColorBand(_, _)
        )
    }

    /// Mixing and burning region columns, which `do_col_pass3` evaluates
    /// itself without `history_getval` (`star/private/history.f90:1078-1147`).
    pub(super) const fn is_region(&self) -> bool {
        matches!(
            self,
            Self::MixType(_)
                | Self::MixQtop(_)
                | Self::MixRelrType(_)
                | Self::MixRelrTop(_)
                | Self::BurnType(_)
                | Self::BurnQtop(_)
                | Self::BurnRelrType(_)
                | Self::BurnRelrTop(_)
        )
    }

    pub(super) const fn colors_context(&self) -> Option<&Arc<ColorsContext>> {
        match self {
            Self::ColorBolMag(ctx)
            | Self::ColorBolFlux(ctx)
            | Self::ColorInterpRad(ctx)
            | Self::ColorBand(ctx, _) => Some(ctx),
            _ => None,
        }
    }
}

pub(super) const SUPPORTED_SCALAR_COLUMNS: &[&str] = &[
    "model_number",
    "log_star_age",
    "star_age",
    "log_star_age_sec",
    "star_age_sec",
    "star_age_min",
    "star_age_hr",
    "star_age_day",
    "star_age_yr",
    "day",
    "time_step",
    "log_dt",
    "time_step_sec",
    "log_dt_sec",
    "time_step_days",
    "log_dt_days",
    "log_star_mass",
    "star_mass",
    "log_xmstar",
    "delta_mass",
    "star_mdot",
    "log_abs_mdot",
    "m_center",
    "r_center",
    "m_center_gm",
    "r_center_cm",
    "r_center_km",
    "L_center",
    "log_L_center_ergs_s",
    "log_L_center",
    "v_center",
    "v_center_kms",
    "infall_div_cs",
    "mdot_timescale",
    "kh_div_mdot_timescales",
    "star_gravitational_mass",
    "star_mass_grav_div_mass",
    "e_thermal",
    "total_angular_momentum",
    "log_total_angular_momentum",
    "species",
    "Tsurf_factor",
    "tau_factor",
    "tau_surface",
    "log_tau_center",
    "logT_max",
    "gamma1_min",
    "logQ_max",
    "logQ_min",
    "num_zones",
    "num_retries",
    "total_step_attempts",
    "total_step_retries",
    "total_step_redos",
    "total_steps_taken",
    "total_steps_finished",
    "total_relax_step_attempts",
    "total_relax_step_retries",
    "total_relax_step_redos",
    "total_relax_steps_taken",
    "total_relax_steps_finished",
    "phase_of_evolution",
    "total_num_solver_iterations",
    "num_solver_iterations",
    "num_iters",
    "surf_c12_minus_o16",
    "surf_num_c12_div_num_o16",
    "conv_mx1_top",
    "conv_mx1_bot",
    "conv_mx2_top",
    "conv_mx2_bot",
    "mx1_top",
    "mx1_bot",
    "mx2_top",
    "mx2_bot",
    "conv_mx1_top_r",
    "conv_mx1_bot_r",
    "conv_mx2_top_r",
    "conv_mx2_bot_r",
    "mx1_top_r",
    "mx1_bot_r",
    "mx2_top_r",
    "mx2_bot_r",
    "epsnuc_M_1",
    "epsnuc_M_2",
    "epsnuc_M_3",
    "epsnuc_M_4",
    "epsnuc_M_5",
    "epsnuc_M_6",
    "epsnuc_M_7",
    "epsnuc_M_8",
    "power_h_burn",
    "log_LH",
    "power_he_burn",
    "log_LHe",
    "power_photo",
    "Lnuc_photo",
    "power_z_burn",
    "log_LZ",
    "log_Lneu",
    "log_Lneu_nuc",
    "log_Lneu_nonnuc",
    "Lsurf_m",
    "luminosity",
    "log_L",
    "luminosity_ergs_s",
    "log_L_ergs_s",
    "photosphere_cell_log_density",
    "photosphere_cell_density",
    "photosphere_cell_log_opacity",
    "photosphere_cell_opacity",
    "photosphere_cell_log_free_e",
    "photosphere_cell_free_e",
    "log_Teff",
    "Teff",
    "effective_T",
    "photosphere_cell_k",
    "photosphere_cell_log_T",
    "photosphere_cell_T",
    "photosphere_T",
    "photosphere_black_body_T",
    "photosphere_logg",
    "photosphere_m",
    "photosphere_xm",
    "photosphere_L",
    "photosphere_r",
    "photosphere_log_L",
    "photosphere_log_r",
    "photosphere_csound",
    "photosphere_opacity",
    "photosphere_column_density",
    "photosphere_log_column_density",
    "photosphere_v_km_s",
    "v_phot_km_s",
    "photosphere_v_div_cs",
    "min_opacity",
    "log_min_opacity",
    "radius_cm",
    "log_R_cm",
    "radius",
    "log_R",
    "gravity",
    "log_g",
    "log_cntr_dr_cm",
    "log_max_T",
    "log_cntr_T",
    "log_cntr_Rho",
    "log_cntr_P",
    "log_center_T",
    "log_center_Rho",
    "log_center_P",
    "max_T",
    "center_T",
    "center_Rho",
    "center_P",
    "total_entropy",
    "total_internal_energy_after_adjust_mass",
    "total_gravitational_energy_after_adjust_mass",
    "total_radial_kinetic_energy_after_adjust_mass",
    "total_rotational_kinetic_energy_after_adjust_mass",
    "total_turbulent_energy_after_adjust_mass",
    "total_energy_after_adjust_mass",
    "total_internal_energy",
    "total_gravitational_energy",
    "total_radial_kinetic_energy",
    "total_rotational_kinetic_energy",
    "total_turbulent_energy",
    "total_energy",
    "total_energy_foe",
    "log_total_internal_energy",
    "log_total_gravitational_energy",
    "log_total_radial_kinetic_energy",
    "log_total_rotational_kinetic_energy",
    "log_total_turbulent_energy",
    "log_total_energy",
    "avg_abs_v_div_cs",
    "log_avg_abs_v_div_cs",
    "max_abs_v_div_cs",
    "log_max_abs_v_div_cs",
    "avg_abs_v",
    "log_avg_abs_v",
    "max_abs_v",
    "log_max_abs_v",
    "total_eps_grav",
    "work_outward_at_surface",
    "work_inward_at_center",
    "total_nuclear_heating",
    "total_non_nuc_neu_cooling",
    "total_irradiation_heating",
    "total_WD_sedimentation_heating",
    "total_extra_heating",
    "total_energy_sources_and_sinks",
    "error_in_energy_conservation",
    "rel_error_in_energy_conservation",
    "log_rel_error_in_energy_conservation",
    "tot_E_equ_err",
    "tot_E_err",
    "rel_E_err",
    "abs_rel_E_err",
    "log_rel_E_err",
    "cumulative_energy_error",
    "rel_cumulative_energy_error",
    "log_rel_cumulative_energy_error",
    "rel_run_E_err",
    "log_rel_run_E_err",
    "u_surf_km_s",
    "u_surf",
    "u_div_csound_max",
    "u_div_csound_surf",
    "surf_escape_v",
    "v_surf_div_escape_v",
    "v_div_vesc",
    "v_surf_km_s",
    "v_surf",
    "v_surf_div_v_kh",
    "v_div_csound_max",
    "v_div_csound_surf",
    "v_div_cs",
    "log_L_div_Ledd",
    "lum_div_Ledd",
    "max_L_rad_div_Ledd",
    "i_rot_total",
    "surf_avg_j_rot",
    "surf_avg_omega",
    "surf_avg_omega_crit",
    "surf_avg_omega_div_omega_crit",
    "surf_avg_v_rot",
    "surf_avg_v_crit",
    "surf_avg_v_div_v_crit",
    "surf_avg_Lrad_div_Ledd",
    "surf_avg_opacity",
    "surf_avg_logT",
    "surf_avg_logRho",
    "v_wind_Km_per_s",
    "log_rotational_mdot_boost",
    "rotational_mdot_boost",
    "grav_dark_L_polar",
    "grav_dark_Teff_polar",
    "grav_dark_L_equatorial",
    "grav_dark_Teff_equatorial",
    "min_Pgas_div_P",
    "center_degeneracy",
    "log_center_eps_nuc",
    "center_eps_nuc",
    "d_center_eps_nuc_dlnT",
    "d_center_eps_nuc_dlnd",
    "center_eps_grav",
    "center_non_nuc_neu",
    "center_gamma",
    "center_zbar",
    "center_abar",
    "center_mu",
    "center_ye",
    "center_entropy",
    "max_entropy",
    "compactness",
    "compactness_parameter",
    "mu4",
    "m4",
    "max_infall_speed",
    "center_omega",
    "center_omega_div_omega_crit",
    "surf_r_equatorial_div_r_polar",
    "surf_r_equatorial_div_r",
    "surf_r_polar_div_r",
    "h_rich_layer_mass",
    "he_rich_layer_mass",
    "co_rich_layer_mass",
    "he_core_mass",
    "he_core_radius",
    "he_core_lgT",
    "he_core_lgRho",
    "he_core_L",
    "he_core_v",
    "he_core_k",
    "co_core_mass",
    "co_core_radius",
    "co_core_lgT",
    "co_core_lgRho",
    "co_core_L",
    "co_core_v",
    "co_core_k",
    "one_core_mass",
    "one_core_radius",
    "one_core_lgT",
    "one_core_lgRho",
    "one_core_L",
    "one_core_v",
    "one_core_k",
    "fe_core_mass",
    "fe_core_radius",
    "fe_core_lgT",
    "fe_core_lgRho",
    "fe_core_L",
    "fe_core_v",
    "fe_core_k",
    "neutron_rich_core_mass",
    "neutron_rich_core_radius",
    "neutron_rich_core_lgT",
    "neutron_rich_core_lgRho",
    "neutron_rich_core_L",
    "neutron_rich_core_v",
    "neutron_rich_core_k",
    "envelope_mass",
    "envelope_fraction_left",
    "dynamic_timescale",
    "kh_timescale",
    "nuc_timescale",
    "eps_grav_integral",
    "extra_L",
    "log_extra_L",
    "log_abs_Lgrav",
    "log_Lnuc",
    "Lnuc",
    "log_Lnuc_ergs_s",
    "log_power_nuc_burn",
    "power_nuc_burn",
    "log_Lnuc_sub_log_L",
    "mass_loc_of_max_eps_nuc",
    "mass_ext_to_max_eps_nuc",
    "total_ni_co_56",
    "surface_optical_depth",
    "log_surf_optical_depth",
    "log_surf_cell_opacity",
    "log_surf_cell_density",
    "surface_cell_temperature",
    "log_surf_cell_temperature",
    "surface_cell_entropy",
    "log_surf_cell_P",
    "log_surf_cell_pressure",
    "log_surf_cell_z",
    "log_Ledd",
    "min_dr_div_cs",
    "log_min_dr_div_cs",
    "dt_div_min_dr_div_cs",
    "log_dt_div_min_dr_div_cs",
    "dt_cell_collapse",
    "dt_div_dt_cell_collapse",
    "cz_bot_mass",
    "cz_bot_radius",
    "cz_log_xmsun",
    "cz_scale_height",
    "cz_mass",
    "cz_top_mass",
    "cz_top_radius",
    "cz_top_scale_height",
    "cz_zone",
    "cz_top_zone",
    "gradT_excess_alpha",
    "gradT_excess_min_beta",
    "gradT_excess_max_lambda",
    "k_below_const_q",
    "q_below_const_q",
    "logxq_below_const_q",
    "k_const_mass",
    "q_const_mass",
    "logxq_const_mass",
    "logxq_below_just_added",
    "mass_conv_core",
    "mass_semiconv_core",
    "max_gradT_div_grada",
    "max_gradT_sub_grada",
    "min_log_mlt_Gamma",
    "max_conv_vel_div_csound",
    "min_t_eddy",
    "delta_nu",
    "delta_Pg",
    "log_delta_Pg",
    "nu_max",
    "acoustic_cutoff",
    "acoustic_radius",
    "burn_solver_maxsteps",
    "rotation_solver_steps",
    "diffusion_solver_steps",
    "diffusion_solver_iters",
    "tot_E",
    "log_tot_E",
    "tot_KE",
    "log_tot_KE",
    "tot_PE",
    "log_tot_PE",
    "tot_IE",
    "log_tot_IE",
    "tot_Et",
    "log_tot_Et",
    "rsp_DeltaR",
    "rsp_DeltaMag",
    "rsp_GREKM",
    "rsp_phase",
    "rsp_period_in_days",
    "rsp_num_periods",
    "lg_Lnuc_tot",
    "H_rich",
    "N_cntr",
    "lg_Lneu",
    "He_core",
    "O_cntr",
    "lg_Lphoto",
    "CO_core",
    "Fe_core",
    "Ne_cntr",
    "Mass",
    "H_cntr",
    "Si_cntr",
    "lg_Mdot",
    "He_cntr",
    "eta_cntr",
    "gam_cntr",
    "lg_Dsurf",
    "C_cntr",
    "zones",
    "retries",
    "h1_czb_mass",
    "virial_thm_P_avg",
    "virial_thm_rel_err",
    "max_tau_conv",
    "min_tau_conv",
    "log_max_tau_conv",
    "log_min_tau_conv",
    "dt_div_max_tau_conv",
    "dt_div_min_tau_conv",
    "fe_core_infall",
    "non_fe_core_infall",
    "shock_mass",
    "shock_q",
    "shock_radius",
    "shock_velocity",
    "shock_csound",
    "shock_lgT",
    "shock_lgRho",
    "shock_lgP",
    "shock_gamma1",
    "shock_entropy",
    "shock_tau",
    "shock_k",
    "shock_pre_lgRho",
    "dlnR_dlnM",
    "total_num_solver_calls_made",
    "total_num_solver_calls_converged",
    "total_num_solver_calls_failed",
    "total_num_solver_relax_iterations",
    "total_num_solver_relax_calls_made",
    "total_num_solver_relax_calls_converged",
    "total_num_solver_relax_calls_failed",
    "avg_num_solver_iters",
    "one_div_yphot",
    "log_one_div_yphot",
    "log_mesh_adjust_IE_conservation",
    "log_mesh_adjust_PE_conservation",
    "log_mesh_adjust_KE_conservation",
    "total_IE_div_IE_plus_KE",
    "tot_IE_div_IE_plus_KE",
    "remnant_M",
    "ejecta_M",
    "max_L_rad_div_Ledd_div_phi_Joss",
    "kh_mdot_limit",
    "non_fe_core_rebound",
    "he_core_omega",
    "he_core_omega_div_omega_crit",
    "co_core_omega",
    "co_core_omega_div_omega_crit",
    "one_core_omega",
    "one_core_omega_div_omega_crit",
    "fe_core_omega",
    "fe_core_omega_div_omega_crit",
    "neutron_rich_core_omega",
    "neutron_rich_core_omega_div_omega_crit",
    "diffusion_time_H_He_bdy",
    "temperature_H_He_bdy",
    "shock_v_div_cs",
    "shock_mass_gm",
    "shock_radius_cm",
    "min_dr_div_cs_k",
    "min_dr_div_cs_yr",
    "log_min_dr_div_cs_yr",
    "cz_log_xmass",
    "cz_xm",
    "cz_logT",
    "cz_logRho",
    "cz_logP",
    "cz_log_column_depth",
    "cz_log_radial_depth",
    "cz_luminosity",
    "cz_log_tau",
    "cz_opacity",
    "cz_log_eps_nuc",
    "cz_t_heat",
    "cz_eta",
    "cz_csound",
    "cz_grav",
    "cz_omega",
    "cz_omega_div_omega_crit",
    "cz_top_log_xmass",
    "cz_top_log_xmsun",
    "cz_top_xm",
    "cz_top_logT",
    "cz_top_logRho",
    "cz_top_logP",
    "cz_top_log_column_depth",
    "cz_top_log_radial_depth",
    "cz_top_luminosity",
    "cz_top_log_tau",
    "cz_top_opacity",
    "cz_top_log_eps_nuc",
    "cz_top_t_heat",
    "cz_top_eta",
    "cz_top_csound",
    "cz_top_grav",
    "cz_top_zone_logdq",
    "cz_top_omega",
    "cz_top_omega_div_omega_crit",
    "nu_max_3_4th_div_delta_nu",
    "gs_per_delta_nu",
    "ng_for_nu_max",
    "int_k_r_dr_nu_max_Sl1",
    "int_k_r_dr_2pt0_nu_max_Sl1",
    "int_k_r_dr_0pt5_nu_max_Sl1",
    "int_k_r_dr_nu_max_Sl2",
    "int_k_r_dr_2pt0_nu_max_Sl2",
    "int_k_r_dr_0pt5_nu_max_Sl2",
    "int_k_r_dr_nu_max_Sl3",
    "int_k_r_dr_2pt0_nu_max_Sl3",
    "int_k_r_dr_0pt5_nu_max_Sl3",
    "k_below_just_added",
    "q_below_just_added",
    "num_hydro_merges",
    "num_hydro_splits",
    "apsidal_constant_k2",
    "avg_skipped_setvars_per_step",
    "avg_setvars_per_step",
    "avg_solver_setvars_per_step",
    "total_num_solver_calls_converged",
    "total_num_solver_calls_failed",
    "total_num_solver_relax_iterations",
    "total_num_solver_relax_calls_made",
    "total_num_solver_relax_calls_converged",
    "total_num_solver_relax_calls_failed",
    "total_step_attempts",
    "total_step_retries",
    "total_step_redos",
    "total_steps_taken",
    "total_steps_finished",
    "total_relax_step_attempts",
    "total_relax_step_retries",
    "total_relax_step_redos",
    "total_relax_steps_taken",
    "total_relax_steps_finished",
    "tau_QHSE_yrs",
    "elapsed_time",
    "k_for_test_CpT_absMdot_div_L",
    "q_for_test_CpT_absMdot_div_L",
    "logxq_for_test_CpT_absMdot_div_L",
    "TDC_num_cells",
];
