// SPDX-License-Identifier: GPL-3.0-or-later
//! `&binary_job` and `&binary_controls` structs and defaults
//! (`binary/defaults/binary_{controls,job}.defaults`).

/// Length of the `x_*_ctrl` arrays (`binary_num_x_ctrls`,
/// `binary/public/binary_def.f90:36`).
pub const BINARY_NUM_X_CTRLS: usize = 100;

/// Parsed `&binary_job` and `&binary_controls` settings corresponding to
/// `binary/defaults/binary_job.defaults` and `binary_controls.defaults`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools)]
pub struct BinaryInlistControls {
    // --- `&binary_job` controls ---
    /// Stellar inlist filenames `[inlist1, inlist2]`.
    pub inlist_names: [String; 2],
    /// Custom `binary_history_columns.list` path (`binary_history_columns_file`, `binary_job.defaults:31`).
    pub binary_history_columns_file: String,
    /// Evolve both components simultaneously (`evolve_both_stars`).
    pub evolve_both_stars: bool,
    /// Override initial `ignore_rlof_flag` (`change_initial_ignore_rlof_flag`).
    pub change_initial_ignore_rlof_flag: bool,
    /// Override `ignore_rlof_flag` on load (`change_ignore_rlof_flag`).
    pub change_ignore_rlof_flag: bool,
    /// Target `ignore_rlof_flag` value (`new_ignore_rlof_flag`).
    pub new_ignore_rlof_flag: bool,
    /// Override `point_mass_i` on load (`change_point_mass_i`).
    pub change_point_mass_i: bool,
    /// Override initial `point_mass_i` (`change_initial_point_mass_i`).
    pub change_initial_point_mass_i: bool,
    /// Target `point_mass_i` value (`new_point_mass_i`).
    pub new_point_mass_i: i64,
    /// Override star 1 point-mass mass on load (`change_m1`).
    pub change_m1: bool,
    /// Override initial star 1 point-mass mass (`change_initial_m1`).
    pub change_initial_m1: bool,
    /// Target star 1 mass in $M_\odot$ (`new_m1`).
    pub new_m1: f64,
    /// Override star 2 point-mass mass on load (`change_m2`).
    pub change_m2: bool,
    /// Override initial star 2 point-mass mass (`change_initial_m2`).
    pub change_initial_m2: bool,
    /// Target star 2 mass in $M_\odot$ (`new_m2`).
    pub new_m2: f64,
    /// Override separation and eccentricity on load (`change_separation_eccentricity`).
    pub change_separation_eccentricity: bool,
    /// Override initial separation and eccentricity (`change_initial_separation_eccentricity`).
    pub change_initial_separation_eccentricity: bool,
    /// Override period and eccentricity on load (`change_period_eccentricity`).
    pub change_period_eccentricity: bool,
    /// Override initial period and eccentricity (`change_initial_period_eccentricity`).
    pub change_initial_period_eccentricity: bool,
    /// Target semi-major axis in $R_\odot$ (`new_separation`).
    pub new_separation: f64,
    /// Target orbital period in days (`new_period`).
    pub new_period: f64,
    /// Target orbital eccentricity (`new_eccentricity`).
    pub new_eccentricity: f64,

    // --- Binary history output controls (`binary_controls.defaults:65-122`) ---
    /// Output directory for `binary_history.data` (`log_directory`, default `"."`).
    pub log_directory: String,
    /// Output filename for binary history (`history_name`, default `"binary_history.data"`).
    pub history_name: String,
    /// Step interval between binary history writes (`history_interval`, default `5`).
    pub history_interval: usize,
    /// Whether to append binary history columns to each component star's `history.data`
    /// (`append_to_star_history`, default `true`).
    pub append_to_star_history: bool,

    // --- Initial orbital & component specifications ---
    /// Initial primary mass $M_1$ in $M_\odot$ (`m1`).
    pub m1_msun: f64,
    /// Initial secondary mass $M_2$ in $M_\odot$ (`m2`).
    pub m2_msun: f64,
    /// Initial orbital period in days (`initial_period_in_days`; `<= 0` uses separation).
    pub initial_period_in_days: f64,
    /// Initial orbital separation in $R_\odot$ (`initial_separation_in_Rsuns`).
    pub initial_separation_in_rsuns: f64,
    /// Initial orbital eccentricity (`initial_eccentricity`).
    pub initial_eccentricity: f64,
    /// Lower clamp on eccentricity (`min_eccentricity`).
    pub min_eccentricity: f64,
    /// Upper clamp on eccentricity (`max_eccentricity`).
    pub max_eccentricity: f64,
    /// Ceiling on $|\dot{e}_{\mathrm{tidal}}|$ in $\mathrm{s}^{-1}$ (`max_abs_edot_tidal`).
    pub max_abs_edot_tidal: f64,
    /// Initial dimensionless Kerr spin parameter (`initial_bh_spin`, clamped to `[0, 1]` when `point_mass_i != 0`).
    pub initial_bh_spin: f64,

    // --- Donor switching & explicit/implicit RLOF solver controls ---
    /// Keep star 1 as donor outside `"contact"` (`keep_donor_fixed`).
    pub keep_donor_fixed: bool,
    /// Maximum $|\dot{M}_{\mathrm{tr}}|$ ($M_\odot\,\mathrm{yr}^{-1}$) allowing switch (`mdot_limit_donor_switch`).
    pub mdot_limit_donor_switch: f64,
    /// Mass-transfer scheme (`"Ritter"`, `"Kolb"`, `"roche_lobe"`, `"contact"`, `"Arras"`).
    pub mdot_scheme: String,
    /// Maximum implicit RLOF tries per step (`max_tries_to_achieve`; `<= 0` selects explicit).
    pub max_tries_to_achieve: i64,
    /// Implicit root-solver strategy (`"cubic"`, `"bisect"`, `"both"`).
    pub solver_type: String,
    /// Implicit RLOF objective tolerance $\xi$ (`implicit_scheme_tolerance`).
    pub implicit_scheme_tolerance: f64,
    /// Relative bracket width exit factor (`implicit_scheme_tiny_factor`).
    pub implicit_scheme_tiny_factor: f64,
    /// Initial step multiplier for unbracketed search (`initial_change_factor`).
    pub initial_change_factor: f64,
    /// Step-to-step change-factor adaptation fraction (`change_factor_fraction`).
    pub change_factor_fraction: f64,
    /// Relaxation weight for `change_factor` updates (`implicit_lambda`).
    pub implicit_lambda: f64,
    /// Upper clamp on `change_factor` (`max_change_factor`).
    pub max_change_factor: f64,
    /// Lower clamp on `change_factor` (`min_change_factor`).
    pub min_change_factor: f64,
    /// Unbracketed try interval between `change_factor` boosts (`num_tries_for_increase_change_factor`).
    pub num_tries_for_increase_change_factor: i64,
    /// Multiplicative boost applied to `change_factor` (`change_factor_increase`).
    pub change_factor_increase: f64,
    /// Print implicit RLOF iteration diagnostics (`report_rlo_solver_progress`).
    pub report_rlo_solver_progress: bool,
    /// Detachment threshold in $M_\odot\,\mathrm{yr}^{-1}$ (`roche_min_mdot`).
    pub roche_min_mdot: f64,
    /// Minimum explicit $|\dot{M}|$ ($M_\odot\,\mathrm{yr}^{-1}$) for implicit RLOF (`min_mdot_for_implicit`).
    pub min_mdot_for_implicit: f64,
    /// Ceiling on implicit $|\dot{M}|$ in $M_\odot\,\mathrm{yr}^{-1}$ (`max_implicit_abs_mdot`).
    pub max_implicit_abs_mdot: f64,
    /// Starting $|\dot{M}|$ guess in $M_\odot\,\mathrm{yr}^{-1}$ (`starting_mdot`).
    pub starting_mdot: f64,
    /// Old-step weight in explicit mass-transfer smoothing (`cur_mdot_frac`, default `0.5`).
    pub cur_mdot_frac: f64,
    /// Ceiling on explicit $|\dot{M}|$ in $M_\odot\,\mathrm{yr}^{-1}$ (`max_explicit_abs_mdot`).
    pub max_explicit_abs_mdot: f64,
    /// Accretor relative overflow termination threshold (`accretor_overflow_terminate`).
    pub accretor_overflow_terminate: f64,
    /// Terminate if overflowing on step 1 (`terminate_if_initial_overflow`).
    pub terminate_if_initial_overflow: bool,
    /// Terminate on Marchant et al. (2016) $L_2$ overflow (`terminate_if_L2_overflow`).
    pub terminate_if_l2_overflow: bool,

    // --- Non-conservative retention, Eddington & wind-transfer controls ---
    /// Fraction lost isotropically from donor (`mass_transfer_alpha`).
    pub mass_transfer_alpha: f64,
    /// Fraction lost isotropically from accretor vicinity (`mass_transfer_beta`).
    pub mass_transfer_beta: f64,
    /// Fraction lost from circumbinary coplanar toroid (`mass_transfer_delta`).
    pub mass_transfer_delta: f64,
    /// Circumbinary toroid radius factor $\gamma$ (`mass_transfer_gamma`).
    pub mass_transfer_gamma: f64,
    /// Cap point-mass retention at $\dot{M}_{\mathrm{Edd}}$ (`limit_retention_by_mdot_edd`).
    pub limit_retention_by_mdot_edd: bool,
    /// Use $0.2(1 + X_{\mathrm{surf}})$ for $\dot{M}_{\mathrm{Edd}}$ (`use_es_opacity_for_mdot_edd`).
    pub use_es_opacity_for_mdot_edd: bool,
    /// Fixed radiative efficiency override if `> 0` (`use_this_for_mdot_edd_eta`).
    pub use_this_for_mdot_edd_eta: f64,
    /// Subtract radiated rest-mass fraction $\eta$ (`use_radiation_corrected_transfer_rate`).
    pub use_radiation_corrected_transfer_rate: bool,
    /// Fixed $\dot{M}_{\mathrm{Edd}}$ override in $M_\odot\,\mathrm{yr}^{-1}$ if `> 0` (`use_this_for_mdot_edd`).
    pub use_this_for_mdot_edd: f64,
    /// Enable Tout & Eggleton tidal wind enhancement on star 1 (`do_enhance_wind_1`).
    pub do_enhance_wind_1: bool,
    /// Enable Tout & Eggleton tidal wind enhancement on star 2 (`do_enhance_wind_2`).
    pub do_enhance_wind_2: bool,
    /// Tout & Eggleton $B_{\mathrm{wind}}$ for star 1 (`tout_B_wind_1`).
    pub tout_b_wind_1: f64,
    /// Tout & Eggleton $B_{\mathrm{wind}}$ for star 2 (`tout_B_wind_2`).
    pub tout_b_wind_2: f64,
    /// Enable Bondi-Hoyle wind transfer from star 1 (`do_wind_mass_transfer_1`).
    pub do_wind_mass_transfer_1: bool,
    /// Enable Bondi-Hoyle wind transfer from star 2 (`do_wind_mass_transfer_2`).
    pub do_wind_mass_transfer_2: bool,
    /// Bondi-Hoyle $\alpha_{\mathrm{BH}}$ for star 1 (`wind_BH_alpha_1`).
    pub wind_bh_alpha_1: f64,
    /// Bondi-Hoyle $\beta_{\mathrm{BH}}$ for star 1 (`wind_BH_beta_1`).
    pub wind_bh_beta_1: f64,
    /// Maximum wind transfer fraction for star 1 (`max_wind_transfer_fraction_1`).
    pub max_wind_transfer_fraction_1: f64,
    /// Bondi-Hoyle $\alpha_{\mathrm{BH}}$ for star 2 (`wind_BH_alpha_2`).
    pub wind_bh_alpha_2: f64,
    /// Bondi-Hoyle $\beta_{\mathrm{BH}}$ for star 2 (`wind_BH_beta_2`).
    pub wind_bh_beta_2: f64,
    /// Maximum wind transfer fraction for star 2 (`max_wind_transfer_fraction_2`).
    pub max_wind_transfer_fraction_2: f64,

    // --- Orbital angular-momentum loss (`do_jdot_*`) & tidal controls ---
    /// Enable gravitational-wave $\dot{J}_{\mathrm{gr}}$ (`do_jdot_gr`).
    pub do_jdot_gr: bool,
    /// Enable mass-loss $\dot{J}_{\mathrm{ml}}$ (`do_jdot_ml`).
    pub do_jdot_ml: bool,
    /// Enable spin-orbit $\dot{J}_{\mathrm{ls}}$ (`do_jdot_ls`).
    pub do_jdot_ls: bool,
    /// Enable missing-wind $\dot{J}_{\mathrm{missing\_wind}}$ (`do_jdot_missing_wind`).
    pub do_jdot_missing_wind: bool,
    /// Enable magnetic-braking $\dot{J}_{\mathrm{mb}}$ (`do_jdot_mb`).
    pub do_jdot_mb: bool,
    /// Include accretor in magnetic braking (`include_accretor_mb`).
    pub include_accretor_mb: bool,
    /// Magnetic-braking exponent $\gamma_{\mathrm{mb}}$ (`magnetic_braking_gamma`).
    pub magnetic_braking_gamma: f64,
    /// Keep magnetic braking active once triggered (`keep_mb_on`).
    pub keep_mb_on: bool,
    /// Minimum convective-envelope mass fraction for MB (`jdot_mb_min_qconv_env`).
    pub jdot_mb_min_qconv_env: f64,
    /// Maximum convective-envelope mass fraction for MB (`jdot_mb_max_qconv_env`).
    pub jdot_mb_max_qconv_env: f64,
    /// Maximum convective-core mass fraction for MB (`jdot_mb_max_qconv_core`).
    pub jdot_mb_max_qconv_core: f64,
    /// Inner $q$ limit for radiative-core check (`jdot_mb_qlim_for_check_rad_core`).
    pub jdot_mb_qlim_for_check_rad_core: f64,
    /// Outer $q$ limit for convective-envelope check (`jdot_mb_qlim_for_check_conv_env`).
    pub jdot_mb_qlim_for_check_conv_env: f64,
    /// Smoothly damp MB at low convective-envelope mass (`jdot_mb_scale_for_low_qconv_env`).
    pub jdot_mb_scale_for_low_qconv_env: bool,
    /// Characteristic low convective-envelope mass fraction (`jdot_mb_mass_frac_for_scale`).
    pub jdot_mb_mass_frac_for_scale: f64,
    /// Multiplier on non-`ls` orbital $\dot{J}$ terms (`jdot_multiplier`).
    pub jdot_multiplier: f64,
    /// Accrete stream/disk specific angular momentum (`do_j_accretion`).
    pub do_j_accretion: bool,
    /// Enable tidal spin synchronization (`do_tidal_sync`).
    pub do_tidal_sync: bool,
    /// Tidal sync prescription for star 1 (`sync_type_1`).
    pub sync_type_1: String,
    /// Tidal sync prescription for star 2 (`sync_type_2`).
    pub sync_type_2: String,
    /// Tidal sync radial mode for star 1 (`sync_mode_1`).
    pub sync_mode_1: String,
    /// Tidal sync radial mode for star 2 (`sync_mode_2`).
    pub sync_mode_2: String,
    /// Tidal strength factor for star 1 (`Ftid_1`).
    pub ftid_1: f64,
    /// Tidal strength factor for star 2 (`Ftid_2`).
    pub ftid_2: f64,
    /// Synchronize star 1 spin to orbit at $t = 0$ (`do_initial_orbit_sync_1`).
    pub do_initial_orbit_sync_1: bool,
    /// Synchronize star 2 spin to orbit at $t = 0$ (`do_initial_orbit_sync_2`).
    pub do_initial_orbit_sync_2: bool,
    /// Convective turnover tidal reduction exponent (`tidal_reduction`).
    pub tidal_reduction: f64,
    /// Enable tidal orbital circularization (`do_tidal_circ`).
    pub do_tidal_circ: bool,
    /// Circularization prescription for star 1 (`circ_type_1`).
    pub circ_type_1: String,
    /// Circularization prescription for star 2 (`circ_type_2`).
    pub circ_type_2: String,
    /// Enable eccentric mass-loss eccentricity enhancement (`use_eccentricity_enhancement`).
    pub use_eccentricity_enhancement: bool,
    /// Upper ceiling on $\dot{e}_{\mathrm{enhance}}$ in $\mathrm{s}^{-1}$ (`max_abs_edot_enhance`).
    pub max_abs_edot_enhance: f64,
    /// Number of true-anomaly quadrature points (`anomaly_steps`, default `500`).
    pub anomaly_steps: usize,
    /// Enable full Roche-lobe tidal distortion tables (`use_tidal_deformation`).
    pub use_tidal_deformation: bool,
    /// Synchronicity sigmoid midpoint (`f_sync_switch_from_rot_defor`, default `0.8`).
    pub f_sync_switch_from_rot_defor: f64,
    /// Synchronicity sigmoid width (`f_sync_switch_width`, default `0.1`).
    pub f_sync_switch_width: f64,
    /// Synchronicity sigmoid cutoff limit (`f_sync_switch_lim`, default `0.01`).
    pub f_sync_switch_lim: f64,
    /// Enable custom `other_tidal_deformation_switch_function` callback (`binary_controls.inc:159`).
    #[serde(default)]
    pub use_other_tidal_deformation_switch_function: bool,

    // --- Binary photo checkpoint output controls (`binary_controls.defaults:136-138`) ---
    /// Write binary + star photo checkpoints every `photo_interval` steps (`-1` disables).
    #[serde(default = "default_binary_photo_interval")]
    pub photo_interval: i64,
    /// Zero-padded digits in `b_...`, `1_...`, `2_...` photo filenames (`photo_digits`, default `3`).
    #[serde(default = "default_binary_photo_digits")]
    pub photo_digits: usize,
    /// Directory under case root for `b_*` binary photos (`photo_directory`, default `"photos"`).
    #[serde(default = "default_binary_photo_directory")]
    pub photo_directory: String,

    // --- Custom `binary_jdot` callback switches (`binary_controls.defaults:1500-1505`) ---
    /// Delegate gravitational-wave $\dot{J}_{\mathrm{gr}}$ to [`crate::BinaryExtras::other_jdot_gr`].
    #[serde(default)]
    pub use_other_jdot_gr: bool,
    /// Delegate mass-loss $\dot{J}_{\mathrm{ml}}$ to [`crate::BinaryExtras::other_jdot_ml`].
    #[serde(default)]
    pub use_other_jdot_ml: bool,
    /// Delegate spin-orbit $\dot{J}_{\mathrm{ls}}$ to [`crate::BinaryExtras::other_jdot_ls`].
    #[serde(default)]
    pub use_other_jdot_ls: bool,
    /// Delegate missing-wind $\dot{J}_{\mathrm{missing\_wind}}$ to [`crate::BinaryExtras::other_jdot_missing_wind`].
    #[serde(default)]
    pub use_other_jdot_missing_wind: bool,
    /// Delegate magnetic-braking $\dot{J}_{\mathrm{mb}}$ to [`crate::BinaryExtras::other_jdot_mb`].
    #[serde(default)]
    pub use_other_jdot_mb: bool,
    /// Compute extra orbital torque via [`crate::BinaryExtras::other_extra_jdot`].
    #[serde(default)]
    pub use_other_extra_jdot: bool,

    // --- Binary timestep soft/hard limits & stage `varcontrol` ---
    /// Global binary timestep multiplier (`time_delta_coeff`).
    pub time_delta_coeff: f64,
    /// Relative envelope-mass timestep limit (`fm`).
    pub fm: f64,
    /// Hard relative envelope-mass limit (`fm_hard`).
    pub fm_hard: f64,
    /// Envelope-mass floor for `fm` (`fm_limit`).
    pub fm_limit: f64,
    /// Relative Roche-gap timestep limit (`fr`).
    pub fr: f64,
    /// Hard relative Roche-gap limit (`fr_hard`).
    pub fr_hard: f64,
    /// Gap floor for `fr` (`fr_limit`).
    pub fr_limit: f64,
    /// Minimum `fr` timestep in years (`fr_dt_limit`).
    pub fr_dt_limit: f64,
    /// Relative $J_{\mathrm{orb}}$ timestep limit (`fj`).
    pub fj: f64,
    /// Hard relative $J_{\mathrm{orb}}$ limit (`fj_hard`).
    pub fj_hard: f64,
    /// Relative separation timestep limit (`fa`).
    pub fa: f64,
    /// Hard relative separation limit (`fa_hard`).
    pub fa_hard: f64,
    /// Relative eccentricity timestep limit (`fe`).
    pub fe: f64,
    /// Hard relative eccentricity limit (`fe_hard`).
    pub fe_hard: f64,
    /// Eccentricity floor for `fe` (`fe_limit`).
    pub fe_limit: f64,
    /// Relative component-mass timestep limit (`fdm`).
    pub fdm: f64,
    /// Hard relative component-mass limit (`fdm_hard`).
    pub fdm_hard: f64,
    /// Log-space timestep softening weight (`dt_softening_factor`).
    pub dt_softening_factor: f64,
    /// Timestep reduction factor on $J_{\mathrm{orb}}$ retry (`dt_reduction_factor_for_j`).
    pub dt_reduction_factor_for_j: f64,
    /// Stellar `varcontrol_target` during Case A RLOF (`varcontrol_case_a`).
    pub varcontrol_case_a: f64,
    /// Stellar `varcontrol_target` during Case B RLOF (`varcontrol_case_b`).
    pub varcontrol_case_b: f64,
    /// Stellar `varcontrol_target` on detached MS (`varcontrol_ms`).
    pub varcontrol_ms: f64,
    /// Stellar `varcontrol_target` on detached post-MS (`varcontrol_post_ms`).
    pub varcontrol_post_ms: f64,

    // --- Donor irradiation controls (`binary_controls.defaults:1200-1264`) ---
    /// Irradiate donor from point-mass accretion luminosity (`accretion_powered_irradiation`).
    pub accretion_powered_irradiation: bool,
    /// Donor attenuation column depth in $\mathrm{g\,cm^{-2}}$ (`col_depth_for_eps_extra`).
    pub col_depth_for_eps_extra: f64,
    /// Irradiate donor from evolved accretor luminosity (`use_accretor_luminosity_for_irrad`).
    pub use_accretor_luminosity_for_irrad: bool,
    /// Reference irradiation flux in $\mathrm{erg\,cm^{-2}\,s^{-1}}$ (`irrad_flux_at_std_distance`).
    pub irrad_flux_at_std_distance: f64,
    /// Reference distance in cm for `irrad_flux_at_std_distance` (`std_distance_for_irradiation`).
    pub std_distance_for_irradiation: f64,
    /// Ceiling on donor irradiation flux in $\mathrm{erg\,cm^{-2}\,s^{-1}}$ (`max_F_irr`).
    pub max_f_irr: f64,

    // --- `&binary_job` controls read and stored by `store_binary_job_controls`
    // (`binary/private/binary_job_ctrls_io.f90:146-190`) ---
    /// Print the binary history column descriptions at start
    /// (`show_binary_log_description_at_start`, `binary_job.defaults:21`).
    pub show_binary_log_description_at_start: bool,
    /// Warn when the default `run_binary_extras` hooks run
    /// (`warn_binary_extra`, `binary_job.defaults:44`; copied to
    /// `b% warn_binary_extra` at `binary/private/binary_evolve.f90:45`).
    pub warn_binary_extra: bool,
    /// `relax_primary_to_th_eq` (`binary_job.defaults:136`); stored on
    /// `b% job` only (`binary/private/binary_job_ctrls_io.f90:158`).
    pub relax_primary_to_th_eq: bool,
    /// `log_Lnuc_div_L_for_relax_primary_to_th_eq` (`binary_job.defaults:137`).
    pub log_lnuc_div_l_for_relax_primary_to_th_eq: f64,
    /// `min_age_for_relax_primary_to_th_eq` in yr (`binary_job.defaults:138`).
    pub min_age_for_relax_primary_to_th_eq: f64,
    /// `max_steps_for_relax_primary_to_th_eq` (`binary_job.defaults:139`).
    pub max_steps_for_relax_primary_to_th_eq: i64,
    /// `no_history_during_relax_primary_to_th_eq` (`binary_job.defaults:140`).
    pub no_history_during_relax_primary_to_th_eq: bool,
    /// `reset_age_for_relax_primary_to_th_eq` (`binary_job.defaults:141`).
    pub reset_age_for_relax_primary_to_th_eq: bool,
    /// `tsync_for_relax_primary_to_th_eq` (`binary_job.defaults:142`).
    pub tsync_for_relax_primary_to_th_eq: f64,
    /// Change `model_twins_flag` on any run (`change_model_twins_flag`,
    /// `binary/private/run_binary_support.f90:919-922`).
    pub change_model_twins_flag: bool,
    /// Change `model_twins_flag` on the initial run (`change_initial_model_twins_flag`).
    pub change_initial_model_twins_flag: bool,
    /// Target value for `model_twins_flag` (`new_model_twins_flag`).
    pub new_model_twins_flag: bool,
    /// Headless `pgbinary_flag` (`binary_job.defaults:7`); stored by
    /// `store_binary_job_controls` (`binary_job_ctrls_io.f90:189`).
    pub pgbinary_flag: bool,

    // --- Output format and terminal controls (`binary_controls.defaults:119-174`) ---
    /// Fortran edit descriptor for real history values (`history_dbl_format`).
    pub history_dbl_format: String,
    /// Fortran edit descriptor for integer history values (`history_int_format`).
    pub history_int_format: String,
    /// Fortran edit descriptor for text history values (`history_txt_format`).
    pub history_txt_format: String,
    /// Terminal summary interval in models (`terminal_interval`).
    pub terminal_interval: i64,
    /// Terminal header frequency (`write_header_frequency`).
    pub write_header_frequency: i64,
    /// Extra file receiving the binary terminal output
    /// (`extra_binary_terminal_output_file`, opened by `do_one_binary_setup`,
    /// `binary/private/binary_ctrls_io.f90:247-254`).
    pub extra_binary_terminal_output_file: String,

    // --- Common-envelope controls (`binary_controls.defaults:1265-1443`) ---
    /// `CE_alpha`.
    pub ce_alpha: f64,
    /// `CE_alpha_th`.
    pub ce_alpha_th: f64,
    /// `CE_alpha_core`.
    pub ce_alpha_core: f64,
    /// `CE_mass_loss_rate_high` in $M_\odot\,\mathrm{yr}^{-1}$.
    pub ce_mass_loss_rate_high: f64,
    /// `CE_mass_loss_rate_low` in $M_\odot\,\mathrm{yr}^{-1}$.
    pub ce_mass_loss_rate_low: f64,
    /// `CE_rel_rlo_for_detachment`.
    pub ce_rel_rlo_for_detachment: f64,
    /// `CE_years_detached_to_terminate`.
    pub ce_years_detached_to_terminate: f64,
    /// Start a common envelope when the implicit transfer rate reaches
    /// `max_implicit_abs_mdot` (`CE_begin_at_max_implicit_abs_mdot`,
    /// `binary/private/binary_evolve.f90:491-496`).
    pub ce_begin_at_max_implicit_abs_mdot: bool,
    /// `CE_xa_diff_to_terminate`.
    pub ce_xa_diff_to_terminate: f64,
    /// `CE_terminate_when_core_overflows`.
    pub ce_terminate_when_core_overflows: bool,
    /// `CE_min_period_in_minutes`.
    pub ce_min_period_in_minutes: f64,
    /// `CE_energy_factor_HII_toHI`.
    pub ce_energy_factor_hii_tohi: f64,
    /// `CE_energy_factor_HeII_toHeI`.
    pub ce_energy_factor_heii_tohei: f64,
    /// `CE_energy_factor_HeIII_toHeII`.
    pub ce_energy_factor_heiii_toheii: f64,
    /// `CE_energy_factor_H2`.
    pub ce_energy_factor_h2: f64,
    /// `CE_fixed_lambda`.
    pub ce_fixed_lambda: f64,

    // --- `use_other_*` hook switches (`binary_controls.defaults:1492-1514`) ---
    /// `use_other_check_implicit_rlo` (`binary/private/binary_evolve.f90:413-417`).
    pub use_other_check_implicit_rlo: bool,
    /// `use_other_implicit_function_to_solve` (`binary/private/binary_mdot.f90:88-101`).
    pub use_other_implicit_function_to_solve: bool,
    /// `use_other_rlo_mdot` (`binary/private/binary_evolve.f90:424-436`).
    pub use_other_rlo_mdot: bool,
    /// `use_other_adjust_mdots` (`binary/private/binary_mdot.f90:443-449`).
    pub use_other_adjust_mdots: bool,
    /// `use_other_mdot_edd` (`binary/private/binary_mdot.f90`).
    pub use_other_mdot_edd: bool,
    /// `use_other_accreted_material_j` (`binary/private/binary_mdot.f90`).
    pub use_other_accreted_material_j: bool,
    /// `use_other_tsync` (`binary/private/binary_tides.f90`).
    pub use_other_tsync: bool,
    /// `use_other_sync_spin_to_orbit` (`binary/private/binary_tides.f90`).
    pub use_other_sync_spin_to_orbit: bool,
    /// `use_other_binary_wind_transfer` (`binary/private/binary_wind.f90`).
    pub use_other_binary_wind_transfer: bool,
    /// `use_other_edot_tidal` (`binary/private/binary_edot.f90:44-48`).
    pub use_other_edot_tidal: bool,
    /// `use_other_edot_enhance` (`binary/private/binary_edot.f90:64-68`).
    pub use_other_edot_enhance: bool,
    /// `use_other_extra_edot` (`binary/private/binary_edot.f90:83-91`).
    pub use_other_extra_edot: bool,
    /// `use_other_CE_init` (`binary/private/binary_ce.f90:59-62`).
    pub use_other_ce_init: bool,
    /// `use_other_CE_rlo_mdot` (`binary/private/binary_ce.f90`).
    pub use_other_ce_rlo_mdot: bool,
    /// `use_other_CE_binary_evolve_step` (`binary/private/binary_ce.f90`).
    pub use_other_ce_binary_evolve_step: bool,
    /// `use_other_CE_binary_finish_step` (`binary/private/binary_ce.f90`).
    pub use_other_ce_binary_finish_step: bool,

    // --- User controls for `run_binary_extras` (`binary_controls.defaults:1526-1529`) ---
    /// `x_ctrl(1:binary_num_x_ctrls)`, index `i` stored at `i - 1`.
    pub x_ctrl: Vec<f64>,
    /// `x_integer_ctrl(1:binary_num_x_ctrls)`.
    pub x_integer_ctrl: Vec<i64>,
    /// `x_logical_ctrl(1:binary_num_x_ctrls)`.
    pub x_logical_ctrl: Vec<bool>,
    /// `x_character_ctrl(1:binary_num_x_ctrls)`.
    pub x_character_ctrl: Vec<String>,
}

impl Default for BinaryInlistControls {
    fn default() -> Self {
        Self {
            inlist_names: [String::from("inlist1"), String::from("inlist2")],
            binary_history_columns_file: String::new(),
            evolve_both_stars: false,
            change_initial_ignore_rlof_flag: false,
            change_ignore_rlof_flag: false,
            new_ignore_rlof_flag: false,
            change_point_mass_i: false,
            change_initial_point_mass_i: false,
            new_point_mass_i: 0,
            change_m1: false,
            change_initial_m1: false,
            new_m1: 0.0,
            change_m2: false,
            change_initial_m2: false,
            new_m2: 0.0,
            change_separation_eccentricity: false,
            change_initial_separation_eccentricity: false,
            change_period_eccentricity: false,
            change_initial_period_eccentricity: false,
            new_separation: 0.0,
            new_period: 0.0,
            new_eccentricity: 0.0,
            log_directory: String::from("."),
            history_name: String::from("binary_history.data"),
            history_interval: 5,
            append_to_star_history: true,
            m1_msun: 1.0,
            m2_msun: 0.8,
            initial_period_in_days: 0.5,
            initial_separation_in_rsuns: 100.0,
            initial_eccentricity: 0.0,
            min_eccentricity: 0.0,
            max_eccentricity: 0.99,
            max_abs_edot_tidal: 1.0e-6,
            initial_bh_spin: 0.0,
            keep_donor_fixed: true,
            mdot_limit_donor_switch: 1.0e-20,
            mdot_scheme: String::from("Ritter"),
            max_tries_to_achieve: 20,
            solver_type: String::from("both"),
            implicit_scheme_tolerance: 1.0e-2,
            implicit_scheme_tiny_factor: 1.0e-6,
            initial_change_factor: 1.5,
            change_factor_fraction: 0.9,
            implicit_lambda: 0.25,
            max_change_factor: 1.5,
            min_change_factor: 1.05,
            num_tries_for_increase_change_factor: 20,
            change_factor_increase: 1.1,
            report_rlo_solver_progress: false,
            roche_min_mdot: 1.0e-16,
            min_mdot_for_implicit: 1.0e-16,
            max_implicit_abs_mdot: 1.0e99,
            starting_mdot: 1.0e-12,
            cur_mdot_frac: 0.5,
            max_explicit_abs_mdot: 1.0e-7,
            accretor_overflow_terminate: 0.0,
            terminate_if_initial_overflow: true,
            terminate_if_l2_overflow: false,
            mass_transfer_alpha: 0.0,
            mass_transfer_beta: 0.0,
            mass_transfer_delta: 0.0,
            mass_transfer_gamma: 0.0,
            limit_retention_by_mdot_edd: false,
            use_es_opacity_for_mdot_edd: true,
            use_this_for_mdot_edd_eta: -1.0,
            use_radiation_corrected_transfer_rate: false,
            use_this_for_mdot_edd: -1.0,
            do_enhance_wind_1: false,
            do_enhance_wind_2: false,
            tout_b_wind_1: 1.0e4,
            tout_b_wind_2: 1.0e4,
            do_wind_mass_transfer_1: false,
            do_wind_mass_transfer_2: false,
            wind_bh_alpha_1: 1.5,
            wind_bh_beta_1: 0.125,
            max_wind_transfer_fraction_1: 0.5,
            wind_bh_alpha_2: 1.5,
            wind_bh_beta_2: 0.125,
            max_wind_transfer_fraction_2: 0.5,
            do_jdot_gr: true,
            do_jdot_ml: true,
            do_jdot_ls: true,
            do_jdot_missing_wind: false,
            do_jdot_mb: true,
            include_accretor_mb: false,
            magnetic_braking_gamma: 3.0,
            keep_mb_on: false,
            jdot_mb_min_qconv_env: 1.0e-6,
            jdot_mb_max_qconv_env: 0.99,
            jdot_mb_max_qconv_core: 1.0e-2,
            jdot_mb_qlim_for_check_rad_core: 1.0e-3,
            jdot_mb_qlim_for_check_conv_env: 0.999,
            jdot_mb_scale_for_low_qconv_env: true,
            jdot_mb_mass_frac_for_scale: 0.02,
            jdot_multiplier: 1.0,
            do_j_accretion: false,
            do_tidal_sync: false,
            sync_type_1: String::from("Hut_conv"),
            sync_type_2: String::from("Hut_conv"),
            sync_mode_1: String::from("Uniform"),
            sync_mode_2: String::from("Uniform"),
            ftid_1: 1.0,
            ftid_2: 1.0,
            do_initial_orbit_sync_1: false,
            do_initial_orbit_sync_2: false,
            tidal_reduction: 2.0,
            do_tidal_circ: false,
            circ_type_1: String::from("Hut_conv"),
            circ_type_2: String::from("Hut_conv"),
            use_eccentricity_enhancement: false,
            max_abs_edot_enhance: 1.0e-6,
            anomaly_steps: 500,
            use_tidal_deformation: false,
            f_sync_switch_from_rot_defor: 0.8,
            f_sync_switch_width: 0.1,
            f_sync_switch_lim: 0.01,
            use_other_tidal_deformation_switch_function: false,
            photo_interval: 50,
            photo_digits: 3,
            photo_directory: String::from("photos"),
            use_other_jdot_gr: false,
            use_other_jdot_ml: false,
            use_other_jdot_ls: false,
            use_other_jdot_missing_wind: false,
            use_other_jdot_mb: false,
            use_other_extra_jdot: false,
            time_delta_coeff: 1.0,
            fm: 0.01,
            fm_hard: -1.0,
            fm_limit: 1.0e-3,
            fr: 0.10,
            fr_hard: -1.0,
            fr_limit: 1.0e-2,
            fr_dt_limit: 10.0,
            fj: 0.001,
            fj_hard: 0.01,
            fa: 0.01,
            fa_hard: 0.02,
            fe: 0.01,
            fe_hard: -1.0,
            fe_limit: 1.0e-1,
            fdm: 0.005,
            fdm_hard: 0.01,
            dt_softening_factor: 0.5,
            dt_reduction_factor_for_j: 0.1,
            varcontrol_case_a: -1.0,
            varcontrol_case_b: -1.0,
            varcontrol_ms: -1.0,
            varcontrol_post_ms: -1.0,
            accretion_powered_irradiation: false,
            col_depth_for_eps_extra: -1.0,
            use_accretor_luminosity_for_irrad: false,
            irrad_flux_at_std_distance: -1.0,
            std_distance_for_irradiation: -1.0,
            max_f_irr: 5.0e12,
            show_binary_log_description_at_start: true,
            warn_binary_extra: true,
            relax_primary_to_th_eq: false,
            log_lnuc_div_l_for_relax_primary_to_th_eq: 0.005,
            min_age_for_relax_primary_to_th_eq: 1.0e2,
            max_steps_for_relax_primary_to_th_eq: 1000,
            no_history_during_relax_primary_to_th_eq: true,
            reset_age_for_relax_primary_to_th_eq: true,
            tsync_for_relax_primary_to_th_eq: 1.0,
            change_model_twins_flag: false,
            change_initial_model_twins_flag: false,
            new_model_twins_flag: false,
            pgbinary_flag: false,
            history_dbl_format: String::from("(1pes32.16e3, 1x)"),
            history_int_format: String::from("(i32, 1x)"),
            history_txt_format: String::from("(a32, 1x)"),
            terminal_interval: 1,
            write_header_frequency: 10,
            extra_binary_terminal_output_file: String::new(),
            ce_alpha: 1.0,
            ce_alpha_th: 1.0,
            ce_alpha_core: 0.0,
            ce_mass_loss_rate_high: 1.0e-1,
            ce_mass_loss_rate_low: 1.0e-6,
            ce_rel_rlo_for_detachment: 0.02,
            ce_years_detached_to_terminate: 1.0e-1,
            ce_begin_at_max_implicit_abs_mdot: false,
            ce_xa_diff_to_terminate: 0.01,
            ce_terminate_when_core_overflows: true,
            ce_min_period_in_minutes: 5.0,
            ce_energy_factor_hii_tohi: 1.0,
            ce_energy_factor_heii_tohei: 1.0,
            ce_energy_factor_heiii_toheii: 1.0,
            ce_energy_factor_h2: 0.0,
            ce_fixed_lambda: -1.0,
            use_other_check_implicit_rlo: false,
            use_other_implicit_function_to_solve: false,
            use_other_rlo_mdot: false,
            use_other_adjust_mdots: false,
            use_other_mdot_edd: false,
            use_other_accreted_material_j: false,
            use_other_tsync: false,
            use_other_sync_spin_to_orbit: false,
            use_other_binary_wind_transfer: false,
            use_other_edot_tidal: false,
            use_other_edot_enhance: false,
            use_other_extra_edot: false,
            use_other_ce_init: false,
            use_other_ce_rlo_mdot: false,
            use_other_ce_binary_evolve_step: false,
            use_other_ce_binary_finish_step: false,
            x_ctrl: vec![0.0; BINARY_NUM_X_CTRLS],
            x_integer_ctrl: vec![0; BINARY_NUM_X_CTRLS],
            x_logical_ctrl: vec![false; BINARY_NUM_X_CTRLS],
            x_character_ctrl: vec![String::new(); BINARY_NUM_X_CTRLS],
        }
    }
}

impl BinaryInlistControls {
    /// Returns whether `&binary_job` enables `model_twins_flag`
    /// (`binary_evolve.f90:56-57`; `run_binary_support.f90:153-154`).
    #[must_use]
    pub const fn model_twins_requested(&self) -> bool {
        (self.change_initial_model_twins_flag || self.change_model_twins_flag)
            && self.new_model_twins_flag
    }

    /// Clamps `initial_bh_spin` to `[0, 1]` in place using MESA's two-branch
    /// test (`binary/private/binary_evolve.f90:144-150`) so `NaN` and `-0.0`
    /// pass through unchanged, printing the upstream notice when modified.
    ///
    /// Returns `(site_id, mesa_ref, old_value, new_value)` when clamped.
    pub(crate) fn clamp_initial_bh_spin(
        &mut self,
    ) -> Option<(&'static str, &'static str, f64, f64)> {
        #[allow(clippy::manual_clamp)]
        if self.initial_bh_spin < 0.0 {
            let old = self.initial_bh_spin;
            self.initial_bh_spin = 0.0;
            println!(
                " initial_bh_spin is smaller than zero. It has been set to zero."
            );
            Some((
                "binary_evolve:initial_bh_spin:l145",
                "binary/private/binary_evolve.f90:145",
                old,
                0.0,
            ))
        } else if self.initial_bh_spin > 1.0 {
            let old = self.initial_bh_spin;
            self.initial_bh_spin = 1.0;
            println!(
                " initial_bh_spin is larger than one. It has been set to one."
            );
            Some((
                "binary_evolve:initial_bh_spin:l148",
                "binary/private/binary_evolve.f90:148",
                old,
                1.0,
            ))
        } else {
            None
        }
    }
}

fn default_binary_photo_interval() -> i64 {
    50
}

fn default_binary_photo_digits() -> usize {
    3
}

fn default_binary_photo_directory() -> String {
    String::from("photos")
}

#[cfg(test)]
mod tests {
    use super::BinaryInlistControls;

    #[test]
    fn default_binary_and_job_controls_match_defaults() {
        let c = BinaryInlistControls::default();
        assert_eq!(
            c.inlist_names,
            [String::from("inlist1"), String::from("inlist2")]
        );
        assert!(!c.evolve_both_stars);
        assert_eq!(c.history_name, "binary_history.data");
        assert_eq!(c.history_interval, 5);
        assert!(c.append_to_star_history);
        assert_eq!(c.m1_msun, 1.0);
        assert_eq!(c.m2_msun, 0.8);
        assert_eq!(c.mdot_scheme, "Ritter");
        assert_eq!(c.max_tries_to_achieve, 20);
    }
}
