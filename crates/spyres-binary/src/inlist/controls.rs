// SPDX-License-Identifier: GPL-3.0-or-later
//! `&binary_job` and `&binary_controls` structs, defaults, and unported
//! driver-control checks (`binary/defaults/binary_{controls,job}.defaults`).

use spyres_star::StarError;

/// Parsed `&binary_job` and `&binary_controls` settings corresponding to
/// `binary/defaults/binary_job.defaults` and `binary_controls.defaults`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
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
    /// Initial dimensionless Kerr spin parameter (`initial_bh_spin`, clamped to `[0, 1]`).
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

    // --- Unported binary driver hook / CE switches (fail loudly when true) ---
    /// CE trigger (`CE_begin_at_max_implicit_abs_mdot`, unported).
    #[serde(default)]
    pub ce_begin_at_max_implicit_abs_mdot: bool,
    /// Enable custom `other_check_implicit_rlo` hook (unported).
    #[serde(default)]
    pub use_other_check_implicit_rlo: bool,
    /// Enable custom `other_implicit_function_to_solve` hook (unported).
    #[serde(default)]
    pub use_other_implicit_function_to_solve: bool,
    /// Enable custom `other_rlo_mdot` hook (`use_other_rlo_mdot`, unported).
    #[serde(default)]
    pub use_other_rlo_mdot: bool,
    /// Enable custom `other_adjust_mdots` hook (unported).
    #[serde(default)]
    pub use_other_adjust_mdots: bool,
    /// Enable custom `other_mdot_edd` hook (`use_other_mdot_edd`, unported).
    #[serde(default)]
    pub use_other_mdot_edd: bool,
    /// Enable custom `other_accreted_material_j` hook (unported).
    #[serde(default)]
    pub use_other_accreted_material_j: bool,
    /// Change `model_twins_flag` on any run (`change_model_twins_flag`, unported).
    #[serde(default)]
    pub change_model_twins_flag: bool,
    /// Change `model_twins_flag` on initial run (`change_initial_model_twins_flag`, unported).
    #[serde(default)]
    pub change_initial_model_twins_flag: bool,
    /// Target value for `model_twins_flag` (`new_model_twins_flag`, unported).
    #[serde(default)]
    pub new_model_twins_flag: bool,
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
            ce_begin_at_max_implicit_abs_mdot: false,
            use_other_check_implicit_rlo: false,
            use_other_implicit_function_to_solve: false,
            use_other_rlo_mdot: false,
            use_other_adjust_mdots: false,
            use_other_mdot_edd: false,
            use_other_accreted_material_j: false,
            change_model_twins_flag: false,
            change_initial_model_twins_flag: false,
            new_model_twins_flag: false,
        }
    }
}

/// Rejects unported common-envelope, twin-model, and binary `use_other_*`
/// driver controls when switched on (`CE_flag`,
/// `CE_begin_at_max_implicit_abs_mdot`, `model_twins_flag`,
/// `use_other_{check_implicit_rlo,implicit_function_to_solve,rlo_mdot,
/// adjust_mdots,mdot_edd,accreted_material_j}`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] identifying the unported control and
/// its upstream MESA `26.4.1` `file:line`.
pub fn ensure_no_unported_binary_driver_controls(
    ctrl: &BinaryInlistControls,
    ce_flag: bool,
) -> Result<(), StarError> {
    if ce_flag {
        return Err(StarError::InvalidInput(String::from(
            "CE_flag = true (run_binary_support.f90:389,417,498,511; \
             binary_mdot.f90:113,149) is not ported in spyres-binary",
        )));
    }
    if ctrl.model_twins_requested() {
        return Err(StarError::InvalidInput(String::from(
            "model_twins_flag = true (binary_evolve.f90:56-58,81-86; \
             run_binary_support.f90:153-154,919-922) is not ported in \
             spyres-binary",
        )));
    }
    for (flag, name, loc) in [
        (
            ctrl.ce_begin_at_max_implicit_abs_mdot,
            "CE_begin_at_max_implicit_abs_mdot",
            "binary_evolve.f90:492",
        ),
        (
            ctrl.use_other_check_implicit_rlo,
            "use_other_check_implicit_rlo",
            "binary_evolve.f90:413",
        ),
        (
            ctrl.use_other_implicit_function_to_solve,
            "use_other_implicit_function_to_solve",
            "binary_mdot.f90:88",
        ),
        (
            ctrl.use_other_rlo_mdot,
            "use_other_rlo_mdot",
            "binary_evolve.f90:429; binary_mdot.f90:102,163",
        ),
        (
            ctrl.use_other_adjust_mdots,
            "use_other_adjust_mdots",
            "binary_mdot.f90:504",
        ),
        (
            ctrl.use_other_mdot_edd,
            "use_other_mdot_edd",
            "binary_mdot.f90:518",
        ),
        (
            ctrl.use_other_accreted_material_j,
            "use_other_accreted_material_j",
            "binary_mdot.f90:565",
        ),
    ] {
        if flag {
            return Err(StarError::InvalidInput(format!(
                "{name} = true ({loc}) is not ported in spyres-binary"
            )));
        }
    }
    Ok(())
}

impl BinaryInlistControls {
    /// Returns whether `&binary_job` enables `model_twins_flag`
    /// (`binary_evolve.f90:56-57`; `run_binary_support.f90:153-154`).
    #[must_use]
    pub const fn model_twins_requested(&self) -> bool {
        (self.change_initial_model_twins_flag || self.change_model_twins_flag)
            && self.new_model_twins_flag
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
