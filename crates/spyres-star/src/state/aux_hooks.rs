// SPDX-License-Identifier: GPL-3.0-or-later
//! Step scalar history and runtime `other_*` hook traits/handles on
//! [`crate::StarModel`] (`star_data_step_work.inc` and `star/private/alloc.f90`).

/// Step outcome classification matching `s% result_reason`
/// (`star_data/public/star_data_def.inc:312-329`, `star/job/run_star_support.f90:254`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum ResultReason {
    /// `0`, the value `set_starting_star_data` gives a new star
    /// (`star/private/init.f90:755`) until its first step sets one; it has
    /// no `result_reason_str` entry (`star_data_def.inc:333`).
    Unset,
    /// Normal completion (`result_reason_normal = 1`, `:312`).
    #[default]
    Normal,
    /// Timestep reached zero (`dt_is_zero = 2`, `:313`).
    DtIsZero,
    /// Called routine returned non-zero error (`nonzero_ierr = 3`, `:315`).
    NonzeroIerr,
    /// Solver rejected trial model (`hydro_failed_to_converge = 4`, `:316`).
    HydroFailedToConverge,
    /// Adaptive mesh adjustment failed (`adjust_mesh_failed = 10`, `:322`).
    AdjustMeshFailed,
    /// Timestep or retry limit aborted step (`timestep_limits = 13`, `:325`).
    TimestepLimits,
    /// Exceeded `max_abs_rel_run_E_err` (`abs_rel_run_E_err = 16`, `:328`).
    AbsRelRunEErr,
    /// Multi-star forced stop (`forced_stop = 17`, `:329`).
    ForcedStop,
}

/// Per-step scalar history, solver/substep counters, and retry-hold state
/// consumed by [`crate::evolve::timestep_limits::timestep_controller`] and
/// [`crate::evolve::evolve`] (`star_data_step_work.inc`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StepHistoryScalars {
    /// Previous step effective temperature $T_{\mathrm{eff,old}}$ in K (`Teff_old`).
    pub teff_old: f64,
    /// Previous step surface luminosity $L_{\mathrm{surf,old}} / L_\odot$ (`L_surf_old`).
    pub l_surf_old: f64,
    /// Current step photospheric luminosity $L_{\mathrm{phot}} / L_\odot$ (`L_phot`),
    /// stored by [`crate::io::report::set_phot_info`] (`star_utils.f90:1110`).
    #[serde(default)]
    pub l_phot: f64,
    /// 0-based outermost cell of the iron core (`s% fe_core_k - 1`; `None`
    /// for upstream's `0`), stored by `do_report` through `get_core_info`
    /// (`star/private/report.f90:906, 1071-1120`) and read by
    /// `do_remove_fe_core` (`star/private/remove_shells.f90:586-587`).
    #[serde(default)]
    pub fe_core_k: Option<usize>,
    /// `s% star_mass`, `s% he_core_mass` and `s% co_core_mass` in
    /// $M_\odot$ as the last `do_report` stored them (`mstar/Msun` at
    /// `star/private/report.f90:231`, the core masses by `get_core_info`,
    /// `:906, 1029-1190`); `set_mdot` reads these stored values
    /// (`star/private/winds.f90:270-285`). The core masses start at `0`
    /// (`star/private/init.f90:706-707`).
    #[serde(default)]
    pub report_star_mass: f64,
    /// See [`Self::report_star_mass`].
    #[serde(default)]
    pub he_core_mass: f64,
    /// See [`Self::report_star_mass`].
    #[serde(default)]
    pub co_core_mass: f64,
    /// `s% fe_core_infall`, `s% non_fe_core_infall` and
    /// `s% non_fe_core_rebound` in $\mathrm{cm\,s^{-1}}$, stored by
    /// `do_report` (`star/private/report.f90:376-436`) and read by the history
    /// columns (`history.f90:2131-2136`) and the stopping checks
    /// (`do_one_utils.f90:1101-1121`).
    #[serde(default)]
    pub core_infall_rebound_cms: (f64, f64, f64),
    /// Previous step photospheric luminosity $L_{\mathrm{phot,old}} / L_\odot$ (`L_phot_old`),
    /// copied by `new_generation` (`evolve_support.f90:101`) or initialized on
    /// `doing_first_model_of_run` (`struct_burn_mix.f90:121-127`).
    #[serde(default)]
    pub l_phot_old: f64,
    /// Previous step mass-change rate $\dot{M}_{\mathrm{old}}$ in $\mathrm{g\,s^{-1}}$ (`mstar_dot_old`).
    pub mstar_dot_old: f64,
    /// Current step H-burning luminosity in $L_\odot$ (`power_h_burn`).
    #[serde(default = "default_neg_one")]
    pub power_h_burn: f64,
    /// Current step He-burning luminosity in $L_\odot$ (`power_he_burn`).
    #[serde(default = "default_neg_one")]
    pub power_he_burn: f64,
    /// Current step Z-burning luminosity in $L_\odot$ (`power_z_burn`).
    #[serde(default = "default_neg_one")]
    pub power_z_burn: f64,
    /// Current step photodisintegration luminosity in $L_\odot$ (`power_photo`).
    #[serde(default = "default_neg_one")]
    pub power_photo: f64,
    /// Current step total nuclear luminosity in $L_\odot$ (`power_nuc_burn`).
    #[serde(default = "default_neg_one")]
    pub power_nuc_burn: f64,
    /// Previous step H-burning luminosity in $L_\odot$ (`power_h_burn_old`).
    pub power_h_burn_old: f64,
    /// Previous step He-burning luminosity in $L_\odot$ (`power_he_burn_old`).
    pub power_he_burn_old: f64,
    /// Previous step Z-burning luminosity in $L_\odot$ (`power_z_burn_old`).
    pub power_z_burn_old: f64,
    /// Previous step photodisintegration luminosity in $L_\odot$ (`power_photo_old`).
    pub power_photo_old: f64,
    /// Previous step total nuclear luminosity in $L_\odot$ (`power_nuc_burn_old`).
    pub power_nuc_burn_old: f64,
    /// Current-step rotational mass-loss boost factor
    /// (`s% rotational_mdot_boost`), initialized to `0.0` and reset to `0.0`
    /// at every `do_step_part1` try (`star/private/evolve.f90:316`).
    pub rotational_mdot_boost_old: f64,
    /// Whether the previous step invoked the critical-rotation implicit wind limit (`was_in_implicit_wind_limit`).
    pub was_in_implicit_wind_limit: bool,
    /// Newton iterations used on the just-completed step (`num_solver_iterations`).
    pub last_solver_iterations: usize,
    /// Peak 1-zone burn substeps across zones on the current step (`burn_num_iters`).
    pub burn_max_num_substeps: usize,
    /// Element diffusion substeps taken on the current step (`num_diffusion_solver_steps`).
    pub num_diffusion_solver_steps: usize,
    /// Element diffusion solver iterations taken on the current step (`num_diffusion_solver_iters`).
    pub num_diffusion_solver_iters: usize,
    /// User integer scratch array (`s% ixtra`, `star_data_step_work.inc:956`).
    #[serde(default)]
    pub ixtra: [i32; 30],
    /// Previous-step user integer scratch array (`s% ixtra_old`, `:956`).
    #[serde(default)]
    pub ixtra_old: [i32; 30],
    /// User floating-point scratch array (`s% xtra`, `:957`).
    #[serde(default)]
    pub xtra: [f64; 30],
    /// Previous-step user floating-point scratch array (`s% xtra_old`, `:957`).
    #[serde(default)]
    pub xtra_old: [f64; 30],
    /// User logical scratch array (`s% lxtra`, `:958`).
    #[serde(default)]
    pub lxtra: [bool; 30],
    /// Previous-step user logical scratch array (`s% lxtra_old`, `:958`).
    #[serde(default)]
    pub lxtra_old: [bool; 30],
    /// Maximum substeps taken by `do_solve_omega_mix` on the current step (`num_rotation_solver_steps`).
    pub num_rotation_solver_steps: usize,
    /// Model-number ceiling below which $\Delta t$ is held non-increasing
    /// (`timestep_hold`): an integer that is `0` after
    /// `set_starting_star_data` (`star/private/init.f90:744`), `-111` on the
    /// first model of a run (`star/private/evolve.f90:370`) and `-100` after
    /// a relax (`star/private/relax.f90:4159`).
    pub timestep_hold: i64,
    /// Model number at which the most recent step retry occurred
    /// (`model_number_for_last_retry`): an integer that starts at `0`
    /// (`star/private/init.f90:508`) and is `-100` after a relax
    /// (`relax.f90:4160`).
    pub model_number_for_last_retry: i64,
    /// Step attempts, counted after every `do_step_part1`
    /// (`total_step_attempts`, `star/private/evolve.f90:72`).
    #[serde(default)]
    pub total_step_attempts: i64,
    /// Retries returned by `do_step_part1` or `do_step_part2`
    /// (`total_step_retries`, `star/private/evolve.f90:80, 485`).
    #[serde(default)]
    pub total_step_retries: i64,
    /// Redos returned by `do_step_part1` or `do_step_part2`
    /// (`total_step_redos`, `star/private/evolve.f90:76, 481`).
    #[serde(default)]
    pub total_step_redos: i64,
    /// Tries whose `do_step_part2` returned `keep_going` or `terminate`
    /// (`total_steps_finished`, `star/private/evolve.f90:489`).
    #[serde(default)]
    pub total_steps_finished: i64,
    /// Step attempts made while `doing_relax` (`total_relax_step_attempts`,
    /// `star/private/evolve.f90:74`).
    #[serde(default)]
    pub total_relax_step_attempts: i64,
    /// Retries while `doing_relax` (`total_relax_step_retries`,
    /// `star/private/evolve.f90:82, 487`).
    #[serde(default)]
    pub total_relax_step_retries: i64,
    /// Redos while `doing_relax` (`total_relax_step_redos`,
    /// `star/private/evolve.f90:78, 483`).
    #[serde(default)]
    pub total_relax_step_redos: i64,
    /// Finished tries while `doing_relax` (`total_relax_steps_finished`,
    /// `star/private/evolve.f90:491`).
    #[serde(default)]
    pub total_relax_steps_finished: i64,
    /// `dt_next` at the first model of the run in s (`initial_timestep`,
    /// `star/private/evolve.f90:366`; zeroed by `star/private/init.f90:753`).
    #[serde(default)]
    pub initial_timestep: f64,
    /// `L_center` at the first model of the run (`initial_L_center`,
    /// `star/private/evolve.f90:367`).
    #[serde(default)]
    pub initial_l_center: f64,
    /// `R_center` at the first model of the run in cm (`initial_R_center`,
    /// `star/private/evolve.f90:368`).
    #[serde(default)]
    pub initial_r_center: f64,
    /// `v_center` at the first model of the run in cm/s (`initial_v_center`,
    /// `star/private/evolve.f90:369`).
    #[serde(default)]
    pub initial_v_center: f64,
    /// Per-step global energy conservation residual in $\mathrm{erg}$ (`error_in_energy_conservation`).
    pub error_in_energy_conservation: f64,
    /// End-of-step total energy in $\mathrm{erg}$ (`total_energy_end`).
    pub total_energy_end: f64,
    /// End-of-step total internal energy in $\mathrm{erg}$ (`total_internal_energy_end`).
    pub total_internal_energy_end: f64,
    /// End-of-step total gravitational energy in $\mathrm{erg}$ (`total_gravitational_energy_end`).
    pub total_gravitational_energy_end: f64,
    /// End-of-step total radial kinetic energy in $\mathrm{erg}$ (`total_radial_kinetic_energy_end`).
    pub total_radial_kinetic_energy_end: f64,
    /// End-of-step total rotational kinetic energy in $\mathrm{erg}$ (`total_rotational_kinetic_energy_end`).
    pub total_rotational_kinetic_energy_end: f64,
    /// End-of-step total turbulent energy in $\mathrm{erg}$ (`total_turbulent_energy_end`).
    pub total_turbulent_energy_end: f64,
    /// Start-of-step (beginning of Phase 1, post-remesh) total energy in $\mathrm{erg}$ (`total_energy_old`).
    pub total_energy_old: f64,
    /// Start-of-step surface cell specific total energy in $\mathrm{erg\,g^{-1}}$ (`surface_cell_specific_total_energy_old`).
    pub surface_cell_specific_total_energy_old: f64,
    /// Whether initial-model total energy integrals have been captured (`have_initial_energy_integrals`, `photo_out.f90:70`).
    pub have_initial_energy_integrals: bool,
    /// Initial-model total internal energy in $\mathrm{erg}$
    /// (`total_internal_energy_initial`, `star_data_step_work.inc:1138`).
    #[serde(default)]
    pub total_internal_energy_initial: f64,
    /// Initial-model total gravitational energy in $\mathrm{erg}$
    /// (`total_gravitational_energy_initial`, `star_data_step_work.inc:1139`).
    #[serde(default)]
    pub total_gravitational_energy_initial: f64,
    /// Initial-model total radial kinetic energy in $\mathrm{erg}$
    /// (`total_radial_kinetic_energy_initial`, `star_data_step_work.inc:1140`).
    #[serde(default)]
    pub total_radial_kinetic_energy_initial: f64,
    /// Initial-model total rotational kinetic energy in $\mathrm{erg}$
    /// (`total_rotational_kinetic_energy_initial`, `star_data_step_work.inc:1142`).
    #[serde(default)]
    pub total_rotational_kinetic_energy_initial: f64,
    /// Initial-model total turbulent energy in $\mathrm{erg}$
    /// (`total_turbulent_energy_initial`, `star_data_step_work.inc:1141`).
    #[serde(default)]
    pub total_turbulent_energy_initial: f64,
    /// Initial-model total energy in $\mathrm{erg}$ (`total_energy_initial`, `photo_out.f90:70`).
    pub total_energy_initial: f64,
    /// Total energy before `do_adjust_mass` in $\mathrm{erg}$ (`total_energy_before_adjust_mass`, `adjust_mass.f90:89`).
    pub total_energy_before_adjust_mass: f64,
    /// Total internal energy after `do_adjust_mass` in $\mathrm{erg}$ (`total_internal_energy_after_adjust_mass`, `eps_mdot.f90:672`).
    pub total_internal_energy_after_adjust_mass: f64,
    /// Total gravitational energy after `do_adjust_mass` in $\mathrm{erg}$ (`total_gravitational_energy_after_adjust_mass`).
    pub total_gravitational_energy_after_adjust_mass: f64,
    /// Total radial kinetic energy after `do_adjust_mass` in $\mathrm{erg}$ (`total_radial_kinetic_energy_after_adjust_mass`).
    pub total_radial_kinetic_energy_after_adjust_mass: f64,
    /// Total rotational kinetic energy after `do_adjust_mass` in $\mathrm{erg}$ (`total_rotational_kinetic_energy_after_adjust_mass`).
    pub total_rotational_kinetic_energy_after_adjust_mass: f64,
    /// Total turbulent energy after `do_adjust_mass` in $\mathrm{erg}$ (`total_turbulent_energy_after_adjust_mass`).
    pub total_turbulent_energy_after_adjust_mass: f64,
    /// Total energy after `do_adjust_mass` in $\mathrm{erg}$ (`total_energy_after_adjust_mass`, `eps_mdot.f90:677`).
    pub total_energy_after_adjust_mass: f64,
    /// Net total-energy change across `do_adjust_mass` + `calculate_eps_mdot` in $\mathrm{erg}$ (`evolve.f90:600-603`).
    pub energy_change_from_do_adjust_mass_and_calculate_eps_mdot: f64,
    /// Surface acoustic work rate from mass change in $\mathrm{erg\,s^{-1}}$ (`mdot_acoustic_surface`, `eps_mdot.f90:614`).
    pub mdot_acoustic_surface: f64,
    /// Surface adiabatic leakage term from mass change (`mdot_adiabatic_surface`, `eps_mdot.f90:662`).
    pub mdot_adiabatic_surface: f64,
    /// Mechanical work power outward across the surface face in $\mathrm{erg\,s^{-1}}$ (`work_outward_at_surface`, `hydro_energy.f90:769, 872`).
    pub work_outward_at_surface: f64,
    /// Mechanical work power inward across the inner boundary in $\mathrm{erg\,s^{-1}}$ (`work_inward_at_center`, `hydro_energy.f90:177, 644`).
    pub work_inward_at_center: f64,
    /// Virial pressure integral `3 * sum(dm * Peos / rho)` in $\mathrm{erg}$ (`virial_thm_P_avg`, `evolve.f90:1173-1174`).
    pub virial_thm_p_avg: f64,
    /// Integrated gravothermal heating `dt * dot_product(dm, eps_grav)` in $\mathrm{erg}$ (`total_eps_grav`, `evolve.f90:1176`).
    pub total_eps_grav: f64,
    /// Integrated nuclear heating in $\mathrm{erg}$ (`total_nuclear_heating`, `evolve.f90:1220-1235`).
    pub total_nuclear_heating: f64,
    /// Integrated thermal neutrino cooling in $\mathrm{erg}$ (`total_non_nuc_neu_cooling`, `evolve.f90:1241-1242`).
    pub total_non_nuc_neu_cooling: f64,
    /// Integrated irradiation heating in $\mathrm{erg}$ (`total_irradiation_heating`, `evolve.f90:1243-1244`).
    pub total_irradiation_heating: f64,
    /// Integrated white-dwarf sedimentation heating in $\mathrm{erg}$ (`total_WD_sedimentation_heating`, `evolve.f90:1248-1251`).
    pub total_wd_sedimentation_heating: f64,
    /// Integrated extra heating in $\mathrm{erg}$ (`total_extra_heating`, `evolve.f90:1274`).
    pub total_extra_heating: f64,
    /// Total combined Phase 1 + Phase 2 energy sources and sinks in $\mathrm{erg}$ (`total_energy_sources_and_sinks`, `evolve.f90:1335-1336`).
    pub total_energy_sources_and_sinks: f64,
    /// Sum of unscaled per-cell energy equation residuals `sum(ergs_error(1:nz))` in $\mathrm{erg}$ (`tot_E_equ_err`, `hydro_energy.f90:114`, `history.f90:1908-1909`).
    pub tot_e_equ_err: f64,
    /// Whether operator-split burning was active on the most recent solve (`struct_burn_mix`).
    pub used_op_split_burn: bool,
    /// Previous accepted step cumulative energy error in $\mathrm{erg}$ for rollback on retry.
    pub cumulative_energy_error_old: f64,
    /// Start-of-step optical-depth-averaged Eddington luminosity in $\mathrm{erg\,s^{-1}}$ (`prev_Ledd`, `evolve.f90:1787`).
    pub prev_ledd: Option<f64>,
    /// Start-of-step central temperature in K (`starting_T_center`, `evolve.f90:1784`).
    pub starting_t_center: Option<f64>,
    /// Total angular momentum in $\mathrm{g\,cm^2\,s^{-1}}$ as last stored
    /// (`total_angular_momentum`, `star/private/star_utils.f90:1838-1846`):
    /// by `set_start_of_step_info` (`star/private/evolve.f90:1773`), at the
    /// end of a step (`evolve.f90:717`) and by `set_current_to_old`
    /// (`evolve_support.f90:166, 219`). `None` until first stored.
    #[serde(default)]
    pub total_angular_momentum: Option<f64>,
    /// `total_angular_momentum` stored by `new_generation`
    /// (`total_angular_momentum_old`, `star/private/evolve_support.f90:93`),
    /// in $\mathrm{g\,cm^2\,s^{-1}}$. `None` before the first `new_generation`.
    #[serde(default)]
    pub total_angular_momentum_old: Option<f64>,
    /// Super-Eddington wind rate $\dot{M}_{\mathrm{sEdd}} \ge 0$ in $\mathrm{g\,s^{-1}}$ (`super_eddington_wind_mdot`, `winds.f90:653`).
    pub super_eddington_wind_mdot: f64,
    /// Whether single-star RLO wind is active on the current step (`doing_rlo_wind`, `winds.f90:110`).
    pub doing_rlo_wind: bool,
    /// Explicit mass-change rate $\dot{M}_{\mathrm{explicit}}$ in $\mathrm{g\,s^{-1}}$ (`explicit_mstar_dot`, `winds.f90:304`).
    pub explicit_mstar_dot: f64,
    /// Evolutionary phase integer code (`phase_of_evolution`, `star_utils.f90:2910-2969`).
    pub phase_of_evolution: i32,
    /// Whether graded `max_age` timestep reduction is currently active (`using_revised_max_yr_dt`).
    pub using_revised_max_yr_dt: bool,
    /// Revised maximum timestep in years for graded `max_age` approach (`revised_max_yr_dt`).
    pub revised_max_yr_dt: f64,
    /// Whether asteroseismology overrides `max_years_for_timestep` (`astero_using_revised_max_yr_dt`).
    #[serde(default)]
    pub astero_using_revised_max_yr_dt: bool,
    /// Revised maximum timestep in years set by asteroseismology (`astero_revised_max_yr_dt`).
    #[serde(default)]
    pub astero_revised_max_yr_dt: f64,
    /// Whether an adaptive network adjustment updated `revised_net_name` (`using_revised_net_name`).
    #[serde(default)]
    pub using_revised_net_name: bool,
    /// Network name recorded by `check_adjust_net` (`revised_net_name`).
    #[serde(default)]
    pub revised_net_name: String,
    /// Saved `tau_factor` applied on photo restart (`force_tau_factor`, `photo_in.f90:95-99`).
    #[serde(default)]
    pub force_tau_factor: f64,
    /// Saved `Tsurf_factor` recorded by `.mod`/relax paths (`force_Tsurf_factor`, `photo_in.f90:101-105`).
    #[serde(default)]
    pub force_tsurf_factor: f64,
    /// Saved `opacity_factor` applied on photo restart (`force_opacity_factor`, `photo_in.f90:107-111`).
    #[serde(default)]
    pub force_opacity_factor: f64,
    /// Cumulative integrated extra heating in $\mathrm{erg}$ (`cumulative_extra_heating`).
    pub cumulative_extra_heating: f64,
    /// Canonical MESA `termination_code_str` set when `do_check_limits`
    /// terminates an accepted step inside `star_evolve_step_with_extras`
    /// (`star/job/run_star_support.f90:211-233`).
    #[serde(skip)]
    pub termination_code: Option<String>,
    /// Outcome classification of the most recent step (`s% result_reason`,
    /// `star_data_def.inc:312-329`, `run_star_support.f90:254`).
    #[serde(default)]
    pub result_reason: ResultReason,
    /// Upstream `need_to_update_history_now` (`star/private/evolve.f90:1942, 2325-2335`,
    /// `star/private/do_one_utils.f90:534`, `star/job/run_star_support.f90:785`),
    /// latched across `Redo`/`Retry` tries inside `step_loop` and cleared on
    /// write. Skipped in `FMPHOTO2` checkpoints because `photo_out.f90` omits it.
    #[serde(skip)]
    pub need_to_update_history_now: bool,
    /// Upstream `need_to_save_profiles_now` (`star/private/evolve.f90:1941,2318`,
    /// latched by `do_one_check_model` `star/private/do_one_utils.f90:1502-1539`
    /// across `Redo`/`Retry` tries inside `step_loop`).
    #[serde(skip)]
    pub need_to_save_profiles_now: bool,
    /// Upstream `save_profiles_model_priority` (`star/private/do_one_utils.f90:38-55`,
    /// `star/private/profile.f90:966,997`), defaulting to `1` (`delta_priority`).
    #[serde(skip)]
    pub save_profiles_model_priority: i32,
    /// Upstream `recent_log_header`, the model number of the last terminal
    /// header (`star/private/do_one_utils.f90:58-65`), `-1000` after
    /// `alloc_star_data` and `set_starting_star_data`
    /// (`star/private/init.f90:339, 733`).
    #[serde(default = "default_recent_log_header")]
    pub recent_log_header: i64,
    /// Upstream `just_wrote_terminal_header` (`star/private/do_one_utils.f90:58-65,
    /// 450`, `.false.` from `star/private/init.f90:547`).
    #[serde(skip)]
    pub just_wrote_terminal_header: bool,
    /// The model number at which history data were last gathered outside a
    /// history row, or `-1` before that: by a terminal summary with trace
    /// history values (`show_trace_history_values`,
    /// `star/private/do_one_utils.f90:469`) or by `pgstar` at the end of a
    /// step (`update_pgstar_data`, `star/private/pgstar_full.f90:1587,
    /// 1603-1608`). Both call `do_get_data_for_history_columns`, which sets
    /// `s% model_number_of_history_values` (`star/private/history.f90:493`)
    /// as a history row does.
    #[serde(skip, default = "default_history_data_model_number")]
    pub history_data_model_number: i64,
    /// Latest history row stored for `pgstar` (`s% pg% pgstar_hist% vals`,
    /// `star/private/pgstar_full.f90:1586-1610`,
    /// `star/private/history.f90:3283-3291`). Empty until `update_pgstar_data`
    /// captures a row (not stored in `.photo`).
    #[serde(skip)]
    pub pgstar_hist_vals: Vec<f64>,
    /// True if `species` or `nvar_hydro` changed (or `change_net` ran) since
    /// `prev_mesh_*` was captured at the start of the current step
    /// (`s% prev_mesh_species_or_nvar_hydro_changed`,
    /// `star/private/evolve.f90:1867,2193`, `alloc.f90:214`,
    /// `adjust_xyz.f90:160`; not stored in `.photo`).
    #[serde(skip)]
    pub prev_mesh_species_or_nvar_hydro_changed: bool,
    /// Count of extra profile columns stored on `StarModel` by `pgstar`
    /// (`s% num_extra_profile_cols`, `star/private/init.f90:654`,
    /// `pgstar_full.f90:1395-1409`, `rsp.f90:512-607`; not stored in `.photo`).
    #[serde(skip)]
    pub num_extra_profile_cols: usize,
    /// Names of stored extra profile columns (`s% extra_profile_col_names`,
    /// `star/private/pgstar_full.f90:1396-1409`; not stored in `.photo`).
    #[serde(skip)]
    pub extra_profile_col_names: Vec<String>,
    /// Zone values `[col][zone]` of stored extra profile columns
    /// (`s% extra_profile_col_vals`, `star/private/pgstar_full.f90:1396-1409`;
    /// not stored in `.photo`).
    #[serde(skip)]
    pub extra_profile_col_vals: Vec<Vec<f64>>,
    /// Where `extra_terminal_output_file` is resolved, set by the run driver
    /// that writes `LOGS` (upstream opens it relative to the working
    /// directory of the run, `star/private/do_one_utils.f90:120-122`). `None`
    /// writes no terminal copy.
    #[serde(skip)]
    pub terminal_output: Option<TerminalOutputTarget>,
    /// `dt_why_str(Tlim_binary)` as the binary module last set it
    /// (`binary/private/binary_timestep.f90:64-68`); `None` keeps
    /// `'binary'` (`star/private/star_private_def.f90:297`).
    #[serde(skip)]
    pub dt_why_str_binary: Option<String>,
    /// Effective `history_interval` override supplied by the active logs writer
    /// so `do_one_check_model` (`evolve.rs`) and `StarLogsWriter` share one source.
    #[serde(skip)]
    pub history_interval_override: Option<usize>,
    /// Unclipped next timestep $\Delta t_{\mathrm{next,unclipped}}$ in seconds
    /// captured before `max_age` clipping (`dt_next_unclipped`, `init.f90:558`,
    /// `evolve.f90:2055, 2077`, `write_model.f90:229`).
    #[serde(default = "default_neg_one")]
    pub dt_next_unclipped: f64,
    /// Cumulative `do_timestep_limits` limit selections per 1-based `Tlim_*` slot
    /// (`dt_why_count`, `timestep.f90:366`).
    #[serde(default = "default_dt_why_counts")]
    pub dt_why_count: Vec<usize>,
    /// Cumulative retry counts per 1-based `Tlim_*` slot (`dt_why_retry_count`,
    /// `timestep.f90:378`, `struct_burn_mix.f90:550, 587, 601`).
    #[serde(default = "default_dt_why_counts")]
    pub dt_why_retry_count: Vec<usize>,
    /// Timestep-limit culprit indices written by `check_dX`,
    /// `check_dX_nuc_drop` and `check_lgL_nuc_cat_change`
    /// (`star_data_step_work.inc:925-940,1014-1015`).
    #[serde(default)]
    pub tlim_diag: TlimDiagnostics,
    /// Profile slot number saved by a direct `star_lib_io::save_profile` call
    /// (for example from `astero`'s `save_best_info`), pending sync into
    /// `StarLogsWriter`'s photo filename words
    /// (`star/private/profile.f90:669, 706, 989, 1163-1184`,
    /// `star/private/photo_out.f90:95-98`).
    #[serde(default)]
    pub last_direct_saved_profile_number: Option<usize>,
}

/// Upstream 1-based culprit indices (species `j`, cell `k`, category) that
/// the timestep checks store for the terminal summary
/// (`star/private/do_one_utils.f90:390-409`). Values are kept exactly as
/// upstream integers, so `-1` and `0` sentinels are preserved.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct TlimDiagnostics {
    /// `s% Tlim_dX_species`.
    pub tlim_dx_species: i32,
    /// `s% Tlim_dX_cell`.
    pub tlim_dx_cell: i32,
    /// `s% Tlim_dX_div_X_species`.
    pub tlim_dx_div_x_species: i32,
    /// `s% Tlim_dX_div_X_cell`.
    pub tlim_dx_div_x_cell: i32,
    /// `s% Tlim_dXnuc_drop_species`.
    pub tlim_dxnuc_drop_species: i32,
    /// `s% Tlim_dXnuc_drop_cell`.
    pub tlim_dxnuc_drop_cell: i32,
    /// `s% dX_nuc_drop_max_j`.
    pub dx_nuc_drop_max_j: i32,
    /// `s% dX_nuc_drop_max_k`.
    pub dx_nuc_drop_max_k: i32,
    /// `s% Tlim_dlgL_nuc_category`.
    pub tlim_dlgl_nuc_category: i32,
    /// `s% Tlim_dlgL_nuc_cell`.
    pub tlim_dlgl_nuc_cell: i32,
    /// `s% Tlim_dt_div_min_dr_div_cs_cell`, written by `min_dr_div_cs`
    /// (`star/private/timestep.f90:2083`).
    pub tlim_dt_div_min_dr_div_cs_cell: i32,
}

const fn default_history_data_model_number() -> i64 {
    -1
}

const fn default_recent_log_header() -> i64 {
    -1000
}

/// The run directory and star id under which `extra_terminal_output_file` is
/// written (`star/private/do_one_utils.f90:116-132, 230-246, 300-304`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalOutputTarget {
    /// Directory the relative `extra_terminal_output_file` is resolved in.
    pub root: std::path::PathBuf,
    /// The star id printed at the start of each summary, `None` when the run
    /// has a single star (`how_many_allocated_star_ids() == 1`,
    /// `star/private/do_one_utils.f90:300-304`).
    pub star_id: Option<usize>,
}

const fn default_neg_one() -> f64 {
    -1.0
}

fn default_dt_why_counts() -> Vec<usize> {
    vec![0; crate::evolve::timestep::tlim::NUM_TLIM]
}

impl Default for StepHistoryScalars {
    fn default() -> Self {
        Self {
            teff_old: 0.0,
            l_surf_old: -1.0,
            l_phot: 0.0,
            fe_core_k: None,
            report_star_mass: 0.0,
            he_core_mass: 0.0,
            co_core_mass: 0.0,
            core_infall_rebound_cms: (0.0, 0.0, 0.0),
            l_phot_old: 0.0,
            mstar_dot_old: 0.0,
            power_h_burn: -1.0,
            power_he_burn: -1.0,
            power_z_burn: -1.0,
            power_photo: -1.0,
            power_nuc_burn: -1.0,
            power_h_burn_old: -1.0,
            power_he_burn_old: -1.0,
            power_z_burn_old: -1.0,
            power_photo_old: -1.0,
            power_nuc_burn_old: -1.0,
            rotational_mdot_boost_old: 0.0,
            was_in_implicit_wind_limit: false,
            last_solver_iterations: 0,
            burn_max_num_substeps: 0,
            num_diffusion_solver_steps: 0,
            num_diffusion_solver_iters: 0,
            ixtra: [0; 30],
            ixtra_old: [0; 30],
            xtra: [0.0; 30],
            xtra_old: [0.0; 30],
            lxtra: [false; 30],
            lxtra_old: [false; 30],
            num_rotation_solver_steps: 0,
            timestep_hold: 0,
            model_number_for_last_retry: 0,
            total_step_attempts: 0,
            total_step_retries: 0,
            total_step_redos: 0,
            total_steps_finished: 0,
            total_relax_step_attempts: 0,
            total_relax_step_retries: 0,
            total_relax_step_redos: 0,
            total_relax_steps_finished: 0,
            initial_timestep: 0.0,
            initial_l_center: 0.0,
            initial_r_center: 0.0,
            initial_v_center: 0.0,
            error_in_energy_conservation: 0.0,
            total_energy_end: 0.0,
            total_internal_energy_end: 0.0,
            total_gravitational_energy_end: 0.0,
            total_radial_kinetic_energy_end: 0.0,
            total_rotational_kinetic_energy_end: 0.0,
            total_turbulent_energy_end: 0.0,
            total_energy_old: 0.0,
            surface_cell_specific_total_energy_old: 0.0,
            have_initial_energy_integrals: false,
            total_internal_energy_initial: 0.0,
            total_gravitational_energy_initial: 0.0,
            total_radial_kinetic_energy_initial: 0.0,
            total_rotational_kinetic_energy_initial: 0.0,
            total_turbulent_energy_initial: 0.0,
            total_energy_initial: 0.0,
            total_energy_before_adjust_mass: 0.0,
            total_internal_energy_after_adjust_mass: 0.0,
            total_gravitational_energy_after_adjust_mass: 0.0,
            total_radial_kinetic_energy_after_adjust_mass: 0.0,
            total_rotational_kinetic_energy_after_adjust_mass: 0.0,
            total_turbulent_energy_after_adjust_mass: 0.0,
            total_energy_after_adjust_mass: 0.0,
            energy_change_from_do_adjust_mass_and_calculate_eps_mdot: 0.0,
            mdot_acoustic_surface: 0.0,
            mdot_adiabatic_surface: 0.0,
            work_outward_at_surface: 0.0,
            work_inward_at_center: 0.0,
            virial_thm_p_avg: 0.0,
            total_eps_grav: 0.0,
            total_nuclear_heating: 0.0,
            total_non_nuc_neu_cooling: 0.0,
            total_irradiation_heating: 0.0,
            total_wd_sedimentation_heating: 0.0,
            total_extra_heating: 0.0,
            total_energy_sources_and_sinks: 0.0,
            tot_e_equ_err: 0.0,
            used_op_split_burn: false,
            cumulative_energy_error_old: 0.0,
            prev_ledd: None,
            starting_t_center: None,
            total_angular_momentum: None,
            total_angular_momentum_old: None,
            super_eddington_wind_mdot: 0.0,
            doing_rlo_wind: false,
            explicit_mstar_dot: 0.0,
            // `alloc_star_data` sets `phase_starting` (1) and
            // `set_starting_star_data` then `0` (`star/private/init.f90:338, 734`).
            phase_of_evolution: 0,
            using_revised_max_yr_dt: false,
            revised_max_yr_dt: 0.0,
            astero_using_revised_max_yr_dt: false,
            astero_revised_max_yr_dt: 0.0,
            using_revised_net_name: false,
            revised_net_name: String::new(),
            force_tau_factor: 0.0,
            force_tsurf_factor: 0.0,
            force_opacity_factor: 0.0,
            cumulative_extra_heating: 0.0,
            termination_code: None,
            // `s% result_reason = 0` (`star/private/init.f90:755`).
            result_reason: ResultReason::Unset,
            need_to_update_history_now: false,
            need_to_save_profiles_now: false,
            // `set_starting_star_data` (`star/private/init.f90:761`).
            save_profiles_model_priority: 0,
            recent_log_header: default_recent_log_header(),
            just_wrote_terminal_header: false,
            history_data_model_number: default_history_data_model_number(),
            pgstar_hist_vals: Vec::new(),
            prev_mesh_species_or_nvar_hydro_changed: false,
            num_extra_profile_cols: 0,
            extra_profile_col_names: Vec::new(),
            extra_profile_col_vals: Vec::new(),
            terminal_output: None,
            dt_why_str_binary: None,
            history_interval_override: None,
            dt_next_unclipped: -1.0,
            dt_why_count: default_dt_why_counts(),
            dt_why_retry_count: default_dt_why_counts(),
            tlim_diag: TlimDiagnostics::default(),
            last_direct_saved_profile_number: None,
        }
    }
}

impl StepHistoryScalars {
    /// Captures the run's initial energy integrals on the first step before
    /// `have_initial_energy_integrals` is set
    /// (`star/private/evolve.f90:441-453`, `#867`).
    pub(crate) const fn record_initial_energy_integrals(
        &mut self,
        e_int: f64,
        e_grav: f64,
        e_kin: f64,
        e_rot: f64,
        e_turb: f64,
        e_tot: f64,
    ) {
        if !self.have_initial_energy_integrals {
            self.total_internal_energy_initial = e_int;
            self.total_gravitational_energy_initial = e_grav;
            self.total_radial_kinetic_energy_initial = e_kin;
            self.total_rotational_kinetic_energy_initial = e_rot;
            self.total_turbulent_energy_initial = e_turb;
            self.total_energy_initial = e_tot;
            self.have_initial_energy_integrals = true;
        }
    }

    /// Records one `do_timestep_limits` limit selection in `dt_why_count` for
    /// 1-based `tlim_idx` (`star/private/timestep.f90:366`).
    ///
    /// Upstream guards updates with `if (i_limit > 0)`, so index `0` is a
    /// no-op and indices past `NUM_TLIM` fail explicitly (`#169`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError::InvalidInput`] if `tlim_idx`
    /// exceeds `NUM_TLIM`.
    pub(crate) fn record_dt_why(
        &mut self,
        tlim_idx: usize,
    ) -> Result<(), crate::controls::StarError> {
        if tlim_idx == 0 {
            return Ok(());
        }
        let n = crate::evolve::timestep::tlim::NUM_TLIM;
        if tlim_idx > n {
            return Err(crate::controls::StarError::InvalidInput(format!(
                "record_dt_why: Tlim index {tlim_idx} exceeds {n} \
                 (star/private/timestep.f90:366; #169)"
            )));
        }
        if self.dt_why_count.len() < n {
            self.dt_why_count.resize(n, 0);
        }
        self.dt_why_count[tlim_idx - 1] += 1;
        Ok(())
    }

    /// Records one non-`keep_going` limit/solver exit in `dt_why_retry_count`
    /// for 1-based `tlim_idx` (`star/private/timestep.f90:378`,
    /// `struct_burn_mix.f90:550, 587, 601`).
    ///
    /// Upstream guards updates with `if (i_limit > 0)`, so index `0` is a
    /// no-op and indices past `NUM_TLIM` fail explicitly (`#169`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError::InvalidInput`] if `tlim_idx`
    /// exceeds `NUM_TLIM`.
    pub(crate) fn record_dt_why_retry(
        &mut self,
        tlim_idx: usize,
    ) -> Result<(), crate::controls::StarError> {
        if tlim_idx == 0 {
            return Ok(());
        }
        let n = crate::evolve::timestep::tlim::NUM_TLIM;
        if tlim_idx > n {
            return Err(crate::controls::StarError::InvalidInput(format!(
                "record_dt_why_retry: Tlim index {tlim_idx} exceeds {n} \
                 (star/private/timestep.f90:378; #169)"
            )));
        }
        if self.dt_why_retry_count.len() < n {
            self.dt_why_retry_count.resize(n, 0);
        }
        self.dt_why_retry_count[tlim_idx - 1] += 1;
        Ok(())
    }

    /// Zeros per-step `adjust_mass` and `calculate_eps_mdot` energy scalars.
    pub(crate) fn clear_adjust_mass_energy_fields(&mut self) {
        self.total_energy_before_adjust_mass = 0.0;
        self.total_internal_energy_after_adjust_mass = 0.0;
        self.total_gravitational_energy_after_adjust_mass = 0.0;
        self.total_radial_kinetic_energy_after_adjust_mass = 0.0;
        self.total_rotational_kinetic_energy_after_adjust_mass = 0.0;
        self.total_turbulent_energy_after_adjust_mass = 0.0;
        self.total_energy_after_adjust_mass = 0.0;
        self.energy_change_from_do_adjust_mass_and_calculate_eps_mdot = 0.0;
        self.mdot_acoustic_surface = 0.0;
        self.mdot_adiabatic_surface = 0.0;
    }
}

/// Shell-level binary Roche tidal distortion output supplied by an external
/// binary driver (`binary/private/binary_roche_deformation.f90`).
#[derive(Debug, Clone, Copy, Default)]
pub struct TidalShellDeformation {
    /// Tidal pressure distortion factor $f_P$.
    pub fp: f64,
    /// Logarithmic radius derivative $\partial f_P / \partial \ln r$.
    pub d_fp_dlnr: f64,
    /// Tidal temperature distortion factor $f_T$.
    pub ft: f64,
    /// Logarithmic radius derivative $\partial f_T / \partial \ln r$.
    pub d_ft_dlnr: f64,
    /// Tidal specific moment of inertia $i_{\mathrm{rot}}$ in $\mathrm{cm^2}$.
    pub i_rot: f64,
    /// Logarithmic radius derivative $\partial i_{\mathrm{rot}} / \partial \ln r$ in $\mathrm{cm^2}$.
    pub d_irot_dlnr: f64,
    /// Synchronicity blending weight $f_{\mathrm{switch}} \in [0, 1]$ (`1` = synchronous Roche, `0` = single-star).
    pub f_switch: f64,
}

/// Acyclic callback trait allowing `spyres-binary` to supply full Roche-lobe
/// tidal distortion factors $(f_P, f_T, i_{\mathrm{rot}})$ to `spyres-star`
/// (`use_tidal_deformation`).
pub trait TidalDeformationHook: Send + Sync {
    /// Evaluates the Roche tidal distortion and synchronicity blending factor
    /// at shell index `k` with volume-equivalent radius `r_cm` ($\mathrm{cm}$)
    /// and angular velocity `omega` ($\mathrm{rad\,s^{-1}}$).
    fn eval_shell(
        &self,
        k: usize,
        r_cm: f64,
        omega: f64,
    ) -> TidalShellDeformation;
}

/// Cloneable reference-counted handle wrapping a [`TidalDeformationHook`].
#[derive(Clone)]
pub struct TidalDeformationHandle(pub std::sync::Arc<dyn TidalDeformationHook>);

impl std::fmt::Debug for TidalDeformationHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TidalDeformationHandle(..)")
    }
}

/// Acyclic callback trait allowing `spyres-binary` (or custom Rust callers)
/// to populate `extra_jdot`, `extra_omegadot`, and implicit torque derivatives
/// inside `do_solve_omega_mix` (`binary_other_torque` /
/// `binary_other_torque_implicit` in `star/private/solve_omega_mix.f90:90-97,
/// 210-217`).
pub trait BinaryOtherTorqueHook: Send + Sync {
    /// Populates torque arrays on `model.aux` for the active step or Newton
    /// iteration.
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if torque evaluation fails.
    fn apply(
        &self,
        model: &mut crate::state::model::StarModel,
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping a [`BinaryOtherTorqueHook`].
#[derive(Clone)]
pub struct BinaryOtherTorqueHandle(
    pub std::sync::Arc<dyn BinaryOtherTorqueHook>,
);

impl BinaryOtherTorqueHandle {
    /// Wraps a [`BinaryOtherTorqueHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl BinaryOtherTorqueHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying torque hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn apply(
        &self,
        model: &mut crate::state::model::StarModel,
    ) -> Result<(), crate::controls::StarError> {
        self.0.apply(model)
    }
}

impl std::fmt::Debug for BinaryOtherTorqueHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BinaryOtherTorqueHandle(..)")
    }
}

/// Callback trait for custom convective overshooting profiles
/// (`other_overshooting_scheme` in `star/other/other_overshooting_scheme.f90`
/// and `star/private/overshoot.f90:177-178`).
///
/// Invoked when an active overshoot parameter set selects
/// `overshoot_scheme(j) = 'other'`.
pub trait OtherOvershootingSchemeHook: Send + Sync {
    /// Evaluates custom overshooting diffusivity `d_out`
    /// ($\mathrm{cm^2\,s^{-1}}$) and convective velocity `vc_out`
    /// ($\mathrm{cm\,s^{-1}}$) across zone faces for convective boundary `i`
    /// (`0`-based) and overshoot parameter set `j` (`0`-based).
    ///
    /// Returns `Ok(Some((k_a, k_b)))` with `0`-based inclusive loop bounds
    /// `(k_a, k_b)` when implemented, or `Ok(None)` to reproduce MESA's
    /// default `null_other_overshooting_scheme` (`ierr = -1`) failure.
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if custom overshooting evaluation
    /// fails.
    fn eval_overshooting(
        &self,
        model: &crate::state::model::StarModel,
        i: usize,
        j: usize,
        d_out: &mut [f64],
        vc_out: &mut [f64],
    ) -> Result<Option<(usize, usize)>, crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping an [`OtherOvershootingSchemeHook`].
#[derive(Clone)]
pub struct OtherOvershootingSchemeHandle(
    pub std::sync::Arc<dyn OtherOvershootingSchemeHook>,
);

impl OtherOvershootingSchemeHandle {
    /// Wraps an [`OtherOvershootingSchemeHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherOvershootingSchemeHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying custom overshooting hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn eval_overshooting(
        &self,
        model: &crate::state::model::StarModel,
        i: usize,
        j: usize,
        d_out: &mut [f64],
        vc_out: &mut [f64],
    ) -> Result<Option<(usize, usize)>, crate::controls::StarError> {
        self.0.eval_overshooting(model, i, j, d_out, vc_out)
    }
}

impl std::fmt::Debug for OtherOvershootingSchemeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherOvershootingSchemeHandle(..)")
    }
}

/// Callback trait for custom per-face `adjust_mlt_gradT_fraction` updates
/// (`other_adjust_mlt_gradT_fraction` in
/// `star/other/other_adjust_mlt_gradt_fraction.f90` and
/// `star/private/hydro_vars.f90:555-560`).
///
/// Invoked inside `set_hydro_vars` prior to MLT evaluation when
/// `okay_to_set_mixing_info`, `!doing_struct_burn_mix`, and `!rsp2_flag` hold.
pub trait OtherAdjustMltGradtFractionHook: Send + Sync {
    /// Updates `model.aux.mixing.adjust_mlt_gradt_fraction[..nz]` for the
    /// active step (`other_adjust_mlt_gradT_fraction`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the hook fails.
    fn apply(
        &self,
        model: &mut crate::state::model::StarModel,
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping an
/// [`OtherAdjustMltGradtFractionHook`].
#[derive(Clone)]
pub struct OtherAdjustMltGradtFractionHandle(
    pub std::sync::Arc<dyn OtherAdjustMltGradtFractionHook>,
);

impl OtherAdjustMltGradtFractionHandle {
    /// Wraps an [`OtherAdjustMltGradtFractionHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherAdjustMltGradtFractionHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying `adjust_mlt_gradT_fraction` hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn apply(
        &self,
        model: &mut crate::state::model::StarModel,
    ) -> Result<(), crate::controls::StarError> {
        self.0.apply(model)
    }
}

impl std::fmt::Debug for OtherAdjustMltGradtFractionHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherAdjustMltGradtFractionHandle(..)")
    }
}

/// Callback trait for `other_surface_PT`
/// (`star/other/other_surface_pt.f90`, interface in
/// `star_data/public/star_data_def.inc:964-975`), which
/// `set_Teff_info_for_eqns` calls in place of `get_surf_PT` when
/// `use_other_surface_PT` is set (`star/private/hydro_vars.f90:435-440`).
pub trait OtherSurfacePtHook: Send + Sync {
    /// Returns `lnT_surf`, `lnP_surf` and their partials with respect to `L`,
    /// `lnR`, `lnM` and `lnkap` (`call s% other_surface_PT(s% id,
    /// skip_partials, ...)`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the hook fails (`ierr /= 0`).
    fn eval(
        &self,
        model: &crate::state::model::StarModel,
        skip_partials: bool,
    ) -> Result<crate::state::model::SurfPt, crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping an [`OtherSurfacePtHook`].
#[derive(Clone)]
pub struct OtherSurfacePtHandle(pub std::sync::Arc<dyn OtherSurfacePtHook>);

impl OtherSurfacePtHandle {
    /// Wraps an [`OtherSurfacePtHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherSurfacePtHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn eval(
        &self,
        model: &crate::state::model::StarModel,
        skip_partials: bool,
    ) -> Result<crate::state::model::SurfPt, crate::controls::StarError> {
        self.0.eval(model, skip_partials)
    }
}

impl std::fmt::Debug for OtherSurfacePtHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherSurfacePtHandle(..)")
    }
}

/// Callback trait for the `other_*` hooks that `set_hydro_vars` calls with
/// only the star as argument: `other_cgrav` (`set_cgrav`,
/// `star/private/hydro_vars.f90:763-776`) and `other_alpha_mlt`
/// (`star/private/hydro_vars.f90:572-579`).
pub trait StarModelHook: Send + Sync {
    /// Updates the model in place (`call s% other_<name>(s% id, ierr)`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the hook fails (`ierr /= 0`).
    fn apply(
        &self,
        model: &mut crate::state::model::StarModel,
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping a [`StarModelHook`].
#[derive(Clone)]
pub struct StarModelHookHandle(pub std::sync::Arc<dyn StarModelHook>);

impl StarModelHookHandle {
    /// Wraps a [`StarModelHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl StarModelHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn apply(
        &self,
        model: &mut crate::state::model::StarModel,
    ) -> Result<(), crate::controls::StarError> {
        self.0.apply(model)
    }
}

impl std::fmt::Debug for StarModelHookHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StarModelHookHandle(..)")
    }
}

/// Callback trait for `other_before_struct_burn_mix(id, dt, res)`, which
/// `do_struct_burn_mix` calls before the structure, burn and mix solve when
/// `use_other_before_struct_burn_mix` is set
/// (`star/private/struct_burn_mix.f90:64-67`,
/// `star/other/other_before_struct_burn_mix.f90`).
pub trait OtherBeforeStructBurnMix: Send + Sync {
    /// Runs the hook for a step of `dt` seconds and returns its `res`
    /// (`keep_going`, `redo`, `retry` or `terminate`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the hook fails.
    fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        dt: f64,
    ) -> Result<
        crate::inlist::runner::ExtrasDirective,
        crate::controls::StarError,
    >;
}

/// Cloneable reference-counted handle wrapping an
/// [`OtherBeforeStructBurnMix`].
#[derive(Clone)]
pub struct OtherBeforeStructBurnMixHandle(
    pub std::sync::Arc<dyn OtherBeforeStructBurnMix>,
);

impl OtherBeforeStructBurnMixHandle {
    /// Wraps an [`OtherBeforeStructBurnMix`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherBeforeStructBurnMix + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        dt: f64,
    ) -> Result<
        crate::inlist::runner::ExtrasDirective,
        crate::controls::StarError,
    > {
        self.0.call(model, dt)
    }
}

impl std::fmt::Debug for OtherBeforeStructBurnMixHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherBeforeStructBurnMixHandle(..)")
    }
}

/// Callback trait for `other_after_struct_burn_mix(id, dt, res)`, which
/// `do_struct_burn_mix` calls after a converged solve and `do_mix_omega`
/// when `use_other_after_struct_burn_mix` is set; its `res` (`intent(out)`)
/// replaces the result of `do_mix_omega`
/// (`star/private/struct_burn_mix.f90:201-205`,
/// `star/other/other_after_struct_burn_mix.f90`).
pub trait OtherAfterStructBurnMix: Send + Sync {
    /// Runs the hook for a step of `dt` seconds and returns its `res`
    /// (`keep_going`, `redo`, `retry` or `terminate`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the hook fails.
    fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        dt: f64,
    ) -> Result<
        crate::inlist::runner::ExtrasDirective,
        crate::controls::StarError,
    >;
}

/// Cloneable reference-counted handle wrapping an
/// [`OtherAfterStructBurnMix`].
#[derive(Clone)]
pub struct OtherAfterStructBurnMixHandle(
    pub std::sync::Arc<dyn OtherAfterStructBurnMix>,
);

impl OtherAfterStructBurnMixHandle {
    /// Wraps an [`OtherAfterStructBurnMix`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherAfterStructBurnMix + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        dt: f64,
    ) -> Result<
        crate::inlist::runner::ExtrasDirective,
        crate::controls::StarError,
    > {
        self.0.call(model, dt)
    }
}

impl std::fmt::Debug for OtherAfterStructBurnMixHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherAfterStructBurnMixHandle(..)")
    }
}

/// Inputs of one `other_split_burn` call, which `burn1_zone` makes in place
/// of the one-zone burners when `use_other_split_burn` is set
/// (`star/private/struct_burn_mix.f90:1027-1052`,
/// `star/other/other_split_burn.f90`). The burn runs from `t = 0` to `dt`
/// at the cell's constant `log10_t`, `log10_rho` and `eta`
/// (`num_times = 1`, `times => null()`).
#[derive(Debug, Clone, Copy)]
pub struct OtherSplitBurnArgs<'a> {
    /// The star (`id`).
    pub model: &'a crate::state::model::StarModel,
    /// Zero-based cell index (upstream `k - 1`).
    pub k: usize,
    /// End time of the burn in seconds (`t_end = dt`; `t_start = 0`).
    pub dt: f64,
    /// Mass fractions at the start of the burn (`starting_x`, `species`).
    pub starting_x: &'a [f64],
    /// $\log_{10} T$ (`log10Ts_f1(1) = lnT(k)/ln10`).
    pub log10_t: f64,
    /// $\log_{10} \rho$ (`log10Rhos_f1(1) = lnd(k)/ln10`).
    pub log10_rho: f64,
    /// Electron degeneracy parameter (`etas_f1(1) = eta(k)`).
    pub eta: f64,
    /// Screening mode (`get_screening_mode`).
    pub screening_mode: spyres_rates::ScreeningMode,
    /// First trial step (`stptry = 0`).
    pub stptry: f64,
    /// `burn_steps_hard_limit`.
    pub max_steps: usize,
    /// `op_split_burn_eps`.
    pub eps: f64,
    /// `op_split_burn_odescal`.
    pub odescal: f64,
    /// `eps_nuc_categories(:,k)` on entry (`intent(inout)`).
    pub eps_nuc_categories: [f64; spyres_chem::NUM_CATEGORIES],
}

/// Results of one `other_split_burn` call (`star/other/other_split_burn.f90`).
#[derive(Debug, Clone)]
pub struct OtherSplitBurnOut {
    /// `ending_x` (`species`), stored in `xa(:,k)`.
    pub ending_x: Vec<f64>,
    /// `eps_nuc_categories(:,k)`.
    pub eps_nuc_categories: [f64; spyres_chem::NUM_CATEGORIES],
    /// `avg_eps_nuc` in erg/g/s.
    pub avg_eps_nuc: f64,
    /// `eps_neu_total` in erg/g/s.
    pub eps_neu_total: f64,
    /// `naccpt`, stored in `burn_num_iters(k)`.
    pub naccpt: usize,
}

/// Callback trait for `other_split_burn`
/// (`star/private/struct_burn_mix.f90:1027-1052`).
pub trait OtherSplitBurn: Send + Sync {
    /// Burns one cell.
    ///
    /// # Errors
    /// A non-zero upstream `ierr`.
    fn call(
        &self,
        args: &OtherSplitBurnArgs<'_>,
    ) -> Result<OtherSplitBurnOut, crate::controls::StarError>;
}

/// Cloneable handle on an installed `other_split_burn` routine.
#[derive(Clone)]
pub struct OtherSplitBurnHandle(pub std::sync::Arc<dyn OtherSplitBurn>);

impl OtherSplitBurnHandle {
    /// Wraps an [`OtherSplitBurn`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherSplitBurn + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherSplitBurnHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherSplitBurnHandle(..)")
    }
}

/// Callback trait for `other_after_solver_setmatrix(id, ierr)` called right
/// after `eval_equations` inside `do_equations` (`star/private/star_solver.f90:718`,
/// `star/other/other_after_solver_setmatrix.f90:26-30`).
pub trait OtherAfterSolverSetmatrix: Send + Sync {
    /// Inspects or modifies `model` and the assembled [`crate::hydro::eqns::HenyeySystem`]
    /// right after equation and Jacobian evaluation.
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the hook fails (`ierr /= 0`).
    fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        sys: &mut crate::hydro::eqns::HenyeySystem,
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping an [`OtherAfterSolverSetmatrix`].
#[derive(Clone)]
pub struct OtherAfterSolverSetmatrixHandle(
    pub std::sync::Arc<dyn OtherAfterSolverSetmatrix>,
);

impl OtherAfterSolverSetmatrixHandle {
    /// Wraps an [`OtherAfterSolverSetmatrix`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherAfterSolverSetmatrix + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        sys: &mut crate::hydro::eqns::HenyeySystem,
    ) -> Result<(), crate::controls::StarError> {
        self.0.call(model, sys)
    }
}

impl std::fmt::Debug for OtherAfterSolverSetmatrixHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherAfterSolverSetmatrixHandle(..)")
    }
}

/// Callback trait for `other_solver_monitor(id, iter, passed_tol_tests, ...)`
/// called at the end of each Newton iteration when `use_other_solver_monitor`
/// is true (`star/private/star_solver.f90:597-607`,
/// `star/other/other_solver_monitor.f90:30-45`).
pub trait OtherSolverMonitor: Send + Sync {
    /// Observes solver progress for iteration `iter`; returning `Err` aborts
    /// the iteration loop via `oops('other_solver_monitor')`. The upstream
    /// hook returns a nonzero `ierr`, which `do_solver` prints
    /// (`star/private/struct_burn_mix.f90:571-578`): a hook that aborts
    /// stores that code as `model.aux.solver_ierr =
    /// Some(SolverIerr::Known(code))` before returning `Err`; without it the
    /// step stops with an explicit error.
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the monitor requests abort (`ierr /= 0`).
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        iter: usize,
        passed_tol_tests: bool,
        correction_norm: f64,
        max_correction: f64,
        residual_norm: f64,
        max_residual: f64,
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping an [`OtherSolverMonitor`].
#[derive(Clone)]
pub struct OtherSolverMonitorHandle(pub std::sync::Arc<dyn OtherSolverMonitor>);

impl OtherSolverMonitorHandle {
    /// Wraps an [`OtherSolverMonitor`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherSolverMonitor + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        iter: usize,
        passed_tol_tests: bool,
        correction_norm: f64,
        max_correction: f64,
        residual_norm: f64,
        max_residual: f64,
    ) -> Result<(), crate::controls::StarError> {
        self.0.call(
            model,
            iter,
            passed_tol_tests,
            correction_norm,
            max_correction,
            residual_norm,
            max_residual,
        )
    }
}

impl std::fmt::Debug for OtherSolverMonitorHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherSolverMonitorHandle(..)")
    }
}

/// Callback trait for `other_j_for_adjust_J_lost(id, starting_j_rot_surf,
/// j_for_mass_loss, ierr)`, which `adjust_J_lost` calls when
/// `use_other_j_for_adjust_J_lost` is set
/// (`star/private/adjust_mass.f90:1497-1506`,
/// `star/other/other_j_for_adjust_j_lost.f90`).
pub trait OtherJForAdjustJLost: Send + Sync {
    /// Returns the specific angular momentum `j_for_mass_loss`
    /// ($\mathrm{cm^2\,s^{-1}}$) carried by the lost mass, given the surface
    /// `starting_j_rot_surf` before the mass change.
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the hook fails (`ierr /= 0`).
    fn eval(
        &self,
        model: &crate::state::model::StarModel,
        starting_j_rot_surf: f64,
    ) -> Result<f64, crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping an [`OtherJForAdjustJLost`].
#[derive(Clone)]
pub struct OtherJForAdjustJLostHandle(
    pub std::sync::Arc<dyn OtherJForAdjustJLost>,
);

impl OtherJForAdjustJLostHandle {
    /// Wraps an [`OtherJForAdjustJLost`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherJForAdjustJLost + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn eval(
        &self,
        model: &crate::state::model::StarModel,
        starting_j_rot_surf: f64,
    ) -> Result<f64, crate::controls::StarError> {
        self.0.eval(model, starting_j_rot_surf)
    }
}

impl std::fmt::Debug for OtherJForAdjustJLostHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherJForAdjustJLostHandle(..)")
    }
}

/// Callback trait for `other_close_gaps(id, mix_type, min_gap, ierr)`, which
/// `close_convection_gaps`, `close_thermohaline_gaps` and
/// `close_semiconvection_gaps` call in place of `close_gaps` when
/// `use_other_close_gaps` is set (`star/private/mix_info.f90:1079-1109`).
pub trait OtherCloseGapsHook: Send + Sync {
    /// Closes gaps of `mix_type` narrower than `min_gap` pressure scale
    /// heights.
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] if the hook fails (`ierr /= 0`).
    fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        mix_type: spyres_const::MixingType,
        min_gap: f64,
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable reference-counted handle wrapping an [`OtherCloseGapsHook`].
#[derive(Clone)]
pub struct OtherCloseGapsHandle(pub std::sync::Arc<dyn OtherCloseGapsHook>);

impl OtherCloseGapsHandle {
    /// Wraps an [`OtherCloseGapsHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherCloseGapsHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }

    /// Invokes the underlying hook.
    ///
    /// # Errors
    /// Propagates any [`crate::controls::StarError`] returned by the hook.
    pub fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        mix_type: spyres_const::MixingType,
        min_gap: f64,
    ) -> Result<(), crate::controls::StarError> {
        self.0.call(model, mix_type, min_gap)
    }
}

impl std::fmt::Debug for OtherCloseGapsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherCloseGapsHandle(..)")
    }
}

/// The arguments of one `other_mlt_results` call
/// (`star/private/turb_support.f90:176-181`), with upstream's
/// `auto_diff_real_star_order1` face values.
#[derive(Debug, Clone, Copy)]
pub struct OtherMltResultsArgs {
    /// Zero-based face index (upstream `k + 1`).
    pub k: usize,
    /// `MLT_option`.
    pub mlt_option: spyres_turb::MltOption,
    /// Face radius `r` (time-centred with `include_mlt_in_velocity_time_centering`).
    pub r: crate::state::star_ad::StarAdOrder1,
    /// Face luminosity `L`.
    pub l: crate::state::star_ad::StarAdOrder1,
    /// Face temperature `T`.
    pub t: crate::state::star_ad::StarAdOrder1,
    /// Face pressure `P`.
    pub p: crate::state::star_ad::StarAdOrder1,
    /// Face opacity.
    pub opacity: crate::state::star_ad::StarAdOrder1,
    /// Face density.
    pub rho: crate::state::star_ad::StarAdOrder1,
    /// `dV = 1/rho - 1/rho_start` at the face.
    pub dv: crate::state::star_ad::StarAdOrder1,
    /// Face `chiRho`.
    pub chi_rho: crate::state::star_ad::StarAdOrder1,
    /// Face `chiT`.
    pub chi_t: crate::state::star_ad::StarAdOrder1,
    /// Face `Cp`.
    pub cp: crate::state::star_ad::StarAdOrder1,
    /// `gradr` (`gradr_in`, before any starspot tweak).
    pub gradr: crate::state::star_ad::StarAdOrder1,
    /// Face `grada`.
    pub grada: crate::state::star_ad::StarAdOrder1,
    /// Face scale height.
    pub scale_height: crate::state::star_ad::StarAdOrder1,
    /// `dominant_iso_for_thermohaline(k)`.
    pub iso: usize,
    /// `XH1 = xa(net_iso(ih1), k)`.
    pub xh1: f64,
    /// `cgrav(k)`.
    pub cgrav: f64,
    /// `m_grav(k)`.
    pub m: f64,
    /// `gradL_composition_term`.
    pub gradl_composition_term: f64,
    /// `mixing_length_alpha`.
    pub mixing_length_alpha: f64,
    /// `alpha_semiconvection`.
    pub alpha_semiconvection: f64,
    /// `thermohaline_coeff`.
    pub thermohaline_coeff: f64,
    /// Face specific energy.
    pub energy: crate::state::star_ad::StarAdOrder1,
}

/// Callback trait for `other_mlt_results`, which `do1_mlt_eval` calls in
/// place of `Get_results` when `use_other_mlt_results` is set
/// (`star/private/turb_support.f90:176-181`).
pub trait OtherMltResultsHook: Send + Sync {
    /// Returns `(mixing_type, gradT, Y_face, mlt_vc, D, Gamma)`.
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError`] for a non-zero upstream `ierr`.
    fn call(
        &self,
        model: &crate::state::model::StarModel,
        args: &OtherMltResultsArgs,
    ) -> Result<
        spyres_turb::TurbOutput<crate::state::star_ad::StarAdOrder1>,
        crate::controls::StarError,
    >;
}

/// Cloneable handle on an installed `other_mlt_results` routine.
#[derive(Clone)]
pub struct OtherMltResultsHandle(pub std::sync::Arc<dyn OtherMltResultsHook>);

impl OtherMltResultsHandle {
    /// Wraps an [`OtherMltResultsHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherMltResultsHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherMltResultsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherMltResultsHandle(..)")
    }
}

/// Callback trait for `other_eval_i_rot`, which `set1_i_rot` calls in place
/// of `eval_i_rot` when `use_other_eval_i_rot` is set
/// (`star/private/hydro_rotation.f90:325-326`). Upstream passes no `ierr`.
pub trait OtherEvalIRotHook: Send + Sync {
    /// Returns `s% i_rot(k)` (cm^2) for face `k`, radius `r` (cm) and
    /// `w_div_w_crit_roche`.
    fn call(
        &self,
        model: &crate::state::model::StarModel,
        k: usize,
        r: f64,
        w_div_w_crit_roche: f64,
    ) -> crate::state::star_ad::StarAdOrder1;
}

/// Cloneable handle on an installed `other_eval_i_rot` routine.
#[derive(Clone)]
pub struct OtherEvalIRotHandle(pub std::sync::Arc<dyn OtherEvalIRotHook>);

impl OtherEvalIRotHandle {
    /// Wraps an [`OtherEvalIRotHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherEvalIRotHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherEvalIRotHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherEvalIRotHandle(..)")
    }
}

/// Outputs of `other_eval_fp_ft`: `fp_rot(k)`, `ft_rot(k)`, `r_polar(k)` and
/// `r_equatorial(k)` (cm).
#[derive(Debug, Clone, Copy)]
pub struct OtherEvalFpFtOut {
    /// `s% fp_rot(k)`.
    pub fp: crate::state::star_ad::StarAdOrder1,
    /// `s% ft_rot(k)`.
    pub ft: crate::state::star_ad::StarAdOrder1,
    /// `s% r_polar(k)` in cm.
    pub r_polar: f64,
    /// `s% r_equatorial(k)` in cm.
    pub r_equatorial: f64,
}

/// Callback trait for `other_eval_fp_ft`, which `set_rotation_info` calls in
/// place of `eval_fp_ft` when `use_other_eval_fp_ft` is set, with arguments
/// `(id, k, m(k), r(k), rho(k), omega(k), ...)`
/// (`star/private/hydro_rotation.f90:552-555`).
pub trait OtherEvalFpFtHook: Send + Sync {
    /// Returns the new values; `r_polar` and `r_equatorial` arrive holding
    /// the stored values (`intent(inout)`).
    ///
    /// # Errors
    /// A non-zero upstream `ierr`. `set_rotation_info` discards it, as
    /// upstream's OpenMP-private `ierr` does, and keeps the stored values.
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        model: &crate::state::model::StarModel,
        k: usize,
        xm: f64,
        r: f64,
        rho: f64,
        aw: f64,
        r_polar: f64,
        r_equatorial: f64,
    ) -> Result<OtherEvalFpFtOut, crate::controls::StarError>;
}

/// Cloneable handle on an installed `other_eval_fp_ft` routine.
#[derive(Clone)]
pub struct OtherEvalFpFtHandle(pub std::sync::Arc<dyn OtherEvalFpFtHook>);

impl OtherEvalFpFtHandle {
    /// Wraps an [`OtherEvalFpFtHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherEvalFpFtHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherEvalFpFtHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherEvalFpFtHandle(..)")
    }
}

/// Callback trait for `other_eps_grav`, invoked per zone after the standard
/// gravitational-energy evaluation when `use_other_eps_grav` is set
/// (`star/private/eps_grav.f90:60-64`).
pub trait OtherEpsGravHook: Send + Sync {
    /// Adjusts `model.eps_grav_ad[k]` (or auxiliary fields) for 0-based zone `k`
    /// and timestep `dt` (s).
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        k: usize,
        dt: f64,
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable handle on an installed `other_eps_grav` routine.
#[derive(Clone)]
pub struct OtherEpsGravHandle(pub std::sync::Arc<dyn OtherEpsGravHook>);

impl OtherEpsGravHandle {
    /// Wraps an [`OtherEpsGravHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherEpsGravHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherEpsGravHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherEpsGravHandle(..)")
    }
}

/// Arguments passed to an installed `other_astero_freq_corr` hook
/// (`astero/private/astero_support.f90:1276-1279`).
pub struct OtherAsteroFreqCorrArgs<'a> {
    /// Active stellar model.
    pub model: &'a crate::state::model::StarModel,
    /// Whether only radial (`l = 0`) modes are being corrected.
    pub radial_only: bool,
    /// Uncorrected model frequencies (microHz).
    pub model_freqs: &'a [f64],
    /// Mode inertias matching `model_freqs`.
    pub model_inertias: &'a [f64],
    /// Observed target frequencies (microHz).
    pub freq_target: &'a [f64],
    /// Observed frequency uncertainties (microHz).
    pub freq_sigma: &'a [f64],
    /// Observed large frequency separation (microHz).
    pub dnu_obs: f64,
    /// Observed `nu_max` (microHz).
    pub numax_obs: f64,
    /// Model `nu_max` (microHz).
    pub nu_max_uhz: f64,
    /// Current model `delta_nu` (microHz).
    pub delta_nu_uhz: f64,
}

/// Outputs produced by an installed `other_astero_freq_corr` hook
/// (`astero/private/astero_support.f90:1276-1279`).
#[derive(Debug, Clone)]
pub struct OtherAsteroFreqCorrOut {
    /// Corrected model frequencies (microHz), matching `model_freqs.len()`.
    pub corrected: Vec<f64>,
    /// Surface-correction ratio `a_div_r`.
    pub a_div_r: f64,
    /// Surface-correction exponent `correction_r`.
    pub correction_r: f64,
    /// First reported surface-correction coefficient (`surf_coef1`).
    pub surf_coef1: f64,
    /// Second reported surface-correction coefficient (`surf_coef2`).
    pub surf_coef2: f64,
    /// Updated model `delta_nu` (microHz).
    pub delta_nu_uhz: f64,
}

/// Callback trait for `other_astero_freq_corr`
/// (`astero/private/astero_support.f90:1276-1279`).
pub trait OtherAsteroFreqCorrHook: Send + Sync {
    /// Computes corrected frequencies and surface-correction coefficients.
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    fn call(
        &self,
        args: &OtherAsteroFreqCorrArgs<'_>,
    ) -> Result<OtherAsteroFreqCorrOut, crate::controls::StarError>;
}

/// Cloneable handle on an installed `other_astero_freq_corr` routine.
#[derive(Clone)]
pub struct OtherAsteroFreqCorrHandle(
    pub std::sync::Arc<dyn OtherAsteroFreqCorrHook>,
);

impl OtherAsteroFreqCorrHandle {
    /// Wraps an [`OtherAsteroFreqCorrHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherAsteroFreqCorrHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherAsteroFreqCorrHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherAsteroFreqCorrHandle(..)")
    }
}

/// Callback trait for `other_diffusion_factor`
/// (`star/private/element_diffusion.f90:95-101`).
pub trait OtherDiffusionFactorHook: Send + Sync {
    /// Populates `extra_diffusion_factor` (length >= `num_classes * nz`).
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    fn call(
        &self,
        model: &crate::state::model::StarModel,
        extra_diffusion_factor: &mut [f64],
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable handle on an installed `other_diffusion_factor` routine.
#[derive(Clone)]
pub struct OtherDiffusionFactorHandle(
    pub std::sync::Arc<dyn OtherDiffusionFactorHook>,
);

impl OtherDiffusionFactorHandle {
    /// Wraps an [`OtherDiffusionFactorHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherDiffusionFactorHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherDiffusionFactorHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherDiffusionFactorHandle(..)")
    }
}

/// Callback trait for `other_diffusion`
/// (`star/private/element_diffusion.f90:103-108`).
pub trait OtherDiffusionHook: Send + Sync {
    /// Replaces element diffusion for timestep `dt` (s).
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    fn call(
        &self,
        model: &mut crate::state::model::StarModel,
        dt: f64,
    ) -> Result<(), crate::controls::StarError>;
}

/// Cloneable handle on an installed `other_diffusion` routine.
#[derive(Clone)]
pub struct OtherDiffusionHandle(pub std::sync::Arc<dyn OtherDiffusionHook>);

impl OtherDiffusionHandle {
    /// Wraps an [`OtherDiffusionHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherDiffusionHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherDiffusionHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherDiffusionHandle(..)")
    }
}

/// Read-only inputs passed to `other_diffusion_coefficients`
/// (`star/private/diffusion_support.f90:427-430`).
pub struct OtherDiffusionCoefficientsArgs<'a> {
    /// 0-based zone index (`k - 1`).
    pub k: usize,
    /// Number of ion diffusion classes.
    pub nc: usize,
    /// Total number of species including electrons (`nc + 1`).
    pub m: usize,
    /// Mass density (g cm^-3).
    pub rho: f64,
    /// Temperature (K).
    pub t: f64,
    /// Atomic weights `A` (length `m`).
    pub a: &'a [f64],
    /// Mass fractions `X` (length `m`).
    pub x: &'a [f64],
    /// Atomic numbers `Z` (length `m`).
    pub z: &'a [f64],
    /// Number ratios `C` (length `m`).
    pub c: &'a [f64],
    /// Effective charges (length `m`).
    pub charge: &'a [f64],
    /// Number densities (cm^-3, length `m`).
    pub na: &'a [f64],
}

/// Callback trait for `other_diffusion_coefficients`
/// (`star/private/diffusion_support.f90:427-430`).
pub trait OtherDiffusionCoefficientsHook: Send + Sync {
    /// Adjusts Burgers collision coefficient matrices in row-major `(m, m)`
    /// layout.
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        args: &OtherDiffusionCoefficientsArgs<'_>,
        d_diff: &mut [f64],
        k_diff: &mut [f64],
        z_diff: &mut [f64],
        z_diff1: &mut [f64],
        z_diff2: &mut [f64],
        ath: &mut [f64],
    );
}

/// Cloneable handle on an installed `other_diffusion_coefficients` routine.
#[derive(Clone)]
pub struct OtherDiffusionCoefficientsHandle(
    pub std::sync::Arc<dyn OtherDiffusionCoefficientsHook>,
);

impl OtherDiffusionCoefficientsHandle {
    /// Wraps an [`OtherDiffusionCoefficientsHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherDiffusionCoefficientsHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherDiffusionCoefficientsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherDiffusionCoefficientsHandle(..)")
    }
}

/// Cloneable handle wrapping a [`spyres_eos::other::OtherEosHooks`] implementation
/// (`eos/private/eosdt_eval.f90:256, 299, 345`).
#[derive(Clone)]
pub struct OtherEosHooksHandle(
    pub std::sync::Arc<
        std::sync::Mutex<Box<dyn spyres_eos::other::OtherEosHooks + Send>>,
    >,
);

impl OtherEosHooksHandle {
    /// Wraps a [`spyres_eos::other::OtherEosHooks`] implementation in a handle.
    #[must_use]
    pub fn new(
        hook: impl spyres_eos::other::OtherEosHooks + Send + 'static,
    ) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(Box::new(hook))))
    }
}

impl std::fmt::Debug for OtherEosHooksHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherEosHooksHandle(..)")
    }
}

/// Cloneable handle wrapping a [`spyres_kap::KapHooks`] implementation
/// (`kap/private/kap_eval.f90:145, 175, 726`).
#[derive(Clone)]
pub struct OtherKapHooksHandle(
    pub std::sync::Arc<dyn spyres_kap::KapHooks + Send + Sync>,
);

impl OtherKapHooksHandle {
    /// Wraps a [`spyres_kap::KapHooks`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl spyres_kap::KapHooks + Send + Sync + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherKapHooksHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherKapHooksHandle(..)")
    }
}

/// Callback trait for `other_export_pulse_data`
/// (`star/private/pulse.f90:67-71`).
pub trait OtherExportPulseDataHook: Send + Sync {
    /// Exports pulsation data for `data_format` to `filename`.
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn call(
        &self,
        model: &crate::state::model::StarModel,
        data_format: &str,
        filename: &std::path::Path,
        add_center_point: bool,
        keep_surface_point: bool,
        add_atmosphere: bool,
    ) -> Result<(), crate::pulse::write::PulseWriteError>;
}

/// Cloneable handle on an installed `other_export_pulse_data` routine.
#[derive(Clone)]
pub struct OtherExportPulseDataHandle(
    pub std::sync::Arc<dyn OtherExportPulseDataHook>,
);

impl OtherExportPulseDataHandle {
    /// Wraps an [`OtherExportPulseDataHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherExportPulseDataHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherExportPulseDataHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherExportPulseDataHandle(..)")
    }
}

/// Callback trait for `other_get_pulse_data`
/// (`star/private/pulse.f90:113-117`).
pub trait OtherGetPulseDataHook: Send + Sync {
    /// Builds pulsation arrays for `data_format`.
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn call(
        &self,
        model: &crate::state::model::StarModel,
        data_format: &str,
        add_center_point: bool,
        keep_surface_point: bool,
        add_atmosphere: bool,
    ) -> Result<
        crate::pulse::pulse::PulseDataset,
        crate::pulse::write::PulseWriteError,
    >;
}

/// Cloneable handle on an installed `other_get_pulse_data` routine.
#[derive(Clone)]
pub struct OtherGetPulseDataHandle(
    pub std::sync::Arc<dyn OtherGetPulseDataHook>,
);

impl OtherGetPulseDataHandle {
    /// Wraps an [`OtherGetPulseDataHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherGetPulseDataHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherGetPulseDataHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherGetPulseDataHandle(..)")
    }
}

/// Callback trait for `other_edit_pulse_data`
/// (`star/private/pulse.f90:141-143`).
pub trait OtherEditPulseDataHook: Send + Sync {
    /// Edits pulsation arrays for `data_format` in place.
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    fn call(
        &self,
        model: &crate::state::model::StarModel,
        data_format: &str,
        data: &mut crate::pulse::pulse::PulseDataset,
    ) -> Result<(), crate::pulse::write::PulseWriteError>;
}

/// Cloneable handle on an installed `other_edit_pulse_data` routine.
#[derive(Clone)]
pub struct OtherEditPulseDataHandle(
    pub std::sync::Arc<dyn OtherEditPulseDataHook>,
);

impl OtherEditPulseDataHandle {
    /// Wraps an [`OtherEditPulseDataHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherEditPulseDataHook + 'static) -> Self {
        Self(std::sync::Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherEditPulseDataHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherEditPulseDataHandle(..)")
    }
}
