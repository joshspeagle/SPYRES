// SPDX-License-Identifier: GPL-3.0-or-later
//! 1D stellar structure, ZAMS/pre-MS initialization, `.mod`/`.photo` model I/O,
//! zone/face microphysics, coupled Henyey solver, convective boundary
//! overshooting, structure-burn-mix driver, and stellar winds
//! (`spyres-star`, Wave 4).
//!
//! # Architecture Overview
//! Ports upstream Fortran MESA's `star_data` and `star` modules into Safe Rust
//! (`#![forbid(unsafe_code)]`) with `rayon` zone parallelism and 3-cell stencil
//! forward-mode automatic differentiation ([`StarAdOrder1`]):
//! - **State & I/O ([`state::model`], [`controls`], [`mesh::mesh`], [`io::model_io`], [`init::zams`],
//!   [`init::pre_ms`])**: Canonical [`StarModel`] representation, staggered
//!   Lagrangian mass grid, ZAMS interpolation, $n=1.5$ pre-MS polytrope
//!   builder, and `.mod`/`.photo` serialization.
//! - **Microphysics & Face Transport ([`micro::micro`], [`hydro::vars`],
//!   [`hydro::eps_grav`])**: Parallel zone EOS, opacity, neutrino, and nuclear
//!   reaction network calls, MLT/TDC convection, Brunt-Väisälä buoyancy, and
//!   surface boundary conditions.
//! - **Henyey Equations & Solver ([`hydro::eqns`], [`solver::henyey`])**:
//!   Coupled hydrodynamic and species conservation equations, analytical
//!   block-tridiagonal Jacobian assembly, and damped Newton-Raphson solver.
//! - **Mixing, Burning & Winds ([`mix::mix_info`], [`mix::overshoot`],
//!   [`evolve::struct_burn_mix`], [`winds::winds`])**: Sub-cell convective boundary detection,
//!   step/exponential overshooting, operator-split and coupled
//!   burning/diffusion, rotational angular momentum diffusion, and stellar wind
//!   mass adjustment.
//! - **Remeshing, Timestep & Evolution ([`mesh::adjust`], [`evolve::timestep`],
//!   [`evolve::evolve`], [`io::history_cols_legacy`])**: Adaptive Lagrangian mesh spacing, Söderlind &
//!   Wang (2006) H211 timestep control, evolutionary retry cascade, and
//!   `history.data`/`profile.data` output.

#![forbid(unsafe_code)]
#![allow(
    clippy::approx_constant,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::fn_params_excessive_bools,
    clippy::inline_always,
    clippy::items_after_statements,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::struct_excessive_bools,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::unreadable_literal
)]

pub mod controls;
pub mod diffusion;
pub mod evolve;
pub mod hydro;
pub mod init;
pub mod inlist;
pub mod io;
pub mod mesh;
pub mod micro;
pub mod mix;
pub mod pulse;
pub mod rotation;
pub mod rsp;
pub mod solver;
pub mod state;
pub mod winds;

#[cfg(test)]
mod unit_tests;
pub use controls::diffusion::{DiffusionControls, MAX_NUM_DIFFUSION_CLASSES};
pub use controls::mix_wind::{
    MixWindControls, OvershootParamSet, PredictiveParamSet,
    NUM_OVERSHOOT_PARAM_SETS, NUM_PREDICTIVE_PARAM_SETS,
};
pub use controls::output::OutputControls;
pub use controls::timestep_stop::{TimestepStopControls, MAX_DX_LIMIT_CTRLS};
pub use controls::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation, EnergyEqnOption, StarControls,
    StarError, StarJobControls, StepFailureInfo, VarLayout,
};
pub use diffusion::diffusion::{
    do_element_diffusion, do_solve_diffusion, eval_burgers_velocities,
    eval_caplan_ocp_dstar, eval_radiative_levitation_accel,
    eval_wd_sedimentation_heating, BurgersZoneResult, DiffusionScheme,
    IsolveSolver, SolveDiffusionInput, SolveDiffusionOutput,
    SolveDiffusionStats, DIFFUSION_MIN_NC,
};
pub use diffusion::element::{
    do_element_diffusion_step, finish_element_diffusion,
};
pub use diffusion::paquette_coeffs::paquette_coefficients;
pub use diffusion::phase_separation::{
    blouin_delta_xne, blouin_delta_xo, do_phase_separation,
    do_phase_separation_step, eval_phase_separation_shift, EOS_PHASE_BOUNDARY,
};
pub use evolve::core_masses::{
    compute_core_masses_msun, eval_core_infall_and_rebound_cms,
    eval_min_gamma1, eval_phase_of_evolution, get_ejecta_mass,
    get_remnant_mass, get_shock_mass_msun, set_phase_of_evolution,
    set_phase_of_evolution_checked, PHASE_C_BURN, PHASE_HE_BURN, PHASE_IAMS,
    PHASE_NE_BURN, PHASE_O_BURN, PHASE_PREMS, PHASE_RELAX, PHASE_SI_BURN,
    PHASE_STARTING, PHASE_TACHEB, PHASE_TAMS, PHASE_TP_AGB, PHASE_WDCS,
    PHASE_ZACHEB, PHASE_ZAMS,
};
pub use evolve::evolve::{
    restore_from_old, star_evolve, star_evolve_step, star_evolve_step_once,
    star_evolve_step_part1, star_evolve_step_part2,
    star_evolve_step_with_extras, star_finalize_terminated_step,
    star_pick_next_timestep_after_step, EvolveStepReport, StarEvolveStepResult,
    StarPickTimestepOutcome, StarStepAttemptOutcome, StarStepConverged,
    StarStepPart1State,
};
pub use evolve::struct_burn_mix::{
    do_struct_burn_mix, op_split_burn_zones, solve_composition_diffusion,
};
pub use evolve::support::{
    apply_step_pre_physics, apply_step_pre_physics_with_extras,
    eval_delta_m_total_energy_integrals, eval_total_energy_integrals,
    record_start_of_step_energy_integrals, relax_uniform_omega,
    remesh_star_before_step, set_start_of_step_info,
    update_step_energy_conservation, StartOfStepCall,
};
pub use evolve::termination::{
    check_termination_limits, check_termination_limits_with_history,
    do_check_limits, LimitCheckOutcome,
};
pub use evolve::timestep::{
    eval_h211_factor, eval_varcontrol, filter_limit, pick_next_timestep,
    TimestepAction, TimestepLimitReason, TimestepReport, TLIM_BINARY,
    TLIM_NEG_X, TLIM_RETRY,
};
pub use evolve::timestep_limits::timestep_controller;
pub use hydro::cell_energy::{
    cell_specific_ke, cell_specific_pe, cell_specific_rotational_energy,
    cell_specific_total_energy, get_dke_dt_dpe_dt, DkeDpeDt,
};
pub use hydro::energy::{
    eval_face_area_time_centered_ad, eval_pvsc_cell_ad,
    eval_surface_and_center_work, setup_d_turbulent_energy_dt, setup_dl_dm,
    setup_sources_and_others,
};
pub use hydro::eps_grav::{
    eval_eps_grav, eval_eps_grav_lns_cell, eval_eps_grav_std_cell,
};
pub use hydro::eqns::{
    compute_x_scale, do1_chem_eqns, do1_density_eqn, do1_energy_eqn,
    do1_momentum_eqn, do1_radius_eqn, do1_temperature_eqn, do_surf_bc_eqns,
    eval_henyey_equations, HenyeySystem,
};
pub use hydro::momentum::{
    calc_ptot_ad_tw, eval_cell_peos_time_centered_ad, eval_face_dm_bar,
    expected_hse_grav_term, expected_non_hse_term,
};
pub use hydro::riemann::{
    eval_hllc_face, eval_hllc_surface_face, eval_riemann_momentum_residual,
    eval_riemann_profile, HllcFaceState,
};
pub use hydro::riemann_ad::{
    calc_ptot_cell_ad, do1_riemann_momentum_eqn, do_uface_and_pface,
};
pub use hydro::rotation::{
    eval_fp_ft_single, eval_i_rot, get1_am_sig, get_rotation_sigmas,
    set1_i_rot, set_i_rot, set_omega, set_rotation_info,
    total_angular_momentum, update1_i_rot_from_xh,
    use_xh_to_update_i_rot_and_j_rot, w_div_w_roche_jrot, w_div_w_roche_omega,
};
pub use hydro::rti::{
    do1_dalpha_rti_dt_eqn, reset_dpdr_drhodr_info, set_dpdr_drhodr_info,
    set_rti_mixing_info, DPDR_DRHODR_INFO_UNSET,
};
pub use hydro::temperature::set_rsp_lsurf_bc;
pub use hydro::vars::{
    check_for_redo_mlt, do_brunt_b, do_brunt_n2, eval_surf_bc,
    set_gradt_excess_alpha, set_hydro_vars, set_mlt_vars,
    update_sig_from_d_mix,
};
pub use init::job_init::{
    init_model_from_restart_photo, init_model_from_zams_seed,
    init_or_update_model_from_bundle, start_run1_star,
};
pub use init::load_model::{
    finish_load_model_standalone, finish_load_model_standalone_for,
};
pub use init::pre_ms::{build_pre_ms_model, build_pre_ms_model_with_configs};
pub use init::relax::{
    apply_uniform_rotation, set_uniform_initial_composition,
};
pub use init::rn_parser::{
    parse_rn_stages, parse_rn_stages_with_multi_stars, read_multi_stars_job,
    MultiStarsJob, RnStage, MAX_NUM_STARS,
};
pub use init::zams::{
    interp_q, load_zams_model, load_zams_model_from_catalog,
    yrs_for_init_timestep, ZamsCatalog, ZamsEntry,
};
pub use inlist::config_intake::{
    load_star_config, MultiStarConfigBundle, StarConfigBundle, StarConfigStage,
};
pub use inlist::config_v1::{ConfigLoadOptions, ConfigV1, ConfigV1Error};
pub use inlist::inventory::{
    copy_cleaned_star_case, supported_star_control_inventory,
    StarControlInventory,
};
pub use inlist::parser::{InlistBundle, InlistLoadOptions, SectionControls};
pub use inlist::runner::{
    run_do_one_stage, run_do_one_stage_from_config_stage, run_inlist_stage,
    run_inlist_stage_with_logs, run_multi_stars_stage,
    run_multi_stars_stage_from_config, verify_photo_restart_parity,
    CaseRunReport, DefaultStarExtras, ExtrasDirective, MultiStarStageOutcome,
    RspBuildOutcome, StageCounters, StageRunReport, StarExtras,
    StarLogsOptions, StarPhotoRestartReport, StarStageOutcome,
};
pub use io::history::{
    default_star_history_specs, evaluate_star_history_row,
    format_star_history_data_line_with_extra, format_star_history_file_header,
    format_star_history_file_header_with_extra, parse_star_history_columns,
    resolve_star_history_columns, star_get_history_output, HistoryColumnSpec,
    HistoryIsoQuery, IncrementalHistoryWriter, MesaCellValue,
    DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
};
pub use io::history_cols_legacy::{
    extract_history_row, format_history_row, format_profile_string,
    format_profile_string_checked, HistoryRow,
};
pub use io::log_reader::{
    read_mesa_log_file, read_mesa_log_str, read_profiles_index_file,
    read_profiles_index_str, MesaHeaderValue, MesaLogTable,
};
pub use io::logs_writer::StarLogsWriter;
pub use io::model_io::{
    compute_photo_checksum, load_photo_bytes, photo_numerics_mode,
    read_mod_str, read_mod_str_with_dir, read_photo_bytes,
    read_photo_bytes_with_extras, try_write_photo_bytes, write_mod_string,
    write_photo_bytes, PHOTO_FORMAT_VERSION, STAR_DEF_VERSION,
};
pub use io::profile::{
    default_star_profile_specs, format_star_profile_text,
    format_star_profile_text_checked, parse_star_profile_columns,
    resolve_star_profile_columns, ProfileColumnSpec, ProfilesIndex,
    ProfilesIndexEntry, DEFAULT_STAR_PROFILE_COLUMNS_TEXT,
};
pub use io::report::{
    cached_photosphere_info, center_avg_x_by_name, center_value,
    center_value_by, do_report_summaries, eval_cell_entropy_kerg,
    eval_center_omega_div_omega_crit, eval_conv_and_mx_summary,
    eval_conv_time_scale_zone, eval_conv_time_scales, eval_epsnuc_zones,
    eval_epsnuc_zones_checked, eval_photosphere_info,
    eval_surf_avg_rotation_info, eval_upstream_omega_crit, format_mesa_dbl,
    format_mesa_dbl_width, format_mesa_header_str,
    format_mesa_header_str_width, format_mesa_int, format_mesa_int_width,
    header_provenance, parse_quoted_include_arg, push_mesa_6line_header,
    run_date, safe_log10, surface_avg_x_by_name, write_mesa_dbl_width,
    write_mesa_int_width, write_mesa_txt_width, ConvAndMixSummary,
    PhotosphereInfo, StepReportContext, SurfAvgRotationInfo,
    MESA_REF_VERSION_NUMBER, STAR_LOG_COL_WIDTH,
};
pub use mesh::adjust::{
    classify_new_cells, do_adjust_mesh, do_prune_mesh_surface,
    eval_effective_mesh_delta_coeff, eval_mesh_gval, plan_mesh, remap_onto_dq,
    solve_cell_lnt_for_energy, try_plan_standard_mesh, CellType,
    MeshFunctionConfig, StandardMeshPlan,
};
pub use mesh::adjust_mass::{
    build_accreted_xa, compute_delta_m, do_adjust_mass, do_adjust_mass_step,
    do_adjust_mass_with_dt, get_xa_for_accretion,
};
pub use mesh::eps_mdot::{
    calculate_eps_mdot, eval_cell_specific_total_energy,
    eval_total_energy_profile, find_mass_flux,
    total_energy_profile_before_adjust_mass, AdjustMassRecord, EpsMdotSurface,
    OtherAccretingStateHandle, OtherAccretingStateHook,
};
pub use mesh::functions::{
    num_mesh_functions, set_mesh_function_data, MeshFunctionData,
    OtherMeshFunctionColumn, OtherMeshFunctionsHandle, OtherMeshFunctionsHook,
    MAX_ALLOWED_GVALS,
};
pub use mesh::plan::{do_mesh_plan, MeshPlanOutput};
pub use mesh::remove_center::{
    do_remove_center, do_remove_center_by_entropy,
    do_remove_center_by_temperature, do_remove_fallback,
    do_remove_inner_fraction_q,
};
pub use mesh::split_merge::{
    get1_grad, minmod3, preview_split_merge_amr, remesh_split_merge,
};
pub use mesh::support::{
    check_validity, get_gval_info, get_gval_info_with_controls, GvalInfo,
    OtherMeshDeltaCoeffFactorHandle, OtherMeshDeltaCoeffFactorHook,
};
pub use micro::cache::MicrophysicsCache;
pub use micro::micro::{
    change_model_network, do_eos, do_kap, do_net, do_neu, get_or_load_net,
    get_tau, global_basic_net, set_basic_vars,
};
pub use micro::other_hooks::{
    OtherKapGetHandle, OtherKapGetHook, OtherKapGetOpMonoArgs,
    OtherKapGetOpMonoHandle, OtherKapGetOpMonoHook, OtherKapGetOpMonoOut,
    OtherNetDerivsHandle, OtherNetGetArgs, OtherNetGetHandle, OtherNetGetHook,
    OtherNeuHandle, OtherNeuHook, OtherRateGetHandle, OtherScreeningHandle,
    SetOpMonoFactorsHandle, SetOpMonoFactorsHook,
};
pub use mix::mix_info::{
    cdc_factor, clean_mixing_glitches, compute_convection_sigmas,
    do_mix_envelope, eval_dxdt_mix, face_density, locate_convection_boundaries,
    set_cz_bdy_mass, set_cz_boundary_info, set_mixing_info,
    set_mixing_info_with_skip,
};
pub use mix::mixing_state::{
    set_grads, threshold_smoothing, weighted_smoothing, MixingAuxState,
};
pub use mix::overshoot::{
    add_overshooting, apply_overshoot_configs, eval_conv_bdy_hp,
    eval_conv_bdy_k, eval_conv_bdy_r, eval_over_bdy_params, OvershootConfig,
    OvershootScheme,
};
pub use mix::premix::{
    add_predictive_mixing, apply_predictive_mixing_from_controls,
    do_conv_premix,
};
pub use pulse::cafein::export_cafein;
pub use pulse::gsm::{export_gsm, export_gsm_data, GsmData};
pub use pulse::pulse::{
    build_pulse_points, build_pulse_points_with_options, default_fgong_header,
    eval_center_d2, eval_center_parabolic, eval_center_rho, eval_face,
    export_fgong, export_gyre, export_osc, export_pulse_data_text,
    set_segment_indices, PulseExportOptions, PulsePoint, MESA_VERSION_NUMBER,
    PULSE_ISO_NAMES,
};
pub use pulse::stella::{
    eval_sobolev_feii_5169_snapshot, export_stella_pair, parse_stella_abn,
    parse_stella_hyd, parse_stella_lbol, run_stella_from_hyd_abn,
    FeII5169EtaTable, StellaAbnZone, StellaExportOptions, StellaHydModel,
    StellaHydZone, StellaVelFeIIRow,
};
pub use rotation::mix::update_rotation_mixing_info;
pub use rotation::mix_info::set_rotation_mixing_info;
pub use rotation::omega_mix::{
    do_solve_omega_mix, do_solve_omega_mix_with_extras, OmegaMixOutcome,
};
pub use rsp::build::{
    build_rsp_envelope_model, do_rsp_build_model, do_rsp_build_model_with_rng,
    eval_rsp_lina_modes, RspLinaMode,
};
pub use rsp::config::{Rsp2Controls, RspConfig};
pub use rsp::def::{
    RspDerivedConsts, RspState, F_EDD_FREE_STREAM, F_EDD_ISOTROPIC, MAX_RSP_NZN,
};
pub use rsp::driver::{
    rsp_one_step, rsp_one_step_with_extras, rsp_setup_model,
    rsp_total_energy_integrals,
};
pub use rsp::eos_kap::{
    compute_standard_metals_xa, eval1_gamma_pt_get_rho, eval1_mesa_eos_and_kap,
    eval1_mesa_eos_de_and_kap, eval1_mesa_eos_degas_and_kap,
    eval1_mesa_rho_given_pt, eval1_mesa_t_given_dp, eval_mesa_eos_and_kap,
    get_surf_p_t_kap, set_rho_for_new_pgas, set_t_for_new_egas,
    set_t_for_new_energy, set_t_for_new_pgas, RspChemCache, RspEosKapOut,
};
pub use rsp::grid::{
    cleanup_for_lina, copy_results, eop, finish_build_rsp_model, mesa_eos_kap,
    MesaRanmar, RspEnvGrid, RspTotalEosKap,
};
pub use rsp::lina::{do_lina, RspLinaOutput};
pub use rsp::relax_env::relax_env;
pub use rsp::rsp2::{
    compute_rsp2_uq_face, eval_rsp2_face, eval_rsp2_zone, rsp2_flux_limiter,
    solve_stationary_rsp2_w, Rsp2Config, Rsp2FaceResult, Rsp2ZoneResult,
    X_ALFAC, X_ALFAP, X_ALFAS, X_CEDE, X_GAMMAR,
};
pub use rsp::rsp2_ad::{
    eval_and_save_rsp2_eqns, eval_rsp2_hp_face_ad, eval_rsp2_ptrb_cell_ad,
    update_rsp2_vars_ad,
};
pub use rsp::rsp2_eqns::{
    eval_rsp2_hp_face_zone, eval_rsp2_profile_equations,
    rsp2_adjust_vars_before_call_solver, Rsp2ProfileResiduals,
};
pub use rsp::rsp2_remesh::{
    remesh_for_rsp2, seed_rsp2_w_from_mlt_vc_if_needed,
};
pub use rsp::stah::stah;
pub use solver::henyey::{
    active_solver_tolerances, compute_corr_coeff,
    compute_model_correction_norms, compute_residual_norms, solve_henyey_step,
    HenyeySolverReport,
};
pub use spyres_net::NetGeneralInfo;
pub use state::aux_hooks::{
    BinaryOtherTorqueHandle, BinaryOtherTorqueHook,
    OtherAdjustMltGradtFractionHandle, OtherAdjustMltGradtFractionHook,
    OtherAfterSolverSetmatrix, OtherAfterSolverSetmatrixHandle,
    OtherAfterStructBurnMix, OtherAfterStructBurnMixHandle,
    OtherAsteroFreqCorrArgs, OtherAsteroFreqCorrHandle,
    OtherAsteroFreqCorrHook, OtherAsteroFreqCorrOut,
    OtherBeforeStructBurnMix, OtherBeforeStructBurnMixHandle,
    OtherCloseGapsHandle, OtherCloseGapsHook, OtherDiffusionCoefficientsArgs,
    OtherDiffusionCoefficientsHandle, OtherDiffusionCoefficientsHook,
    OtherDiffusionFactorHandle, OtherDiffusionFactorHook, OtherDiffusionHandle,
    OtherDiffusionHook, OtherEditPulseDataHandle, OtherEditPulseDataHook,
    OtherEosHooksHandle, OtherEpsGravHandle, OtherEpsGravHook,
    OtherEvalFpFtHandle, OtherEvalFpFtHook, OtherEvalIRotHandle,
    OtherEvalIRotHook, OtherExportPulseDataHandle, OtherExportPulseDataHook,
    OtherGetPulseDataHandle, OtherGetPulseDataHook, OtherJForAdjustJLost,
    OtherJForAdjustJLostHandle, OtherKapHooksHandle, OtherMltResultsHandle,
    OtherMltResultsHook, OtherOvershootingSchemeHandle,
    OtherOvershootingSchemeHook, OtherSolverMonitor, OtherSolverMonitorHandle,
    OtherSplitBurn, OtherSplitBurnHandle, OtherSurfacePtHandle,
    OtherSurfacePtHook, StarModelHook, StarModelHookHandle,
    TidalDeformationHandle, TidalDeformationHook, TidalShellDeformation,
};
pub use state::core_boundaries::{
    compute_core_masses, compute_power_categories, get_info_at_q,
    k_for_q_1based, snapshot_step_history_old, CoreBoundaryInfo, CoreMasses,
    PowerCategories,
};
pub use state::field_accessor::{
    normalize_mesa_field_name, star_field_catalog, star_get_field,
    FieldDescriptor, FieldLookupError, StarFieldValue, STAR_FIELD_CATALOG,
};
pub use state::hydro_state::HydroAuxState;
pub use state::model::{StarModel, SurfPt};
pub use state::primary_state::PrimaryStateBuffer;
pub use state::star_ad::{
    StarAdExt, StarAdOrder1, I_HP_00, I_HP_M1, I_HP_P1, I_LND_00, I_LND_M1,
    I_LND_P1, I_LNR_00, I_LNR_M1, I_LNR_P1, I_LNT_00, I_LNT_M1, I_LNT_P1,
    I_L_00, I_L_M1, I_L_P1, I_V_00, I_V_M1, I_V_P1, I_W_00, I_W_DIV_WC_00,
    I_W_DIV_WC_M1, I_W_DIV_WC_P1, I_W_M1, I_W_P1, NUM_STAR_AD_VARS,
};
pub use winds::mdot_redo::{
    eval_surf_avg_w_div_w_crit, MdotRedoState, SelectMdotAction,
};
pub use winds::winds::{
    do_set_mdot, do_set_mdot_with_extras, eval_bjorklund_wind,
    eval_blocker_wind, eval_de_jager_wind, eval_dutch_wind,
    eval_nieuwenhuijzen_wind, eval_nugis_lamers_wind, eval_reimers_wind,
    eval_rlo_wind, eval_super_eddington_wind, eval_van_loon_wind,
    eval_vink_wind, set_mdot, DutchLowTScheme, WindScheme,
};
