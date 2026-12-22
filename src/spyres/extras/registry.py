# SPDX-License-Identifier: GPL-3.0-or-later
"""``hooks.toml`` to ``spyres.extras`` method mapping (``#2003``).

Records the 1:1 mapping from every implemented (``ported``, ``partial``, or
``inert_unless_enabled``) row in ``benchmarks/migration_map/hooks.toml`` to
either a method on ``StarExtras``, ``BinaryExtras``, or ``AsteroExtras``, or
the internal binary-to-star bridge classification (7 rows with no user method).
"""

from __future__ import annotations

from typing import Literal

from spyres.extras.types import SuiteName

HookTargetKind = SuiteName | Literal["internal"]

# Keys match ``mesa_name`` in ``benchmarks/migration_map/hooks.toml``.
# Values are ``(target_suite_or_internal, python_method_name)`` where
# ``python_method_name == ""`` marks internal binary-to-star bridge rows.
HOOK_REGISTRY: dict[str, tuple[HookTargetKind, str]] = {
    # --- Internal binary-to-star bridge rows (7; no user override) ---
    "star:binary_deformation_switch_fraction": ("internal", ""),
    "star:binary_other_fp_ft": ("internal", ""),
    "star:binary_other_irot": ("internal", ""),
    "star:binary_other_torque": ("internal", ""),
    "star:binary_other_torque_implicit": ("internal", ""),
    "star:data_for_binary_history_columns": ("internal", ""),
    "star:how_many_binary_history_columns": ("internal", ""),
    # --- StarExtras (84 rows -> 78 unique methods) ---
    "extras_startup": ("star", "extras_startup"),
    "star:data_for_extra_history_columns": ("star", "extra_history_columns"),
    "star:data_for_extra_history_header_items": (
        "star",
        "extra_history_header_items",
    ),
    "star:data_for_extra_profile_columns": ("star", "extra_profile_columns"),
    "star:data_for_extra_profile_header_items": (
        "star",
        "extra_profile_header_items",
    ),
    "star:extras_after_evolve": ("star", "extras_after_evolve"),
    "star:extras_check_model": ("star", "extras_check_model"),
    "star:extras_controls": ("star", "extras_controls"),
    "star:extras_finish_step": ("star", "extras_finish_step"),
    "star:extras_start_step": ("star", "extras_start_step"),
    "star:extras_startup": ("star", "extras_startup"),
    "star:finish_relax_step": ("star", "finish_relax_step"),
    "star:finished_relax": ("star", "finished_relax"),
    "star:how_many_extra_history_columns": ("star", "extra_history_columns"),
    "star:how_many_extra_history_header_items": (
        "star",
        "extra_history_header_items",
    ),
    "star:how_many_extra_profile_columns": ("star", "extra_profile_columns"),
    "star:how_many_extra_profile_header_items": (
        "star",
        "extra_profile_header_items",
    ),
    "star:how_many_other_mesh_fcns": ("star", "other_mesh_functions"),
    "star:other_accreting_state": ("star", "other_accreting_state"),
    "star:other_adjust_mdot": ("star", "other_adjust_mdot"),
    "star:other_adjust_mlt_gradT_fraction": (
        "star",
        "other_adjust_mlt_gradt_fraction",
    ),
    "star:other_after_set_mixing_info": ("star", "other_after_set_mixing_info"),
    "star:other_after_solver_setmatrix": (
        "star",
        "other_after_solver_setmatrix",
    ),
    "star:other_after_struct_burn_mix": ("star", "other_after_struct_burn_mix"),
    "star:other_alpha_mlt": ("star", "other_alpha_mlt"),
    "star:other_am_mixing": ("star", "other_am_mixing"),
    "star:other_astero_freq_corr": ("star", "other_astero_freq_corr"),
    "star:other_before_struct_burn_mix": (
        "star",
        "other_before_struct_burn_mix",
    ),
    "star:other_brunt": ("star", "other_brunt"),
    "star:other_brunt_smoothing": ("star", "other_brunt_smoothing"),
    "star:other_build_initial_model": ("star", "other_build_initial_model"),
    "star:other_cgrav": ("star", "other_cgrav"),
    "star:other_close_gaps": ("star", "other_close_gaps"),
    "star:other_compton_opacity": ("star", "other_compton_opacity"),
    "star:other_D_mix": ("star", "other_d_mix"),
    "star:other_diffusion": ("star", "other_diffusion"),
    "star:other_diffusion_coefficients": (
        "star",
        "other_diffusion_coefficients",
    ),
    "star:other_diffusion_factor": ("star", "other_diffusion_factor"),
    "star:other_edit_pulse_data": ("star", "other_edit_pulse_data"),
    "star:other_elect_cond_opacity": ("star", "other_elect_cond_opacity"),
    "star:other_energy": ("star", "other_energy"),
    "star:other_energy_implicit": ("star", "other_energy_implicit"),
    "star:other_eos_component": ("star", "other_eos_component"),
    "star:other_eos_frac": ("star", "other_eos_frac"),
    "star:other_eos_results": ("star", "other_eos_results"),
    "star:other_eps_grav": ("star", "other_eps_grav"),
    "star:other_eval_fp_ft": ("star", "other_eval_fp_ft"),
    "star:other_eval_i_rot": ("star", "other_eval_i_rot"),
    "star:other_export_pulse_data": ("star", "other_export_pulse_data"),
    "star:other_get_pulse_data": ("star", "other_get_pulse_data"),
    "star:other_gradr_factor": ("star", "other_gradr_factor"),
    "star:other_j_for_adjust_J_lost": ("star", "other_j_for_adjust_j_lost"),
    "star:other_kap_get": ("star", "other_kap_get"),
    "star:other_kap_get_op_mono": ("star", "other_kap_get_op_mono"),
    "star:other_mesh_delta_coeff_factor": (
        "star",
        "other_mesh_delta_coeff_factor",
    ),
    "star:other_mesh_fcn_data": ("star", "other_mesh_functions"),
    "star:other_mlt_results": ("star", "other_mlt_results"),
    "star:other_momentum": ("star", "other_momentum"),
    "star:other_momentum_implicit": ("star", "other_momentum_implicit"),
    "star:other_net_derivs": ("star", "other_net_derivs"),
    "star:other_net_get": ("star", "other_net_get"),
    "star:other_neu": ("star", "other_neu"),
    "star:other_new_generation": ("star", "other_new_generation"),
    "star:other_opacity_factor": ("star", "other_opacity_factor"),
    "star:other_overshooting_scheme": ("star", "other_overshooting_scheme"),
    "star:other_photo_read": ("star", "other_photo_read"),
    "star:other_photo_write": ("star", "other_photo_write"),
    "star:other_pressure": ("star", "other_pressure"),
    "star:other_radiative_opacity": ("star", "other_radiative_opacity"),
    "star:other_rate_get": ("star", "other_rate_get"),
    "star:other_remove_surface": ("star", "other_remove_surface"),
    "star:other_rsp_build_model": ("star", "other_rsp_build_model"),
    "star:other_rsp_linear_analysis": ("star", "other_rsp_linear_analysis"),
    "star:other_screening": ("star", "other_screening"),
    "star:other_set_current_to_old": ("star", "other_set_current_to_old"),
    "star:other_solver_monitor": ("star", "other_solver_monitor"),
    "star:other_split_burn": ("star", "other_split_burn"),
    "star:other_surface_PT": ("star", "other_surface_pt"),
    "star:other_timestep_limit": ("star", "other_timestep_limit"),
    "star:other_torque": ("star", "other_torque"),
    "star:other_torque_implicit": ("star", "other_torque_implicit"),
    "star:other_wind": ("star", "other_wind"),
    "star:set_op_mono_factors": ("star", "set_op_mono_factors"),
    "star:set_rate_factors": ("star", "set_rate_factors"),
    # --- BinaryExtras (37 rows -> 33 methods; +other_wind_msun_yr live) ---
    "star:data_for_extra_binary_history_columns": (
        "binary",
        "extra_binary_history_columns",
    ),
    "star:how_many_extra_binary_history_columns": (
        "binary",
        "extra_binary_history_columns",
    ),
    "binary:data_for_extra_binary_history_columns": (
        "binary",
        "extra_binary_history_columns",
    ),
    "binary:data_for_extra_binary_history_header_items": (
        "binary",
        "extra_binary_history_header_items",
    ),
    "binary:extras_binary_after_evolve": (
        "binary",
        "extras_binary_after_evolve",
    ),
    "binary:extras_binary_check_model": ("binary", "check_model"),
    "binary:extras_binary_controls": ("binary", "extras_binary_controls"),
    "binary:extras_binary_finish_step": ("binary", "finish_step"),
    "binary:extras_binary_start_step": ("binary", "extras_binary_start_step"),
    "binary:extras_binary_startup": ("binary", "extras_binary_startup"),
    "binary:how_many_extra_binary_history_columns": (
        "binary",
        "extra_binary_history_columns",
    ),
    "binary:how_many_extra_binary_history_header_items": (
        "binary",
        "extra_binary_history_header_items",
    ),
    "binary:other_accreted_material_j": (
        "binary",
        "other_accreted_material_j",
    ),
    "binary:other_adjust_mdots": ("binary", "other_adjust_mdots"),
    "binary:other_binary_photo_read": ("binary", "other_binary_photo_read"),
    "binary:other_binary_photo_write": ("binary", "other_binary_photo_write"),
    "binary:other_binary_wind_transfer": (
        "binary",
        "other_binary_wind_transfer",
    ),
    "binary:other_CE_binary_evolve_step": (
        "binary",
        "other_ce_binary_evolve_step",
    ),
    "binary:other_CE_binary_finish_step": (
        "binary",
        "other_ce_binary_finish_step",
    ),
    "binary:other_CE_init": ("binary", "other_ce_init"),
    "binary:other_CE_rlo_mdot": ("binary", "other_ce_rlo_mdot"),
    "binary:other_check_implicit_rlo": ("binary", "other_check_implicit_rlo"),
    "binary:other_edot_enhance": ("binary", "other_edot_enhance"),
    "binary:other_edot_tidal": ("binary", "other_edot_tidal"),
    "binary:other_extra_edot": ("binary", "other_extra_edot"),
    "binary:other_extra_jdot": ("binary", "other_extra_jdot"),
    "binary:other_implicit_function_to_solve": (
        "binary",
        "other_implicit_function_to_solve",
    ),
    "binary:other_jdot_gr": ("binary", "other_jdot_gr"),
    "binary:other_jdot_ls": ("binary", "other_jdot_ls"),
    "binary:other_jdot_mb": ("binary", "other_jdot_mb"),
    "binary:other_jdot_missing_wind": ("binary", "other_jdot_missing_wind"),
    "binary:other_jdot_ml": ("binary", "other_jdot_ml"),
    "binary:other_mdot_edd": ("binary", "other_mdot_edd"),
    "binary:other_rlo_mdot": ("binary", "other_rlo_mdot"),
    "binary:other_sync_spin_to_orbit": ("binary", "other_sync_spin_to_orbit"),
    "binary:other_tidal_deformation_switch_function": (
        "binary",
        "other_tidal_deformation_switch_function",
    ),
    "binary:other_tsync": ("binary", "other_tsync"),
    # --- AsteroExtras(StarExtras) (13 rows -> 4 own + 7 inherited) ---
    "astero:data_for_extra_history_columns": (
        "astero",
        "extra_history_columns",
    ),
    "astero:data_for_extra_profile_columns": (
        "astero",
        "extra_profile_columns",
    ),
    "astero:extras_after_evolve": ("astero", "extras_after_evolve"),
    "astero:extras_check_model": ("astero", "extras_check_model"),
    "astero:extras_controls": ("astero", "extras_controls"),
    "astero:extras_finish_step": ("astero", "extras_finish_step"),
    "astero:extras_startup": ("astero", "extras_startup"),
    "astero:how_many_extra_history_columns": (
        "astero",
        "extra_history_columns",
    ),
    "astero:how_many_extra_profile_columns": (
        "astero",
        "extra_profile_columns",
    ),
    "astero:other_adipls_mode_info": ("astero", "other_adipls_mode_info"),
    "astero:other_after_get_chi2": ("astero", "other_after_get_chi2"),
    "astero:set_constraint_value": ("astero", "set_constraint_value"),
    "astero:set_param": ("astero", "set_param"),
}
