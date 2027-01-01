// SPDX-License-Identifier: GPL-3.0-or-later
//! Explicit receipt-coverage tables for `#2432` item 1 (`20:10Z` #2).
//!
//! Every `(group, base_name)` that intake can classify as `Class::Honoured`
//! is either listed in [`RECEIPTED_CONTROLS`] (verified at runtime by a
//! receipt) or in [`UNRECEIPTED_HONOURED`] (reported as `"read"` rather than
//! `"honoured"` in `Report::summary()` and `Report::full()` until a receipt
//! covers it).

/// One control that has a runtime receipt check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceiptedControl {
    /// Namelist group (`"controls"`, `"star_job"`, `"kap"`, or `"eos"`).
    pub group: &'static str,
    /// Lower-case base control name (without `(k)` subscripts).
    pub name: &'static str,
    /// Workspace-relative `file:line` where the runtime records its receipt.
    pub receipted_at: &'static str,
}

/// One control classified `Class::Honoured` by intake without a receipt yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnreceiptedControl {
    /// Namelist group (`"controls"`, `"star_job"`, `"kap"`, or `"eos"`).
    pub group: &'static str,
    /// Lower-case base control name (without `(k)` subscripts).
    pub name: &'static str,
    /// Workspace-relative `file:line` documenting where the control is read.
    pub used_at: &'static str,
}

/// Coverage status of one `(group, name)` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoverageStatus {
    /// Verified by a runtime receipt at `file:line`.
    Receipted(&'static str),
    /// Classified `Class::Honoured` at intake, reported as `"read"`.
    Unreceipted(&'static str),
    /// Not listed in either table.
    Unaccounted,
}

/// Every setting currently verified by `CaseConfig::receipt_expectations()`.
pub const RECEIPTED_CONTROLS: &[ReceiptedControl] = &[
    ReceiptedControl {
        group: "controls",
        name: "alpha_semiconvection",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "atm_off_table_option",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2177",
    },
    ReceiptedControl {
        group: "controls",
        name: "atm_option",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2147",
    },
    ReceiptedControl {
        group: "controls",
        name: "atm_t_tau_opacity",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2163",
    },
    ReceiptedControl {
        group: "controls",
        name: "atm_t_tau_relation",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2155",
    },
    ReceiptedControl {
        group: "controls",
        name: "atm_table",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2171",
    },
    ReceiptedControl {
        group: "controls",
        name: "bjorklund_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "blocker_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "cool_wind_agb_scheme",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "cool_wind_rgb_scheme",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "de_jager_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "diffusion_class_factor",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "do_conv_premix",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "do_diffusion_heating",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "do_element_diffusion",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "do_wd_sedimentation_heating",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "dutch_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "dutch_wind_lowt_scheme",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "energy_eqn_option",
        receipted_at: "crates/spyres-next-star/src/physics.rs:172",
    },
    ReceiptedControl {
        group: "controls",
        name: "hard_limit_for_rel_error_in_energy_conservation",
        receipted_at: "crates/spyres-next-star/src/run.rs:4301",
    },
    ReceiptedControl {
        group: "controls",
        name: "hot_wind_scheme",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "limit_for_rel_error_in_energy_conservation",
        receipted_at: "crates/spyres-next-star/src/run.rs:4301",
    },
    ReceiptedControl {
        group: "controls",
        name: "mass_change",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "max_abs_du_div_cs_for_convection",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:3335",
    },
    ReceiptedControl {
        group: "controls",
        name: "max_t_center_for_any_mass_loss",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "max_t_center_for_full_mass_loss",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "max_wind",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "mixing_length_alpha",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "mlt_option",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "nieuwenhuijzen_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "op_split_burn",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "op_split_burn_min_t",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "overshoot_f",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "overshoot_scheme",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "phase_separation_option",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1589",
    },
    ReceiptedControl {
        group: "controls",
        name: "predictive_mix",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "predictive_superad_thresh",
        receipted_at: "crates/spyres-next-star/src/predictive.rs:777",
    },
    ReceiptedControl {
        group: "controls",
        name: "reimers_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "rgb_to_agb_wind_switch",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "semiconvection_option",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2417",
    },
    ReceiptedControl {
        group: "controls",
        name: "set_min_d_mix",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2547",
    },
    ReceiptedControl {
        group: "controls",
        name: "super_eddington_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "super_eddington_wind_ledd_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "thermohaline_coeff",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "thermohaline_option",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2447",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_ledoux_criterion",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_timestep_limit",
        receipted_at: "crates/spyres-next-star/src/run.rs:3924",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_torque",
        receipted_at: "crates/spyres-next-star/src/run.rs:3924",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_t_tau_gradr_factor",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1916",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_type2_opacities",
        receipted_at: "crates/spyres-next-star/src/run.rs:269",
    },
    ReceiptedControl {
        group: "controls",
        name: "van_loon_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "controls",
        name: "vink_scaling_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:2325",
    },
    ReceiptedControl {
        group: "eos",
        name: "skye_solid_mixing_rule",
        receipted_at: "crates/spyres-next-star/src/run.rs:238",
    },
    ReceiptedControl {
        group: "eos",
        name: "use_freeeos",
        receipted_at: "crates/spyres-next-star/src/run.rs:214",
    },
    ReceiptedControl {
        group: "eos",
        name: "use_opal_scvh",
        receipted_at: "crates/spyres-next-star/src/run.rs:232",
    },
    ReceiptedControl {
        group: "eos",
        name: "use_pc",
        receipted_at: "crates/spyres-next-star/src/run.rs:226",
    },
    ReceiptedControl {
        group: "eos",
        name: "use_skye",
        receipted_at: "crates/spyres-next-star/src/run.rs:220",
    },
    ReceiptedControl {
        group: "kap",
        name: "kap_co_prefix",
        receipted_at: "crates/spyres-next-star/src/run.rs:261",
    },
    ReceiptedControl {
        group: "kap",
        name: "kap_file_prefix",
        receipted_at: "crates/spyres-next-star/src/run.rs:245",
    },
    ReceiptedControl {
        group: "kap",
        name: "kap_lowt_prefix",
        receipted_at: "crates/spyres-next-star/src/run.rs:253",
    },
    ReceiptedControl {
        group: "kap",
        name: "use_type2_opacities",
        receipted_at: "crates/spyres-next-star/src/run.rs:269",
    },
    ReceiptedControl {
        group: "kap",
        name: "use_zbase_for_type1",
        receipted_at: "crates/spyres-next-star/src/run.rs:275",
    },
    ReceiptedControl {
        group: "star_job",
        name: "auto_extend_net",
        receipted_at: "crates/spyres-next-star/src/run.rs:3973",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_d_omega_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3580",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_initial_d_omega_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3586",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_initial_net",
        receipted_at: "crates/spyres-next-star/src/run.rs:197",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_initial_rotation_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3489",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_initial_v_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3971",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_initial_z",
        receipted_at: "crates/spyres-next-star/src/init_mod.rs:1763",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_net",
        receipted_at: "crates/spyres-next-star/src/run.rs:192",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_rotation_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3489",
    },
    ReceiptedControl {
        group: "star_job",
        name: "change_v_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3969",
    },
    ReceiptedControl {
        group: "star_job",
        name: "new_d_omega_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3574",
    },
    ReceiptedControl {
        group: "star_job",
        name: "new_net_name",
        receipted_at: "crates/spyres-next-star/src/run.rs:192",
    },
    ReceiptedControl {
        group: "star_job",
        name: "new_omega_div_omega_crit",
        receipted_at: "crates/spyres-next-star/src/run.rs:3489",
    },
    ReceiptedControl {
        group: "star_job",
        name: "new_rotation_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3489",
    },
    ReceiptedControl {
        group: "star_job",
        name: "new_v_flag",
        receipted_at: "crates/spyres-next-star/src/run.rs:3964",
    },
    ReceiptedControl {
        group: "star_job",
        name: "new_z",
        receipted_at: "crates/spyres-next-star/src/init_mod.rs:1757",
    },
    ReceiptedControl {
        group: "star_job",
        name: "set_near_zams_omega_div_omega_crit_steps",
        receipted_at: "crates/spyres-next-star/src/run.rs:3489",
    },
    ReceiptedControl {
        group: "star_job",
        name: "set_tau_factor",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2117",
    },
    ReceiptedControl {
        group: "star_job",
        name: "set_to_this_tau_factor",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2111",
    },
    ReceiptedControl {
        group: "star_job",
        name: "use_special_weak_rates",
        receipted_at: "crates/spyres-next-star/src/run.rs:192",
    },
    ReceiptedControl {
        group: "star_job",
        name: "years_for_initial_dt",
        receipted_at: "crates/spyres-next-lab/src/star_run.rs:2208",
    },
    ReceiptedControl {
        group: "star_job",
        name: "new_omega",
        receipted_at: "crates/spyres-next-star/src/rotation_run.rs:148",
    },
    ReceiptedControl {
        group: "star_job",
        name: "relax_omega_max_yrs_dt",
        receipted_at: "crates/spyres-next-star/src/relax_omega.rs:108",
    },
    ReceiptedControl {
        group: "star_job",
        name: "remove_initial_center_by_entropy",
        receipted_at: "crates/spyres-next-star/src/init_mod.rs:1930",
    },
    ReceiptedControl {
        group: "star_job",
        name: "remove_initial_center_by_temperature",
        receipted_at: "crates/spyres-next-star/src/init_mod.rs:1692",
    },
    ReceiptedControl {
        group: "star_job",
        name: "set_initial_omega",
        receipted_at: "crates/spyres-next-star/src/rotation_run.rs:148",
    },
    ReceiptedControl {
        group: "star_job",
        name: "set_initial_surface_rotation_v",
        receipted_at: "crates/spyres-next-star/src/rotation_run.rs:148",
    },
    ReceiptedControl {
        group: "star_job",
        name: "set_initial_omega_div_omega_crit",
        receipted_at: "crates/spyres-next-star/src/rotation_run.rs:148",
    },
    ReceiptedControl {
        group: "star_job",
        name: "set_initial_tau_factor",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2083",
    },
    ReceiptedControl {
        group: "controls",
        name: "do_phase_separation",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "do_phase_separation_heating",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "do_premix_heating",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "do_starspots",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "include_composition_in_eps_grav",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "overshoot_zone_type",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "predictive_zone_type",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "remove_embedded_semiconvection",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "remove_mixing_glitches",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "screening_mode",
        receipted_at: "crates/spyres-next-star/src/run.rs:190",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_op_mono_alt_get_kap",
        receipted_at: "crates/spyres-next-star/src/run.rs:190",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_simple_es_for_kap",
        receipted_at: "crates/spyres-next-star/src/run.rs:190",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_superad_reduction",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_time_centered_eps_grav",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "kap",
        name: "aesopus_filename",
        receipted_at: "crates/spyres-next-star/src/run.rs:190",
    },
    ReceiptedControl {
        group: "controls",
        name: "atm_irradiated_opacity",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "stop_at_phase_c_burn",
        receipted_at: "crates/spyres-next-star/src/run.rs:3125",
    },
    ReceiptedControl {
        group: "controls",
        name: "stop_at_phase_ne_burn",
        receipted_at: "crates/spyres-next-star/src/run.rs:3125",
    },
    ReceiptedControl {
        group: "controls",
        name: "stop_at_phase_o_burn",
        receipted_at: "crates/spyres-next-star/src/run.rs:3125",
    },
    ReceiptedControl {
        group: "controls",
        name: "stop_at_phase_tp_agb",
        receipted_at: "crates/spyres-next-star/src/run.rs:3125",
    },
    ReceiptedControl {
        group: "controls",
        name: "surf_avg_tau",
        receipted_at: "crates/spyres-next-star/src/run.rs:2938",
    },
    ReceiptedControl {
        group: "controls",
        name: "surf_avg_tau_min",
        receipted_at: "crates/spyres-next-star/src/run.rs:2932",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_compression_outer_bc",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_dprad_dm_form_of_t_gradient_eqn",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_fixed_vsurf_outer_bc",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_momentum_outer_bc",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "accreted_material_j",
        receipted_at: "crates/spyres-next-star/src/run.rs:4121",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_accreted_material_j",
        receipted_at: "crates/spyres-next-star/src/run.rs:4121",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_adjust_mdot",
        receipted_at: "crates/spyres-next-star/src/run.rs:4792",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_alpha_mlt",
        receipted_at: "crates/spyres-next-star/src/run.rs:3912",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_wind",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2216",
    },
    ReceiptedControl {
        group: "controls",
        name: "relax_hard_limits_after_retry",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:1958",
    },
    ReceiptedControl {
        group: "controls",
        name: "min_q_for_k_const_mass",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2293",
    },
    ReceiptedControl {
        group: "controls",
        name: "max_q_for_k_const_mass",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2293",
    },
    ReceiptedControl {
        group: "controls",
        name: "max_logt_for_k_const_mass",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2293",
    },
    ReceiptedControl {
        group: "controls",
        name: "delta_lg_star_mass_limit",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2293",
    },
    ReceiptedControl {
        group: "star_job",
        name: "load_model_filename",
        receipted_at: "crates/spyres-next-lab/src/star_run.rs:1995",
    },
    ReceiptedControl {
        group: "star_job",
        name: "load_saved_model",
        receipted_at: "crates/spyres-next-lab/src/star_run.rs:1995",
    },
    ReceiptedControl {
        group: "star_job",
        name: "set_initial_dt",
        receipted_at: "crates/spyres-next-star/src/init_mod.rs:1711",
    },
    ReceiptedControl {
        group: "star_job",
        name: "use_3a_fl87",
        receipted_at: "crates/spyres-next-star/src/species.rs:394",
    },
    ReceiptedControl {
        group: "controls",
        name: "mlt_make_surface_no_mixing",
        receipted_at: "crates/spyres-next-star/src/recipe.rs:2603",
    },
    ReceiptedControl {
        group: "controls",
        name: "op_mono_method",
        receipted_at: "crates/spyres-next-star/src/run.rs:289",
    },
    ReceiptedControl {
        group: "controls",
        name: "rsp_relax_initial_model",
        receipted_at: "crates/spyres-next-lab/src/star_run.rs:1174",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_cgrav",
        receipted_at: "crates/spyres-next-star/src/run.rs:3638",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_mesh_delta_coeff_factor",
        receipted_at: "crates/spyres-next-star/src/run.rs:3622",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_rsp_build_model",
        receipted_at: "crates/spyres-next-lab/src/star_run.rs:1180",
    },
    ReceiptedControl {
        group: "controls",
        name: "use_other_rsp_linear_analysis",
        receipted_at: "crates/spyres-next-lab/src/star_run.rs:1186",
    },
    ReceiptedControl {
        group: "eos",
        name: "use_simple_skye_blends",
        receipted_at: "crates/spyres-next-star/src/run.rs:250",
    },
    ReceiptedControl {
        group: "star_job",
        name: "create_rsp_model",
        receipted_at: "crates/spyres-next-lab/src/star_run.rs:1168",
    },
    ReceiptedControl {
        group: "star_job",
        name: "near_zams_relax_initial_surface_rotation_v",
        receipted_at: "crates/spyres-next-star/src/run.rs:3730",
    },
    ReceiptedControl {
        group: "star_job",
        name: "near_zams_relax_omega_div_omega_crit",
        receipted_at: "crates/spyres-next-star/src/run.rs:3736",
    },
    ReceiptedControl {
        group: "star_job",
        name: "remove_center_set_zero_v_center",
        receipted_at: "crates/spyres-next-star/src/init_mod.rs:1769",
    },
    ReceiptedControl {
        group: "star_job",
        name: "required_termination_code_string",
        receipted_at: "crates/spyres-next-lab/src/star_run.rs:4070",
    },
];

/// Every other `(group, base_name)` that intake can classify `Class::Honoured`.
pub const UNRECEIPTED_HONOURED: &[UnreceiptedControl] = &[
    UnreceiptedControl {
        group: "colors",
        name: "use_colors",
        used_at: "crates/spyres-next-lab/src/colors_out.rs:248",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accrete_given_mass_fractions",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2196",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "adv_net",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4135",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_conv_vel_div_csound",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5930",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_conv_vel_div_csound_maxq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5942",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_surface_cell_dq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5919",
    },
    UnreceiptedControl {
        group: "controls",
        name: "retry_for_v_above_clight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5953",
    },
    UnreceiptedControl {
        group: "eos",
        name: "mass_fraction_limit_for_skye",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:163",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accrete_same_as_surface",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2195",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accretion_dump_missing_metals_into_heaviest",
        used_at: "crates/spyres-next-star/src/accretion.rs:39",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accretion_h1",
        used_at: "crates/spyres-next-star/src/accretion.rs:24",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accretion_h2",
        used_at: "crates/spyres-next-star/src/accretion.rs:24",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accretion_he3",
        used_at: "crates/spyres-next-star/src/accretion.rs:24",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accretion_he4",
        used_at: "crates/spyres-next-star/src/accretion.rs:24",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accretion_species_id",
        used_at: "crates/spyres-next-lab/src/intake/initial.rs:99",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accretion_species_xa",
        used_at: "crates/spyres-next-lab/src/intake/initial.rs:100",
    },
    UnreceiptedControl {
        group: "controls",
        name: "accretion_zfracs",
        used_at: "crates/spyres-next-star/src/accretion.rs:33",
    },
    UnreceiptedControl {
        group: "controls",
        name: "adjust_j_fraction",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:429",
    },
    UnreceiptedControl {
        group: "controls",
        name: "adjust_j_q_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:478",
    },
    UnreceiptedControl {
        group: "controls",
        name: "adjust_j_q_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:477",
    },
    UnreceiptedControl {
        group: "controls",
        name: "alt_scale_height_flag",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2254",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_d_mix_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:359",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_gradmu_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:360",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_dsi_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:330",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_es_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:333",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:337",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_gsf_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:334",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_j_non_rot_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:356",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_j_rot_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:353",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_non_rotation_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:340",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_omega_non_rot_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:350",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_omega_rot_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:345",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_sh_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:331",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_ssi_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:332",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_st_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:335",
    },
    UnreceiptedControl {
        group: "controls",
        name: "am_nu_visc_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:336",
    },
    UnreceiptedControl {
        group: "controls",
        name: "angular_momentum_error_retry",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:445",
    },
    UnreceiptedControl {
        group: "controls",
        name: "angular_momentum_error_warn",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:440",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_irradiated_errtol",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2434",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_irradiated_kap_v",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2431",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_irradiated_kap_v_div_kap_th",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2432",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_irradiated_max_iters",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2435",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_irradiated_p_surf",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2433",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_irradiated_t_eq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2430",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_t_tau_errtol",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1505",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_t_tau_max_iters",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1506",
    },
    UnreceiptedControl {
        group: "controls",
        name: "atm_t_tau_max_steps",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1507",
    },
    UnreceiptedControl {
        group: "controls",
        name: "burn_steps_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:321",
    },
    UnreceiptedControl {
        group: "controls",
        name: "burn_steps_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:320",
    },
    UnreceiptedControl {
        group: "controls",
        name: "calculate_brunt_b",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2194",
    },
    UnreceiptedControl {
        group: "controls",
        name: "calculate_brunt_n2",
        used_at: "crates/spyres-next-lab/src/intake/silent.rs:41",
    },
    UnreceiptedControl {
        group: "controls",
        name: "center_avg_value_dq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5853",
    },
    UnreceiptedControl {
        group: "controls",
        name: "center_r_lower_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:286",
    },
    UnreceiptedControl {
        group: "controls",
        name: "cgs_thermal_diffusion_eta_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "cgs_thermal_diffusion_eta_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "check_remnant_only_for_dt_div_min_dr_div_cs_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:490",
    },
    UnreceiptedControl {
        group: "controls",
        name: "clip_d_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2354",
    },
    UnreceiptedControl {
        group: "controls",
        name: "co_core_boundary_he4_fraction",
        used_at: "crates/spyres-next-lab/src/intake/infall.rs:29",
    },
    UnreceiptedControl {
        group: "controls",
        name: "column_depth_for_irradiation",
        used_at: "crates/spyres-next-lab/src/intake/irradiation.rs:58",
    },
    UnreceiptedControl {
        group: "controls",
        name: "conv_core_gap_dq_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2390",
    },
    UnreceiptedControl {
        group: "controls",
        name: "conv_premix_avoid_increase",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:283",
    },
    UnreceiptedControl {
        group: "controls",
        name: "conv_premix_fix_pgas",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:277",
    },
    UnreceiptedControl {
        group: "controls",
        name: "conv_premix_time_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:287",
    },
    UnreceiptedControl {
        group: "controls",
        name: "convective_bdy_dq_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2386",
    },
    UnreceiptedControl {
        group: "controls",
        name: "convective_bdy_min_dt_yrs",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2387",
    },
    UnreceiptedControl {
        group: "controls",
        name: "convective_bdy_weight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2385",
    },
    UnreceiptedControl {
        group: "controls",
        name: "cool_wind_full_on_t",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2424",
    },
    UnreceiptedControl {
        group: "controls",
        name: "corr_coeff_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:818",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_dsi_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2213",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_es_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:326",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_gsf_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:327",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_mix_ignore_diffusion",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_mix_rotation_max_logt_full_on",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:397",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_mix_rotation_min_logt_full_off",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:402",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_mix_rotation_min_tau_full_off",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:412",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_mix_rotation_min_tau_full_on",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:407",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_omega_mixing_across_convection_boundary",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2215",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_omega_mixing_rate",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2214",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_sh_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:324",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_ssi_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:325",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_st_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:328",
    },
    UnreceiptedControl {
        group: "controls",
        name: "d_visc_factor",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:329",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_dx_div_x_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:418",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_dx_div_x_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:417",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_dx_div_x_cntr_max",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:420",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_dx_div_x_cntr_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:419",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_dx_div_x_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:421",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_hr_ds_l",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:488",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_hr_ds_teff",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:489",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_hr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:487",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_hr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:486",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_star_mass_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:472",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xc_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:433",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xc_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:432",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xc_cntr_max",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:435",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xc_cntr_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:434",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xc_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:436",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xh_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:423",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xh_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:422",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xh_cntr_max",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:425",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xh_cntr_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:424",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xh_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:426",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xhe_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:428",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xhe_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:427",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xhe_cntr_max",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:430",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xhe_cntr_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:429",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xhe_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:431",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xne_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:438",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xne_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:437",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xne_cntr_max",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:440",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xne_cntr_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:439",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xne_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:441",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xo_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:443",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xo_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:442",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xo_cntr_max",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:445",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xo_cntr_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:444",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xo_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:446",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xsi_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:448",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xsi_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:447",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xsi_cntr_max",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:450",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xsi_cntr_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:449",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lg_xsi_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:451",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lge_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:355",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lge_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:354",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lge_limit_min_lge",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:356",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_h_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:366",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_h_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:365",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:480",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_he_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:371",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_he_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:370",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:479",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_limit_l_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:481",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_nuc_at_high_t_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:388",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_nuc_at_high_t_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:387",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_nuc_at_high_t_limit_lgt_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:389",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_nuc_cat_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:362",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_nuc_cat_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:361",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_nuc_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:386",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_nuc_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:385",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_power_photo_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:381",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_power_photo_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:380",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_z_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:376",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgl_z_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:375",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgp_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:399",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgp_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:398",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgp_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:346",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgp_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:345",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgp_limit_min_lgp",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:347",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:358",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:357",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgr_limit_min_lgr",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:359",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgrho_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:397",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgrho_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:396",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgrho_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:349",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgrho_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:348",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgrho_limit_min_lgrho",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:350",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:401",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:400",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_cntr_limit_only_after_near_zams",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:402",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:352",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:351",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_limit_min_lgt",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:353",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_max_at_high_t_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:409",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_max_at_high_t_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:408",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_max_at_high_t_limit_lgt_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:410",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_max_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:405",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_max_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:404",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_max_limit_lgt_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:406",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgt_max_limit_only_after_near_zams",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:407",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgteff_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:395",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_lgteff_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:394",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_log_eps_nuc_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:415",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_log_eps_nuc_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:414",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_m_lower_for_sig_min_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2222",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_m_upper_for_sig_min_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2221",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_mdot_atol",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:475",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_mdot_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:474",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_mdot_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:473",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_mdot_rtol",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:476",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xc_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:459",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xc_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:458",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xc_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:460",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xh_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:453",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xh_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:452",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xh_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:454",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xhe_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:456",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xhe_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:455",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xhe_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:457",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xne_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:462",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xne_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:461",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xne_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:463",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xo_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:465",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xo_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:464",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xo_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:466",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xsi_cntr_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:468",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xsi_cntr_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:467",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_xsi_drop_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:469",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_ye_hight_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:412",
    },
    UnreceiptedControl {
        group: "controls",
        name: "delta_ye_hight_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:411",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_ad_boost_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2935",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_ad_dm_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2935",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_ad_dm_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2935",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_calculates_ionization",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2912",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_class_a_max",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_class_representative",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_dt_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_gamma_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_gamma_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_gt_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2934",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_iters_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:325",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_iters_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:324",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_max_t_for_radaccel",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3140",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_max_z_for_radaccel",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3151",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_min_dq_at_surface",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_min_dq_ratio_at_surface",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_min_t_at_surface",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_min_t_for_radaccel",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3151",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_min_z_for_radaccel",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3151",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_nsmooth_typical_charge",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_num_classes",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_screening_for_radaccel",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3151",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_sig_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2934",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_steps_hard_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3024",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_steps_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:322",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_t_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_t_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_upwind_abs_v_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2938",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_use_caplan",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2916",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_use_cgs_solver",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2898",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_use_full_net",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2898",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_use_iben_macdonald",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2897",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_use_paquette",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2896",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_v_max",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_vlimit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_vlimit_dm_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "diffusion_vlimit_dm_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dl_div_l_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:342",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dl_div_l_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:341",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dl_div_l_limit_min_l",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:343",
    },
    UnreceiptedControl {
        group: "controls",
        name: "do_adjust_j_lost",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:428",
    },
    UnreceiptedControl {
        group: "controls",
        name: "drag_coefficient",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:125",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dt_div_dt_cell_collapse_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:483",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dt_div_dt_cell_collapse_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:482",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dt_div_min_dr_div_cs_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:485",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dt_div_min_dr_div_cs_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:484",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_decreases_only",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:331",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_div_x_at_high_t_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:336",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_div_x_at_high_t_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:335",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_div_x_at_high_t_limit_lgt_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:337",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_div_x_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:334",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_div_x_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:333",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_div_x_limit_min_x",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:332",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:330",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:329",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_limit_min_x",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:328",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_limit_species",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:327",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_mix_dist_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:338",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_nuc_drop_hard_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:493",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_nuc_drop_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:492",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_nuc_drop_limit_at_high_t",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:494",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_nuc_drop_max_a_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:496",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_nuc_drop_min_x_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:495",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dx_nuc_drop_min_yrs_for_dt",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:497",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dxdt_nuc_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:315",
    },
    UnreceiptedControl {
        group: "controls",
        name: "emesh_data_for_op_mono_path",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2294",
    },
    UnreceiptedControl {
        group: "controls",
        name: "envelope_mass_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:252",
    },
    UnreceiptedControl {
        group: "controls",
        name: "eps_grav_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2243",
    },
    UnreceiptedControl {
        group: "controls",
        name: "eps_mdot_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2426",
    },
    UnreceiptedControl {
        group: "controls",
        name: "eps_mdot_leak_frac_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2427",
    },
    UnreceiptedControl {
        group: "controls",
        name: "eps_nuc_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4956",
    },
    UnreceiptedControl {
        group: "controls",
        name: "eps_wd_sedimentation_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2888",
    },
    UnreceiptedControl {
        group: "controls",
        name: "fe56ec_fake_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2271",
    },
    UnreceiptedControl {
        group: "controls",
        name: "fe_core_boundary_si28_fraction",
        used_at: "crates/spyres-next-lab/src/intake/infall.rs:30",
    },
    UnreceiptedControl {
        group: "controls",
        name: "fe_core_infall_limit",
        used_at: "crates/spyres-next-lab/src/intake/infall.rs:4",
    },
    UnreceiptedControl {
        group: "controls",
        name: "fe_core_infall_mass",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2285",
    },
    UnreceiptedControl {
        group: "controls",
        name: "force_timestep",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:307",
    },
    UnreceiptedControl {
        group: "controls",
        name: "fspot",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2461",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gamma_center_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:237",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gold_solver_iters_timestep_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:319",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_age_fraction",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2200",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_beta1",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2203",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_beta2",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2205",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_dbeta",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2207",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_dlambda",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2206",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_f1",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2197",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_f2",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2199",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_lambda1",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2202",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_lambda2",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2204",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_max_center_h1",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2208",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_max_change",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2201",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_max_log_tau_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2212",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_max_logt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2210",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_min_center_he4",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2209",
    },
    UnreceiptedControl {
        group: "controls",
        name: "gradt_excess_min_log_tau_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2211",
    },
    UnreceiptedControl {
        group: "controls",
        name: "hb_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:249",
    },
    UnreceiptedControl {
        group: "controls",
        name: "he_core_boundary_h1_fraction",
        used_at: "crates/spyres-next-lab/src/intake/infall.rs:28",
    },
    UnreceiptedControl {
        group: "controls",
        name: "he_core_mass_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:253",
    },
    UnreceiptedControl {
        group: "controls",
        name: "he_layer_mass_lower_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:263",
    },
    UnreceiptedControl {
        group: "controls",
        name: "henyey_mlt_nu_param",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2317",
    },
    UnreceiptedControl {
        group: "controls",
        name: "henyey_mlt_y_param",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2318",
    },
    UnreceiptedControl {
        group: "controls",
        name: "high_logt_op_mono_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2295",
    },
    UnreceiptedControl {
        group: "controls",
        name: "high_logt_op_mono_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2296",
    },
    UnreceiptedControl {
        group: "controls",
        name: "hot_wind_full_on_t",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2425",
    },
    UnreceiptedControl {
        group: "controls",
        name: "hydro_mtx_max_allowed_abs_dlogrho",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2252",
    },
    UnreceiptedControl {
        group: "controls",
        name: "hydro_mtx_max_allowed_abs_dlogt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2251",
    },
    UnreceiptedControl {
        group: "controls",
        name: "hydro_mtx_max_allowed_logrho",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2247",
    },
    UnreceiptedControl {
        group: "controls",
        name: "hydro_mtx_max_allowed_logt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2246",
    },
    UnreceiptedControl {
        group: "controls",
        name: "hydro_mtx_min_allowed_logrho",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2249",
    },
    UnreceiptedControl {
        group: "controls",
        name: "hydro_mtx_min_allowed_logt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2248",
    },
    UnreceiptedControl {
        group: "controls",
        name: "implicit_mdot_boost",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:635",
    },
    UnreceiptedControl {
        group: "controls",
        name: "include_l_in_correction_limits",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4950",
    },
    UnreceiptedControl {
        group: "controls",
        name: "include_l_in_velocity_time_centering",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2229",
    },
    UnreceiptedControl {
        group: "controls",
        name: "include_mlt_corr_to_tdc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2312",
    },
    UnreceiptedControl {
        group: "controls",
        name: "include_mlt_in_velocity_time_centering",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2230",
    },
    UnreceiptedControl {
        group: "controls",
        name: "include_mlt_pturb_in_thermodynamic_gradients",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1206",
    },
    UnreceiptedControl {
        group: "controls",
        name: "include_p_in_velocity_time_centering",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2228",
    },
    UnreceiptedControl {
        group: "controls",
        name: "include_u_in_correction_limits",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:129",
    },
    UnreceiptedControl {
        group: "controls",
        name: "include_v_in_correction_limits",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:87",
    },
    UnreceiptedControl {
        group: "controls",
        name: "initial_he3",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2446",
    },
    UnreceiptedControl {
        group: "controls",
        name: "initial_mass",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2443",
    },
    UnreceiptedControl {
        group: "controls",
        name: "initial_y",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2445",
    },
    UnreceiptedControl {
        group: "controls",
        name: "initial_z",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2444",
    },
    UnreceiptedControl {
        group: "controls",
        name: "irradiation_flux",
        used_at: "crates/spyres-next-lab/src/intake/irradiation.rs:57",
    },
    UnreceiptedControl {
        group: "controls",
        name: "iwind_lambda",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:667",
    },
    UnreceiptedControl {
        group: "controls",
        name: "iwind_tolerance",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:658",
    },
    UnreceiptedControl {
        group: "controls",
        name: "l_theta_for_velocity_time_centering",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2232",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_h_burn_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:367",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_h_burn_relative_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:369",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_h_drop_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:368",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_he_burn_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:372",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_he_burn_relative_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:374",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_he_drop_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:373",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_nuc_burn_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:390",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_nuc_cat_burn_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:363",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_nuc_drop_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:391",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_nuc_mix_dist_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:364",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_power_photo_burn_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:382",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_power_photo_drop_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:383",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_z_burn_min",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:377",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_z_burn_relative_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:379",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgl_z_drop_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:378",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgt_hi_for_set_new_abundances",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2497",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lgt_lo_for_set_new_abundances",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2496",
    },
    UnreceiptedControl {
        group: "controls",
        name: "limit_overshoot_hp_using_size_of_convection_zone",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2988",
    },
    UnreceiptedControl {
        group: "controls",
        name: "lnuc_div_l_zams_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2405",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_center_density_upper_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:236",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_center_temp_lower_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:234",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_center_temp_upper_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:233",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_l_lower_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2451",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_l_upper_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2392",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_max_temp_upper_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:238",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_psurf_upper_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:257",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_rsurf_upper_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2630",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_teff_lower_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2449",
    },
    UnreceiptedControl {
        group: "controls",
        name: "log_teff_upper_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2450",
    },
    UnreceiptedControl {
        group: "controls",
        name: "logt_max_for_min_xa_hard_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:812",
    },
    UnreceiptedControl {
        group: "controls",
        name: "logt_max_for_standard_mesh_delta_coeff",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2277",
    },
    UnreceiptedControl {
        group: "controls",
        name: "logt_max_for_sum_xa_hard_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:816",
    },
    UnreceiptedControl {
        group: "controls",
        name: "logt_min_for_hight_mesh_delta_coeff",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2278",
    },
    UnreceiptedControl {
        group: "controls",
        name: "logt_min_for_min_xa_hard_limit_for_hight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:813",
    },
    UnreceiptedControl {
        group: "controls",
        name: "logt_min_for_sum_xa_hard_limit_for_hight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:817",
    },
    UnreceiptedControl {
        group: "controls",
        name: "low_logt_op_mono_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2297",
    },
    UnreceiptedControl {
        group: "controls",
        name: "low_logt_op_mono_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2298",
    },
    UnreceiptedControl {
        group: "controls",
        name: "make_gradr_sticky_in_solver_iters",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2272",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mass_lower_limit_for_min_d_mix",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2363",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mass_upper_limit_for_min_d_mix",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2364",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_abar_for_burning",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2282",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_abs_rel_run_e_err",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2406",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_age",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2452",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_age_in_seconds",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1117",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_allowed_nz",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2280",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_center_cell_dq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2382",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_delta_m_to_bdy_for_sig_min_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2220",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_delta_x_for_merge",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2275",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_dq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2374",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_dropout_gradl_sub_grada",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2358",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_dt_yrs_for_velocity_logt_lower_bound",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:77",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_lgt_for_lgl_nuc_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:392",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_logt_for_k_below_const_q",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4650",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_logt_for_net",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2281",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_mdot_jump_for_rotation",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:147",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_mdot_redo_cnt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:608",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_model_number",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2391",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_num_merge_cells",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2261",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_num_merge_surface_cells",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2262",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_number_retries",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4716",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_q_for_convection_with_hydro_on",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:26",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_q_for_d_omega_zero_in_convection_region",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:392",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_q_for_dt_div_min_dr_div_cs_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:489",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_rel_delta_ie_for_mesh_total_energy_balance",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2264",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_rotational_mdot_boost",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:450",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_safe_logt_for_rates",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2283",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_surface_cell_dq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2383",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_timestep",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:306",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_timestep_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:300",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_timestep_factor_at_high_t",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:301",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_tries_for_implicit_wind",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:646",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_v_div_cs_for_convection",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:25",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_v_for_convection",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:24",
    },
    UnreceiptedControl {
        group: "controls",
        name: "max_years_for_timestep",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:305",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mdot_omega_power",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:449",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mdot_revise_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:626",
    },
    UnreceiptedControl {
        group: "controls",
        name: "merge_if_dlnr_too_small",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4640",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_adjust_get_t_from_e",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2263",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_delta_coeff",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2371",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_delta_coeff_factor_smooth_iters",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2388",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_delta_coeff_for_hight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2384",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_3alf_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:963",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_ar_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:972",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_c_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:964",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_ca_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:973",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_cr_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:975",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_fe_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:976",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_mg_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:969",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_n_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:965",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_na_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:968",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_ne_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:967",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_o_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:966",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_s_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:971",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_si_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:970",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_burn_ti_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:974",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_cc_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:977",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_cno_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:962",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_co_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:978",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_eps_dlogp_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:990",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_eps_dlogp_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:989",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_eps_min_for_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:988",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_oo_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:979",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_other_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:982",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_photo_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:981",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_pnhe4_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:980",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlog_pp_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:961",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlogx_dlogp_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5243",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlogx_dlogp_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5245",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_dlogx_dlogp_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5244",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_logx_min_for_extra",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5242",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_logx_species",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5241",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_max_allowed_ratio",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2375",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_min_dlnr",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5813",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mesh_ok_to_merge",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2381",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:492",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:491",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_allowed_varcontrol_target",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:297",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_center_ye_for_min_d_mix",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2365",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_convective_gap",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2355",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_d_mix",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2362",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_dq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2373",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_dq_for_xa",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2276",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_dq_for_xa_convective",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2372",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_j_div_delta_j",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:431",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_k_for_dt_div_min_dr_div_cs_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:487",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_kap_for_dprad_dm_eqn",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:95",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_lgt_for_lgl_power_photo_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:384",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_logt_for_hydro_mtx_max_allowed",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2250",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_logt_for_make_gradr_sticky_in_solver_iters",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2273",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_logt_for_max_timestep_factor_at_high_t",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:302",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_overshoot_q",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2329",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_q_for_adjust_j_lost",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:430",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_q_for_drag",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:147",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_q_for_dt_div_min_dr_div_cs_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:488",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_q_for_k_below_const_q",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4647",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_semiconvection_gap",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2359",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_t_for_fe56ec_fake_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2274",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_thermohaline_dropout",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2357",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_thermohaline_gap",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2356",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_timestep_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:303",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_timestep_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2393",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_xa_for_wd_sedimentation_heating",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2888",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_xa_hard_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:810",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_xa_hard_limit_for_hight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:811",
    },
    UnreceiptedControl {
        group: "controls",
        name: "min_years_dt_for_redo_mdot",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:616",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mint_for_hight_ye_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:413",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mix_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:314",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mlt_pturb_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2253",
    },
    UnreceiptedControl {
        group: "controls",
        name: "mlt_use_rotation_correction",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:425",
    },
    UnreceiptedControl {
        group: "controls",
        name: "neg_mass_fraction_hold",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:310",
    },
    UnreceiptedControl {
        group: "controls",
        name: "net_logtcut_lim",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2288",
    },
    UnreceiptedControl {
        group: "controls",
        name: "net_logtcut_lo",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2287",
    },
    UnreceiptedControl {
        group: "controls",
        name: "never_skip_hard_limits",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:311",
    },
    UnreceiptedControl {
        group: "controls",
        name: "no_dedt_form_during_relax",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2244",
    },
    UnreceiptedControl {
        group: "controls",
        name: "no_mlt_below_shock",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:113",
    },
    UnreceiptedControl {
        group: "controls",
        name: "non_nuc_neu_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4966",
    },
    UnreceiptedControl {
        group: "controls",
        name: "num_accretion_species",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2120",
    },
    UnreceiptedControl {
        group: "controls",
        name: "num_cells_for_smooth_brunt_b",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2224",
    },
    UnreceiptedControl {
        group: "controls",
        name: "num_cells_for_smooth_gradl_composition_term",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2345",
    },
    UnreceiptedControl {
        group: "controls",
        name: "num_steps_to_hold_mesh_after_retry",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5831",
    },
    UnreceiptedControl {
        group: "controls",
        name: "okay_to_reduce_gradt_excess",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2198",
    },
    UnreceiptedControl {
        group: "controls",
        name: "okay_to_remesh",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2370",
    },
    UnreceiptedControl {
        group: "controls",
        name: "okay_to_remove_mixing_singleton",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2353",
    },
    UnreceiptedControl {
        group: "controls",
        name: "omega_function_weight",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:139",
    },
    UnreceiptedControl {
        group: "controls",
        name: "op_mono_data_cache_filename",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2292",
    },
    UnreceiptedControl {
        group: "controls",
        name: "op_mono_data_path",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2291",
    },
    UnreceiptedControl {
        group: "controls",
        name: "op_mono_min_x_to_include",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2299",
    },
    UnreceiptedControl {
        group: "controls",
        name: "op_split_burn_eps",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2267",
    },
    UnreceiptedControl {
        group: "controls",
        name: "op_split_burn_eps_nuc_infall_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2270",
    },
    UnreceiptedControl {
        group: "controls",
        name: "op_split_burn_min_t_for_variable_t_solver",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2269",
    },
    UnreceiptedControl {
        group: "controls",
        name: "op_split_burn_odescal",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2268",
    },
    UnreceiptedControl {
        group: "controls",
        name: "opacity_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1194",
    },
    UnreceiptedControl {
        group: "controls",
        name: "overshoot_alpha",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2334",
    },
    UnreceiptedControl {
        group: "controls",
        name: "overshoot_bdy_loc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2323",
    },
    UnreceiptedControl {
        group: "controls",
        name: "overshoot_d0",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2326",
    },
    UnreceiptedControl {
        group: "controls",
        name: "overshoot_d_min",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2328",
    },
    UnreceiptedControl {
        group: "controls",
        name: "overshoot_delta0",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2327",
    },
    UnreceiptedControl {
        group: "controls",
        name: "overshoot_f0",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2325",
    },
    UnreceiptedControl {
        group: "controls",
        name: "overshoot_zone_loc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2322",
    },
    UnreceiptedControl {
        group: "controls",
        name: "p_function_weight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2376",
    },
    UnreceiptedControl {
        group: "controls",
        name: "p_theta_for_velocity_time_centering",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2231",
    },
    UnreceiptedControl {
        group: "controls",
        name: "pextra_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2440",
    },
    UnreceiptedControl {
        group: "controls",
        name: "phase_separation_mixing_use_brunt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2192",
    },
    UnreceiptedControl {
        group: "controls",
        name: "phase_separation_no_diffusion",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2193",
    },
    UnreceiptedControl {
        group: "controls",
        name: "prune_bad_cz_min_hp_height",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4932",
    },
    UnreceiptedControl {
        group: "controls",
        name: "prune_bad_cz_min_log_eps_nuc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4948",
    },
    UnreceiptedControl {
        group: "controls",
        name: "power_he_burn_upper_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:262",
    },
    UnreceiptedControl {
        group: "controls",
        name: "power_nuc_burn_upper_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:260",
    },
    UnreceiptedControl {
        group: "controls",
        name: "predictive_avoid_reversal",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2342",
    },
    UnreceiptedControl {
        group: "controls",
        name: "predictive_bdy_loc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2338",
    },
    UnreceiptedControl {
        group: "controls",
        name: "predictive_bdy_q_max",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2340",
    },
    UnreceiptedControl {
        group: "controls",
        name: "predictive_bdy_q_min",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2339",
    },
    UnreceiptedControl {
        group: "controls",
        name: "predictive_ingestion_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2344",
    },
    UnreceiptedControl {
        group: "controls",
        name: "predictive_limit_ingestion",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2343",
    },
    UnreceiptedControl {
        group: "controls",
        name: "predictive_zone_loc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2337",
    },
    UnreceiptedControl {
        group: "controls",
        name: "premix_omega",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:432",
    },
    UnreceiptedControl {
        group: "controls",
        name: "reaction_neuqs_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1196",
    },
    UnreceiptedControl {
        group: "controls",
        name: "relax_max_number_retries",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5279",
    },
    UnreceiptedControl {
        group: "controls",
        name: "remesh_max_allowed_logt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2279",
    },
    UnreceiptedControl {
        group: "controls",
        name: "remove_small_d_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2351",
    },
    UnreceiptedControl {
        group: "controls",
        name: "report_max_infall_inside_fe_core",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2286",
    },
    UnreceiptedControl {
        group: "controls",
        name: "restore_mesh_on_retry",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5824",
    },
    UnreceiptedControl {
        group: "controls",
        name: "retry_hold",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:309",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rotational_mdot_boost_fac",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:457",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rotational_mdot_kh_fac",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:456",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_alfa",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3293",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_alfac",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3294",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_alfad",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3296",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_alfam",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3299",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_alfap",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3297",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_alfas",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3295",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_alfat",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3298",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_arnd",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3319",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_avel",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3318",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_cq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3301",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_default_periodlin",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3322",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_do_check_omega",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3338",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_dq_1_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3283",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_efl0",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3303",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_fixed_psurf",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3331",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_fraction_1st_overtone",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3316",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_fraction_2nd_overtone",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3317",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_gam",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3312",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_gammar",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3300",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_grekm_avg_abs_frac_new",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3345",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_initial_dt_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3324",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_kap_density_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3339",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_kick_vsurf_km_per_sec",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3315",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_l",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3276",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_mass",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3274",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_dt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3328",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_dt_times_min_dr_div_cs",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3326",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_dt_times_min_rad_diff_time",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3327",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_inner_scale_tries",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3285",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_iters_per_try",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3336",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_logt_for_opacity_factor_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3344",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_logt_for_opacity_factor_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3343",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_num_periods",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3347",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_outer_dm_tries",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3284",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_max_retries_per_step",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3337",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_min_deltar_for_periods",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3346",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_min_logt_for_opacity_factor_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3341",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_min_logt_for_opacity_factor_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3342",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_min_tau_for_turbulent_flux",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3314",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_mode_for_setting_periodlin",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3321",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_nmodes",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3320",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_nz",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3279",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_nz_div_ibotom",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3313",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_nz_outer",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3280",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_opacity_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3340",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_psurf",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3332",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_relax_adjust_inner_mass_distribution",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3292",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_relax_alfap_before_alfat",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3289",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_relax_dm_tolerance",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3291",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_relax_max_tries",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3290",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_set_psurf_to_multiple_of_initial_p1",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3333",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_surface_tau",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3334",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_t_anchor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3281",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_t_anchor_tolerance",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3286",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_t_inner",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3282",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_t_inner_tolerance",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3287",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_target_steps_per_cycle",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3323",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_tau_surf_for_atm_grey_with_kap",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3330",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_teff",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3275",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_theta",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3304",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_thetae",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3306",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_thetaq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3307",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_thetat",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3305",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_thetau",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3308",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_tol_max_corr",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3335",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_use_atm_grey_with_kap_for_psurf",
        used_at: "crates/spyres-next-lab/src/intake/start.rs:2570",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_use_prad_for_psurf",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3329",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_v_div_cs_threshold_for_dt_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3325",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_wtc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3310",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_wtr",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3309",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_wtt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3311",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_x",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3277",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_z",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3278",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rsp_zsh",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3302",
    },
    UnreceiptedControl {
        group: "controls",
        name: "set_rho_to_dm_div_dv",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2265",
    },
    UnreceiptedControl {
        group: "controls",
        name: "sig_min_factor_for_high_tcenter",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2217",
    },
    UnreceiptedControl {
        group: "controls",
        name: "sig_term_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2389",
    },
    UnreceiptedControl {
        group: "controls",
        name: "simple_i_rot_flag",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:417",
    },
    UnreceiptedControl {
        group: "controls",
        name: "skip_rotation_in_convection_zones",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:363",
    },
    UnreceiptedControl {
        group: "controls",
        name: "smooth_d_dsi",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:366",
    },
    UnreceiptedControl {
        group: "controls",
        name: "smooth_d_es",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:369",
    },
    UnreceiptedControl {
        group: "controls",
        name: "smooth_d_gsf",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:370",
    },
    UnreceiptedControl {
        group: "controls",
        name: "smooth_d_omega",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:132",
    },
    UnreceiptedControl {
        group: "controls",
        name: "smooth_d_sh",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:367",
    },
    UnreceiptedControl {
        group: "controls",
        name: "smooth_d_ssi",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:368",
    },
    UnreceiptedControl {
        group: "controls",
        name: "smooth_d_st",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:371",
    },
    UnreceiptedControl {
        group: "controls",
        name: "smooth_nu_st",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:372",
    },
    UnreceiptedControl {
        group: "controls",
        name: "solver_iters_timestep_limit",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:318",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_avoid_repeated_remesh",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5041",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_hybrid_zoning",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5011",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_nz_r_core",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5025",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_okay_to_split_nz",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5036",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_r_core_cm",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5016",
    },
    UnreceiptedControl {
        group: "controls",
        name: "st_angsml",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:378",
    },
    UnreceiptedControl {
        group: "controls",
        name: "st_angsmt",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:379",
    },
    UnreceiptedControl {
        group: "controls",
        name: "star_mass_max_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2454",
    },
    UnreceiptedControl {
        group: "controls",
        name: "star_mass_min_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2453",
    },
    UnreceiptedControl {
        group: "controls",
        name: "star_species_mass_max_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2457",
    },
    UnreceiptedControl {
        group: "controls",
        name: "star_species_mass_max_limit_iso",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2458",
    },
    UnreceiptedControl {
        group: "controls",
        name: "star_species_mass_min_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2455",
    },
    UnreceiptedControl {
        group: "controls",
        name: "star_species_mass_min_limit_iso",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2456",
    },
    UnreceiptedControl {
        group: "controls",
        name: "steps_before_use_tdc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2301",
    },
    UnreceiptedControl {
        group: "controls",
        name: "steps_before_use_velocity_time_centering",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2227",
    },
    UnreceiptedControl {
        group: "controls",
        name: "stop_near_zams",
        used_at: "crates/spyres-next-star/src/run.rs:3125",
    },
    UnreceiptedControl {
        group: "controls",
        name: "sum_xa_hard_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:814",
    },
    UnreceiptedControl {
        group: "controls",
        name: "sum_xa_hard_limit_for_hight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:815",
    },
    UnreceiptedControl {
        group: "controls",
        name: "superad_reduction_diff_grads_limit",
        used_at: "crates/spyres-next-lab/src/intake/silent.rs:49",
    },
    UnreceiptedControl {
        group: "controls",
        name: "superad_reduction_gamma_inv_scale",
        used_at: "crates/spyres-next-lab/src/intake/silent.rs:48",
    },
    UnreceiptedControl {
        group: "controls",
        name: "superad_reduction_gamma_limit",
        used_at: "crates/spyres-next-lab/src/intake/silent.rs:46",
    },
    UnreceiptedControl {
        group: "controls",
        name: "superad_reduction_gamma_limit_scale",
        used_at: "crates/spyres-next-lab/src/intake/silent.rs:47",
    },
    UnreceiptedControl {
        group: "controls",
        name: "superad_reduction_limit",
        used_at: "crates/spyres-next-lab/src/intake/silent.rs:50",
    },
    UnreceiptedControl {
        group: "controls",
        name: "surface_avg_abundance_dq",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5842",
    },
    UnreceiptedControl {
        group: "controls",
        name: "surf_omega_div_omega_crit_limit",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:1188",
    },
    UnreceiptedControl {
        group: "controls",
        name: "surf_omega_div_omega_crit_tol",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:1199",
    },
    UnreceiptedControl {
        group: "controls",
        name: "t_function1_weight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2377",
    },
    UnreceiptedControl {
        group: "controls",
        name: "t_mix_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2366",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tcenter_max_for_sig_min_factor_full_off",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2219",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tcenter_min_for_sig_min_factor_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2218",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_alpha_c",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2305",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_alpha_d",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2302",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_alpha_m",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2307",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1304",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_alpha_pt",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2304",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_alpha_r",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2303",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_alpha_s",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2306",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_include_eturb_in_energy_equation",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2314",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_num_innermost_cells_forced_nonturbulent",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2315",
    },
    UnreceiptedControl {
        group: "controls",
        name: "tdc_num_outermost_cells_forced_nonturbulent",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2316",
    },
    UnreceiptedControl {
        group: "controls",
        name: "teff_lower_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2447",
    },
    UnreceiptedControl {
        group: "controls",
        name: "teff_upper_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2448",
    },
    UnreceiptedControl {
        group: "controls",
        name: "threshold_for_smooth_brunt_b",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2225",
    },
    UnreceiptedControl {
        group: "controls",
        name: "threshold_for_smooth_gradl_composition_term",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2346",
    },
    UnreceiptedControl {
        group: "controls",
        name: "time_delta_coeff",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:299",
    },
    UnreceiptedControl {
        group: "controls",
        name: "timestep_dt_factor",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:313",
    },
    UnreceiptedControl {
        group: "controls",
        name: "timestep_factor_for_retries",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:308",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_drag_energy",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:168",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_dt_low_pass_controller",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:304",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_fixed_psurf_outer_bc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1212",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_flux_limiting_with_dprad_dm_form",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:102",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_gold2_tolerances",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2442",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_gold_tolerances",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2441",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2258",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_gravity_rotation_correction",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:420",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_mass_corrections",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1203",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_other_build_initial_model",
        used_at: "crates/spyres-next-lab/src/intake/mod.rs:2048",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_other_diffusion",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2893",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_other_diffusion_coefficients",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2893",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_other_diffusion_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2893",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_other_surface_pt",
        used_at: "crates/spyres-next-lab/src/intake/mod.rs:2049",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_pvsc_art_visc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2245",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_rsp_l_eqn_outer_bc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1214",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_split_merge_amr",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4896",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_starting_composition_for_kap",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1202",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_tdc_enthalpy_flux_limiter",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2313",
    },
    UnreceiptedControl {
        group: "controls",
        name: "use_zero_pgas_outer_bc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1211",
    },
    UnreceiptedControl {
        group: "controls",
        name: "v_surf_div_v_esc_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:290",
    },
    UnreceiptedControl {
        group: "controls",
        name: "varcontrol_dt_limit_ratio_hard_max",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:298",
    },
    UnreceiptedControl {
        group: "controls",
        name: "varcontrol_target",
        used_at: "crates/spyres-next-star/src/mesa_limits/controls.rs:296",
    },
    UnreceiptedControl {
        group: "controls",
        name: "velocity_logt_lower_bound",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:18",
    },
    UnreceiptedControl {
        group: "controls",
        name: "velocity_q_upper_bound",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:16",
    },
    UnreceiptedControl {
        group: "controls",
        name: "velocity_tau_lower_bound",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:17",
    },
    UnreceiptedControl {
        group: "controls",
        name: "w_div_wcrit_max",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:415",
    },
    UnreceiptedControl {
        group: "controls",
        name: "w_div_wcrit_max2",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:416",
    },
    UnreceiptedControl {
        group: "controls",
        name: "warn_rates_for_high_temp",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2284",
    },
    UnreceiptedControl {
        group: "controls",
        name: "weak_rate_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1195",
    },
    UnreceiptedControl {
        group: "controls",
        name: "when_to_stop_atol",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2399",
    },
    UnreceiptedControl {
        group: "controls",
        name: "when_to_stop_rtol",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2398",
    },
    UnreceiptedControl {
        group: "controls",
        name: "x_ctrl",
        used_at: "crates/spyres-next-lab/src/intake/mod.rs:1661",
    },
    UnreceiptedControl {
        group: "controls",
        name: "x_integer_ctrl",
        used_at: "crates/spyres-next-lab/src/intake/mod.rs:1662",
    },
    UnreceiptedControl {
        group: "controls",
        name: "x_logical_ctrl",
        used_at: "crates/spyres-next-lab/src/intake/mod.rs:1663",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_central_lower_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2395",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_central_lower_limit_species",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2394",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_central_upper_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2397",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_central_upper_limit_species",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2396",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_clip_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:819",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_function_param",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2380",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_function_species",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2378",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_function_weight",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2379",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xa_scale",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2223",
    },
    UnreceiptedControl {
        group: "controls",
        name: "xspot",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2462",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_al",
        used_at: "crates/spyres-next-star/src/accretion.rs:55",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_ar",
        used_at: "crates/spyres-next-star/src/accretion.rs:60",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_b",
        used_at: "crates/spyres-next-star/src/accretion.rs:47",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_be",
        used_at: "crates/spyres-next-star/src/accretion.rs:46",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_c",
        used_at: "crates/spyres-next-star/src/accretion.rs:48",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_ca",
        used_at: "crates/spyres-next-star/src/accretion.rs:62",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_cl",
        used_at: "crates/spyres-next-star/src/accretion.rs:59",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_co",
        used_at: "crates/spyres-next-star/src/accretion.rs:69",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_cr",
        used_at: "crates/spyres-next-star/src/accretion.rs:66",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_cu",
        used_at: "crates/spyres-next-star/src/accretion.rs:71",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_f",
        used_at: "crates/spyres-next-star/src/accretion.rs:51",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_fe",
        used_at: "crates/spyres-next-star/src/accretion.rs:68",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_k",
        used_at: "crates/spyres-next-star/src/accretion.rs:61",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_li",
        used_at: "crates/spyres-next-star/src/accretion.rs:37",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_mg",
        used_at: "crates/spyres-next-star/src/accretion.rs:54",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_mn",
        used_at: "crates/spyres-next-star/src/accretion.rs:67",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_n",
        used_at: "crates/spyres-next-star/src/accretion.rs:49",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_na",
        used_at: "crates/spyres-next-star/src/accretion.rs:53",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_ne",
        used_at: "crates/spyres-next-star/src/accretion.rs:52",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_ni",
        used_at: "crates/spyres-next-star/src/accretion.rs:70",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_o",
        used_at: "crates/spyres-next-star/src/accretion.rs:50",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_p",
        used_at: "crates/spyres-next-star/src/accretion.rs:57",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_s",
        used_at: "crates/spyres-next-star/src/accretion.rs:58",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_sc",
        used_at: "crates/spyres-next-star/src/accretion.rs:63",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_si",
        used_at: "crates/spyres-next-star/src/accretion.rs:56",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_ti",
        used_at: "crates/spyres-next-star/src/accretion.rs:64",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_v",
        used_at: "crates/spyres-next-star/src/accretion.rs:65",
    },
    UnreceiptedControl {
        group: "controls",
        name: "z_fraction_zn",
        used_at: "crates/spyres-next-star/src/accretion.rs:37",
    },
    UnreceiptedControl {
        group: "controls",
        name: "zbase",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:700",
    },
    UnreceiptedControl {
        group: "eos",
        name: "logrho1_pc_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:121",
    },
    UnreceiptedControl {
        group: "eos",
        name: "logrho2_pc_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:121",
    },
    UnreceiptedControl {
        group: "eos",
        name: "logrho_min_for_all_skye",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:121",
    },
    UnreceiptedControl {
        group: "eos",
        name: "logrho_min_for_any_skye",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:121",
    },
    UnreceiptedControl {
        group: "eos",
        name: "mass_fraction_limit_for_pc",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2469",
    },
    UnreceiptedControl {
        group: "extras",
        name: "run_star_extras.f90",
        used_at: "crates/spyres-next-lab/src/intake/extras.rs:21",
    },
    UnreceiptedControl {
        group: "kap",
        name: "kap_blend_logt_lower_bdy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:700",
    },
    UnreceiptedControl {
        group: "kap",
        name: "kap_blend_logt_upper_bdy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:700",
    },
    UnreceiptedControl {
        group: "kap",
        name: "zbase",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2498",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "adjust_abundances_for_new_isos",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2478",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "adjust_tau_factor_to_surf_density",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1609",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "base_for_adjust_tau_factor_to_surf_density",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1610",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "change_initial_u_flag",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:46",
    },
    UnreceiptedControl {
        group: "controls",
        name: "alpha_rti_diffusion_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "alpha_rti_src_max_q",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "alpha_rti_src_min_q",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "alpha_rti_src_min_v_div_cs",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "base_of_inject_extra_ergs_sec",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:6249",
    },
    UnreceiptedControl {
        group: "controls",
        name: "composition_rti_diffusion_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dedt_rti_diffusion_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dlnddt_rti_diffusion_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "dudt_rti_diffusion_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "duration_for_inject_extra_ergs_sec",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:6249",
    },
    UnreceiptedControl {
        group: "controls",
        name: "fixed_vsurf",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:6138",
    },
    UnreceiptedControl {
        group: "controls",
        name: "inject_extra_ergs_sec",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:6249",
    },
    UnreceiptedControl {
        group: "controls",
        name: "inject_until_reach_model_with_total_energy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:6249",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_a",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_b",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_c",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_c_x0_frac",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_c_x_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_d",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_d_mix_floor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_dm_for_center_eta_nondecreasing",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_energy_floor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_log_max_boost",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_m_full_boost",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_m_no_boost",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_max_alpha",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_min_dm_behind_shock_for_full_on",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_min_m_for_d_mix_floor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_smooth_fraction",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_smooth_iterations",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "rti_smooth_mass",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5728",
    },
    UnreceiptedControl {
        group: "controls",
        name: "start_time_for_inject_extra_ergs_sec",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:6249",
    },
    UnreceiptedControl {
        group: "controls",
        name: "total_mass_for_inject_extra_ergs_sec",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:6249",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "change_initial_rti_flag",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4560",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "change_rti_flag",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4560",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "fallback_check_total_energy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4560",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "new_l_center",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4220",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "new_rti_flag",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4560",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "new_v_center",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4220",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "remove_fallback_at_each_step",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4581",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "remove_fallback_speed_limit",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4581",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_initial_l_center",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4220",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_initial_v_center",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4200",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "change_initial_w_div_wc_flag",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:274",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "change_u_flag",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:46",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "change_w_div_wc_flag",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:269",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "change_z",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4124",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "chem_name1",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3965",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "chem_name2",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3965",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "core_avg_eps",
        used_at: "crates/spyres-next-lab/src/intake/core.rs:23",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "core_avg_rho",
        used_at: "crates/spyres-next-lab/src/intake/core.rs:22",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "create_initial_model",
        used_at: "crates/spyres-next-lab/src/star_run.rs:2170",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "dlg_core_mass_per_step",
        used_at: "crates/spyres-next-lab/src/intake/core.rs:20",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "dlogtau_factor",
        used_at: "crates/spyres-next-lab/src/intake/start.rs:1334",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "dump_missing_metals_into_heaviest",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2486",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "electron_coulomb_corrections",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2474",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "enable_adaptive_network",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3990",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "initial_age",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3391",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "initial_h1",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2482",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "initial_h2",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2483",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "initial_he3",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2484",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "initial_he4",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2485",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "initial_model_number",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3396",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "initial_model_relax_num_steps",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2491",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "initial_zfracs",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4010",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "ion_coulomb_corrections",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2473",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "irrad_col_depth",
        used_at: "crates/spyres-next-lab/src/intake/irradiation.rs:33",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "limit_initial_dt",
        used_at: "crates/spyres-next-lab/src/star_run.rs:2208",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "mass_in_gm_for_create_initial_model",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2490",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "max_a_for_add",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3999",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "max_dt_for_relax_entropy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4560",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "max_n_for_add",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3999",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "max_steps_to_relax_entropy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4580",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "max_z_for_add",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3999",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "min_x_for_add",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3999",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "min_x_for_keep",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3999",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "min_x_for_n",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3999",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "near_zams_relax_omega",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:221",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "new_core_mass",
        used_at: "crates/spyres-next-star/src/relax_core.rs:133",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "new_cumulative_energy_error",
        used_at: "crates/spyres-next-lab/src/star_run.rs:3003",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "new_surface_rotation_v",
        used_at: "crates/spyres-next-star/src/rotation_run.rs:148",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "new_u_flag",
        used_at: "crates/spyres-next-lab/src/intake/table/velocity.rs:46",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "new_w_div_wc_flag",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:279",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "num_special_rate_factors",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:146",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "num_steps_to_relax_rotation",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:181",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "num_timescales_for_relax_entropy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4570",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "radius_in_cm_for_create_initial_model",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2492",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "rate_cache_suffix",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2468",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "rate_tables_dir",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2467",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_core",
        used_at: "crates/spyres-next-star/src/relax_core.rs:133",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_core_years_for_dt",
        used_at: "crates/spyres-next-star/src/relax_core.rs:133",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_initial_core",
        used_at: "crates/spyres-next-star/src/relax_core.rs:133",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_initial_irradiation",
        used_at: "crates/spyres-next-star/src/relax_surface.rs:240",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_initial_omega_div_omega_crit",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:1128",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_initial_tau_factor",
        used_at: "crates/spyres-next-star/src/relax_surface.rs:124",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_irradiation_max_yrs_dt",
        used_at: "crates/spyres-next-star/src/relax_surface.rs:240",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_irradiation_min_steps",
        used_at: "crates/spyres-next-star/src/relax_surface.rs:240",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_tau_factor",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1569",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_tau_factor_after_core_c_burn",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1574",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_tau_factor_after_core_he_burn",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1573",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_to_this_irrad_flux",
        used_at: "crates/spyres-next-star/src/relax_surface.rs:240",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "relax_to_this_tau_factor",
        used_at: "crates/spyres-next-star/src/relax_surface.rs:124",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "remove_center_adjust_l_center",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2494",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "remove_surface_by_relax_to_star_cut",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4495",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "remove_surface_do_entropy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4517",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "remove_surface_do_jrot",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4507",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "remove_surface_turn_off_energy_sources_and_sinks",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4527",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "replace_element_nzhi",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3966",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "replace_element_nzlo",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3966",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "replace_initial_element",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:3947",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "run_star_extras.f90",
        used_at: "crates/spyres-next-lab/src/intake/extras.rs:239",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "save_model_filename",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2488",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "save_model_number",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2488",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "save_model_when_terminate",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2488",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_cumulative_energy_error_each_relax",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:300",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_cumulative_energy_error_each_step_if_age_less_than",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4451",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_initial_age",
        used_at: "crates/spyres-next-star/src/init_mod.rs:1698",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_initial_cumulative_energy_error",
        used_at: "crates/spyres-next-star/src/init_mod.rs:1704",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_initial_model_number",
        used_at: "crates/spyres-next-star/src/init_mod.rs:1701",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_omega",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:265",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_omega_div_omega_crit",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:87",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_surface_rotation_v",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:85",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_tau_factor_after_core_c_burn",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1606",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_tau_factor_after_core_he_burn",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:1605",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "set_uniform_initial_composition",
        used_at: "crates/spyres-next-star/src/init_mod.rs:1680",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "special_rate_factor",
        used_at: "crates/spyres-next-lab/src/intake/initial.rs:155",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "special_weak_states_file",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2471",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "special_weak_transitions_file",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2472",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "steps_to_take_before_terminate",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:2479",
    },
    UnreceiptedControl {
        group: "controls",
        name: "merge_amr_max_abs_du_div_cs",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5098",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_log_zoning",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4906",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_logtau_zoning",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5333",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_dq_min",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5338",
    },
    UnreceiptedControl {
        group: "controls",
        name: "merge_amr_du_div_cs_limit_only_for_compression",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5347",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_max_iters",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4922",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_maxlong",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4936",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_maxshort",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4945",
    },
    UnreceiptedControl {
        group: "controls",
        name: "split_merge_amr_nz_baseline",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4911",
    },
    UnreceiptedControl {
        group: "controls",
        name: "remnant_mass_min_limit",
        used_at: "crates/spyres-next-star/src/stops.rs:268",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "timescale_for_relax_composition",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4540",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "timescale_for_relax_entropy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:4550",
    },
    UnreceiptedControl {
        group: "controls",
        name: "relax_dlnz",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5566",
    },
    UnreceiptedControl {
        group: "controls",
        name: "relax_dy",
        used_at: "crates/spyres-next-lab/src/intake/table.rs:5566",
    },
    UnreceiptedControl {
        group: "star_job",
        name: "use_w_div_wc_flag_with_rotation",
        used_at: "crates/spyres-next-lab/src/intake/rotation.rs:284",
    },
];

/// Strips any `(k)` array subscript from a lower-case control name.
#[must_use]
pub fn base_name(name: &str) -> &str {
    name.split_once('(').map_or(name, |(b, _)| b)
}

/// Returns whether `(group, name)` has a runtime receipt.
#[must_use]
pub fn is_receipted(group: &str, name: &str) -> bool {
    let b = base_name(name);
    RECEIPTED_CONTROLS
        .iter()
        .any(|c| c.group == group && c.name == b)
}

/// Looks up the receipt-coverage status of `(group, name)`.
#[must_use]
pub fn coverage_status(group: &str, name: &str) -> CoverageStatus {
    let b = base_name(name);
    if let Some(c) = RECEIPTED_CONTROLS
        .iter()
        .find(|c| c.group == group && c.name == b)
    {
        return CoverageStatus::Receipted(c.receipted_at);
    }
    if let Some(c) = UNRECEIPTED_HONOURED
        .iter()
        .find(|c| c.group == group && c.name == b)
    {
        return CoverageStatus::Unreceipted(c.used_at);
    }
    CoverageStatus::Unaccounted
}

/// Returns `(receipted, unreceipted)` table counts.
#[must_use]
pub fn coverage_counts() -> (usize, usize) {
    (RECEIPTED_CONTROLS.len(), UNRECEIPTED_HONOURED.len())
}

/// Formats the full list of unreceipted `Class::Honoured` controls.
#[must_use]
pub fn format_unreceipted_honoured() -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    for c in UNRECEIPTED_HONOURED {
        let _ = writeln!(s, "&{} {} ({})", c.group, c.name, c.used_at);
    }
    s
}

/// Where a receipted control's value is recorded at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakenAt {
    /// Recorded inside the physics/hook routine that directly consumes it.
    Used,
    /// Recorded at component/struct handover (`components`, `limits`, `Micro::new`, `star_engine`).
    HandedOver,
    /// Recorded at start-of-run, init, or RSP setup (`init_mod`, `star_run`).
    Start,
}

impl TakenAt {
    /// Display label used in `Report::summary()`, `Report::full()`, and `run.txt`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Used => "used",
            Self::HandedOver => "handed over",
            Self::Start => "start",
        }
    }
}

/// Receipted controls whose receipt is recorded directly at their use site.
const USED_RECEIPT_CONTROLS: &[(&str, &str)] = &[
    ("controls", "bjorklund_scaling_factor"),
    ("controls", "blocker_scaling_factor"),
    ("controls", "cool_wind_agb_scheme"),
    ("controls", "cool_wind_rgb_scheme"),
    ("controls", "de_jager_scaling_factor"),
    ("controls", "dutch_scaling_factor"),
    ("controls", "dutch_wind_lowt_scheme"),
    ("controls", "hot_wind_scheme"),
    ("controls", "mass_change"),
    ("controls", "max_t_center_for_any_mass_loss"),
    ("controls", "max_t_center_for_full_mass_loss"),
    ("controls", "max_wind"),
    ("controls", "nieuwenhuijzen_scaling_factor"),
    ("controls", "op_split_burn"),
    ("controls", "op_split_burn_min_t"),
    ("controls", "predictive_superad_thresh"),
    ("controls", "reimers_scaling_factor"),
    ("controls", "rgb_to_agb_wind_switch"),
    ("controls", "super_eddington_scaling_factor"),
    ("controls", "super_eddington_wind_ledd_factor"),
    ("controls", "surf_avg_tau"),
    ("controls", "surf_avg_tau_min"),
    ("controls", "use_other_timestep_limit"),
    ("controls", "use_other_torque"),
    ("controls", "van_loon_scaling_factor"),
    ("controls", "vink_scaling_factor"),
    ("eos", "use_freeeos"),
    ("star_job", "required_termination_code_string"),
];

/// Receipted controls whose receipt is recorded at start/init/RSP setup.
const START_RECEIPT_CONTROLS: &[(&str, &str)] = &[
    ("controls", "rsp_relax_initial_model"),
    ("controls", "use_other_rsp_build_model"),
    ("controls", "use_other_rsp_linear_analysis"),
    ("star_job", "change_initial_z"),
    ("star_job", "change_z"),
    ("star_job", "create_rsp_model"),
    ("star_job", "load_model_filename"),
    ("star_job", "load_saved_model"),
    ("star_job", "new_z"),
    ("star_job", "remove_center_set_zero_v_center"),
    ("star_job", "remove_initial_center_by_entropy"),
    ("star_job", "remove_initial_center_by_temperature"),
    ("star_job", "set_initial_dt"),
    ("star_job", "set_tau_factor"),
    ("star_job", "set_to_this_tau_factor"),
    ("star_job", "years_for_initial_dt"),
];

/// Returns where `(group, name)` records its receipt, if receipted.
///
/// Any entry in [`RECEIPTED_CONTROLS`] not listed in
/// [`USED_RECEIPT_CONTROLS`] or [`START_RECEIPT_CONTROLS`] defaults to
/// [`TakenAt::HandedOver`].
#[must_use]
pub fn taken_at(group: &str, name: &str) -> Option<TakenAt> {
    let b = base_name(name);
    if !is_receipted(group, b) {
        return None;
    }
    if USED_RECEIPT_CONTROLS.contains(&(group, b)) {
        return Some(TakenAt::Used);
    }
    if START_RECEIPT_CONTROLS.contains(&(group, b)) {
        return Some(TakenAt::Start);
    }
    Some(TakenAt::HandedOver)
}

/// Returns `(used, handed_over, start)` counts across [`RECEIPTED_CONTROLS`].
#[must_use]
pub fn taken_at_counts() -> (usize, usize, usize) {
    let (mut used, mut handed_over, mut start) = (0, 0, 0);
    for c in RECEIPTED_CONTROLS {
        match taken_at(c.group, c.name) {
            Some(TakenAt::Used) => used += 1,
            Some(TakenAt::Start) => start += 1,
            Some(TakenAt::HandedOver) | None => handed_over += 1,
        }
    }
    (used, handed_over, start)
}
