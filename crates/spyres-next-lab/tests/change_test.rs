// SPDX-License-Identifier: GPL-3.0-or-later
//! Generated config-reach change test (`#2432` item 2) for `star_run` and
//! `binary_run`.
//!
//! For every `Class::Honoured` control across the five physics domains
//! (`wind`, `diffusion`, `mixing`, `rotation`, `burning`), this test builds a
//! minimal temporary inlist pair (base and perturbed) using MESA's real
//! defaults via [`CaseConfig::read`], passes both through the exact
//! config-prep helper the driver hands to `Engine::new`, and asserts that
//! perturbing the control changes `cfg.settings()` (or the driver's explicit
//! capability flag for step-loop consumers).
//!
//! Known gaps on this base commit are listed explicitly in [`KNOWN_DROPS`],
//! which are asserted to *still* drop: fixing any gap turns this test red
//! until its entry is removed. Zero `#[ignore]`, zero engine runs.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use spyres_next_lab::binary_run::{
    prepare_binary_star_config, BinaryRunOptions,
};
use spyres_next_lab::intake::{extras, rotation, CaseConfig, Class, WIND_KEYS};
use spyres_next_lab::star_run::prepare_run_config;
use spyres_next_star::StarConfig;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn mesa_dir() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

/// Which physics domain a control belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Domain {
    Wind,
    Diffusion,
    Mixing,
    Rotation,
    Burning,
}

impl Domain {
    fn as_str(self) -> &'static str {
        match self {
            Self::Wind => "wind",
            Self::Diffusion => "diffusion",
            Self::Mixing => "mixing",
            Self::Rotation => "rotation",
            Self::Burning => "burning",
        }
    }
}

/// Which base inlist template keeps a control active and `Class::Honoured`.
#[derive(Debug, Clone, Copy)]
enum BaseKind {
    Wind,
    WindDutchOff,
    WindDeJagerVanLoon,
    WindNieuwenhuijzenBjorklund,
    Diffusion,
    DiffusionSedimentation,
    Mixing,
    MixingSchwarzschild,
    MixingOvershoot,
    MixingPredictiveNonCore,
    MixingPredictiveIngestion,
    MixingPredictiveCore,
    MixingMinDMix,
    RotationOmega,
    RotationInitialFlag,
    RotationDOmega,
    RotationInitialDOmega,
    RotationWDivWc,
    RotationInitialWDivWc,
    RotationInitialOmega,
    RotationOmegaCrit,
    RotationSurfaceV,
    RotationNearZams,
    RotationNearZamsCrit,
    RotationNearZamsSurfV,
    Burning,
    BurningChangeNet,
    BurningNoSplit,
    BurningSpecialWeak,
}

/// One generated change-test case.
#[derive(Debug, Clone, Copy)]
struct Case {
    domain: Domain,
    group: &'static str,
    /// Full key as written in the inlist (may include `(1)` subscript).
    inlist_key: &'static str,
    /// Canonical bare name used for completeness checks.
    name: &'static str,
    base: BaseKind,
    /// Optional base override `(group, inlist_key, value)` applied before
    /// the perturbation test so the base itself differs from `value`.
    base_val: Option<&'static str>,
    /// Valid alternate Fortran literal value.
    value: &'static str,
    /// Whether the control is wired outside `StarConfig::settings()`.
    cap: Capability,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Capability {
    Settings,
    Wind,
    Rotation,
    ExtendNet,
}

const fn s(
    domain: Domain,
    group: &'static str,
    inlist_key: &'static str,
    name: &'static str,
    base: BaseKind,
    value: &'static str,
) -> Case {
    Case {
        domain,
        group,
        inlist_key,
        name,
        base,
        base_val: None,
        value,
        cap: Capability::Settings,
    }
}

const fn sb(
    domain: Domain,
    group: &'static str,
    inlist_key: &'static str,
    name: &'static str,
    base: BaseKind,
    base_val: &'static str,
    value: &'static str,
) -> Case {
    Case {
        domain,
        group,
        inlist_key,
        name,
        base,
        base_val: Some(base_val),
        value,
        cap: Capability::Settings,
    }
}

const fn sc(
    domain: Domain,
    group: &'static str,
    inlist_key: &'static str,
    name: &'static str,
    base: BaseKind,
    value: &'static str,
    cap: Capability,
) -> Case {
    Case {
        domain,
        group,
        inlist_key,
        name,
        base,
        base_val: None,
        value,
        cap,
    }
}

/// Root cause of the 9 initial empty-diff hits that were fixture bugs (zero
/// `settings()` omissions, zero silent drops).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FixtureCause {
    PerturbedToMesaDefault,
    RequiresGatingControl,
    BaseMatchedDefaultNet,
}

/// Controls that initially produced an empty diff on `star_run` purely because
/// of the test fixture; each is asserted to stay present in `cases()` and now
/// produce a non-empty diff. Any new empty diff outside this table stands out
/// immediately.
const RESOLVED_EMPTY_DIFF_FIXTURES: &[(&str, &str, FixtureCause, &str)] = &[
    (
        "controls",
        "diffusion_use_caplan",
        FixtureCause::PerturbedToMesaDefault,
        "controls.defaults:6960",
    ),
    (
        "controls",
        "d_mix_ignore_diffusion",
        FixtureCause::PerturbedToMesaDefault,
        "controls.defaults:7191",
    ),
    (
        "controls",
        "diffusion_v_max",
        FixtureCause::PerturbedToMesaDefault,
        "controls.defaults:7176",
    ),
    (
        "controls",
        "num_cells_for_smooth_gradl_composition_term",
        FixtureCause::PerturbedToMesaDefault,
        "controls.defaults:2198",
    ),
    (
        "controls",
        "predictive_ingestion_factor",
        FixtureCause::RequiresGatingControl,
        "table.rs:3258-3265",
    ),
    (
        "controls",
        "d_mix_rotation_min_logt_full_off",
        FixtureCause::PerturbedToMesaDefault,
        "controls.defaults:4210",
    ),
    (
        "controls",
        "w_div_wcrit_max2",
        FixtureCause::PerturbedToMesaDefault,
        "controls.defaults:4188",
    ),
    (
        "controls",
        "premix_omega",
        FixtureCause::PerturbedToMesaDefault,
        "controls.defaults:4138",
    ),
    (
        "star_job",
        "change_net",
        FixtureCause::BaseMatchedDefaultNet,
        "BaseKind::BurningChangeNet",
    ),
];

/// Controls that are `Class::Honoured` at intake yet known to be dropped
/// (or unwired) by the named driver on this base commit.
///
/// Fixing a drop MUST fail the test until its entry is removed here.
fn is_known_drop(driver: &str, domain: Domain, name: &str) -> bool {
    match driver {
        "star" => false,
        "binary" => matches!(
            (domain, name),
            (Domain::Wind, _)
                | (Domain::Burning, "auto_extend_net")
                | (
                    Domain::Rotation,
                    "change_rotation_flag"
                        | "change_initial_rotation_flag"
                        | "new_rotation_flag"
                        | "set_omega"
                        | "set_initial_omega"
                        | "near_zams_relax_omega"
                        | "near_zams_relax_omega_div_omega_crit"
                        | "near_zams_relax_initial_surface_rotation_v"
                        | "set_surface_rotation_v"
                        | "set_omega_div_omega_crit"
                )
        ),
        _ => false,
    }
}

/// `EVOLVED` controls whose non-default value intake intentionally refuses
/// (so only their default is `Class::Honoured`).
const ROTATION_DEFAULT_ONLY: &[&str] = &[
    "set_cumulative_energy_error_each_relax",
    "smooth_d_dsi",
    "smooth_d_sh",
    "smooth_d_ssi",
    "smooth_d_es",
    "smooth_d_gsf",
    "smooth_d_st",
    "smooth_nu_st",
    "smooth_d_omega",
];

fn base_entries(
    kind: BaseKind,
) -> (
    &'static [(&'static str, &'static str)],
    &'static [(&'static str, &'static str)],
) {
    match kind {
        BaseKind::Wind => (
            &[],
            &[
                ("cool_wind_rgb_scheme", "'Reimers'"),
                ("cool_wind_agb_scheme", "'Dutch'"),
                ("hot_wind_scheme", "'Dutch'"),
                ("reimers_scaling_factor", "0.5d0"),
                ("dutch_scaling_factor", "0.8d0"),
                ("super_eddington_scaling_factor", "1.0d0"),
                ("max_wind", "1.0d-2"),
            ],
        ),
        BaseKind::WindDutchOff => (
            &[],
            &[
                ("cool_wind_rgb_scheme", "'Reimers'"),
                ("cool_wind_agb_scheme", "'Blocker'"),
                ("hot_wind_scheme", "'Vink'"),
                ("reimers_scaling_factor", "0.5d0"),
                ("blocker_scaling_factor", "0.1d0"),
                ("vink_scaling_factor", "0.5d0"),
            ],
        ),
        BaseKind::WindDeJagerVanLoon => (
            &[],
            &[
                ("cool_wind_rgb_scheme", "'de Jager'"),
                ("cool_wind_agb_scheme", "'van Loon'"),
                ("hot_wind_scheme", "'de Jager'"),
                ("de_jager_scaling_factor", "0.5d0"),
                ("van_loon_scaling_factor", "0.5d0"),
            ],
        ),
        BaseKind::WindNieuwenhuijzenBjorklund => (
            &[],
            &[
                ("cool_wind_rgb_scheme", "'Nieuwenhuijzen'"),
                ("cool_wind_agb_scheme", "'Nieuwenhuijzen'"),
                ("hot_wind_scheme", "'Bjorklund'"),
                ("nieuwenhuijzen_scaling_factor", "0.5d0"),
                ("bjorklund_scaling_factor", "0.5d0"),
            ],
        ),
        BaseKind::Diffusion => (
            &[],
            &[
                ("do_element_diffusion", ".true."),
                ("do_diffusion_heating", ".true."),
                ("do_wd_sedimentation_heating", ".false."),
                ("diffusion_use_full_net", ".false."),
            ],
        ),
        BaseKind::DiffusionSedimentation => (
            &[],
            &[
                ("do_element_diffusion", ".true."),
                ("do_diffusion_heating", ".false."),
                ("do_wd_sedimentation_heating", ".true."),
            ],
        ),
        BaseKind::Mixing => (
            &[],
            &[
                ("mlt_option", "'Henyey'"),
                ("mixing_length_alpha", "1.8d0"),
                ("use_ledoux_criterion", ".true."),
                ("alpha_semiconvection", "0.01d0"),
                ("thermohaline_coeff", "1.0d0"),
            ],
        ),
        BaseKind::MixingSchwarzschild => (
            &[],
            &[("mlt_option", "'Cox'"), ("use_ledoux_criterion", ".false.")],
        ),
        BaseKind::MixingOvershoot => (
            &[],
            &[
                ("overshoot_scheme(1)", "'exponential'"),
                ("overshoot_zone_type(1)", "'burn_H'"),
                ("overshoot_zone_loc(1)", "'core'"),
                ("overshoot_bdy_loc(1)", "'top'"),
                ("overshoot_f(1)", "0.014d0"),
                ("overshoot_f0(1)", "0.004d0"),
            ],
        ),
        BaseKind::MixingPredictiveNonCore => (
            &[],
            &[
                ("predictive_mix(1)", ".true."),
                ("predictive_zone_type(1)", "'burn_He'"),
                ("predictive_zone_loc(1)", "'core'"),
                ("predictive_bdy_loc(1)", "'top'"),
            ],
        ),
        BaseKind::MixingPredictiveIngestion => (
            &[],
            &[
                ("predictive_mix(1)", ".true."),
                ("predictive_zone_type(1)", "'burn_He'"),
                ("predictive_zone_loc(1)", "'core'"),
                ("predictive_bdy_loc(1)", "'top'"),
                ("predictive_limit_ingestion(1)", "'he4'"),
                ("predictive_ingestion_factor(1)", "0.2d0"),
            ],
        ),
        BaseKind::MixingPredictiveCore => (
            &[],
            &[
                ("predictive_mix(1)", ".true."),
                ("predictive_zone_type(1)", "'burn_H'"),
                ("predictive_zone_loc(1)", "'core'"),
                ("predictive_bdy_loc(1)", "'top'"),
            ],
        ),
        BaseKind::MixingMinDMix => {
            (&[], &[("set_min_d_mix", ".true."), ("min_d_mix", "1.0d3")])
        }
        BaseKind::RotationOmega => (
            &[
                ("change_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega", ".true."),
                ("new_omega", "1.0d-5"),
                ("new_surface_rotation_v", "50.0d0"),
            ],
            &[],
        ),
        BaseKind::RotationInitialFlag => (
            &[
                ("change_rotation_flag", ".false."),
                ("change_initial_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega", ".true."),
                ("new_omega", "1.0d-5"),
            ],
            &[],
        ),
        BaseKind::RotationDOmega => (
            &[
                ("change_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega", ".true."),
                ("new_omega", "1.0d-5"),
                ("change_d_omega_flag", ".true."),
                ("new_d_omega_flag", ".true."),
            ],
            &[],
        ),
        BaseKind::RotationInitialDOmega => (
            &[
                ("change_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega", ".true."),
                ("new_omega", "1.0d-5"),
                ("change_d_omega_flag", ".false."),
                ("change_initial_d_omega_flag", ".true."),
                ("new_d_omega_flag", ".true."),
            ],
            &[],
        ),
        BaseKind::RotationWDivWc => (
            &[
                ("change_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega", ".true."),
                ("new_omega", "1.0d-5"),
                ("change_w_div_wc_flag", ".true."),
                ("new_w_div_wc_flag", ".true."),
            ],
            &[],
        ),
        BaseKind::RotationInitialWDivWc => (
            &[
                ("change_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega", ".true."),
                ("new_omega", "1.0d-5"),
                ("change_w_div_wc_flag", ".false."),
                ("change_initial_w_div_wc_flag", ".true."),
                ("new_w_div_wc_flag", ".true."),
            ],
            &[],
        ),
        BaseKind::RotationInitialOmega => (
            &[
                ("change_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega", ".false."),
                ("set_initial_omega", ".true."),
                ("new_omega", "1.0d-5"),
            ],
            &[],
        ),
        BaseKind::RotationOmegaCrit => (
            &[
                ("change_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega_div_omega_crit", ".true."),
                ("new_omega_div_omega_crit", "0.2d0"),
            ],
            &[],
        ),
        BaseKind::RotationSurfaceV => (
            &[
                ("change_rotation_flag", ".true."),
                ("new_rotation_flag", ".true."),
                ("set_omega", ".false."),
                ("set_surface_rotation_v", ".true."),
                ("new_surface_rotation_v", "50.0d0"),
            ],
            &[],
        ),
        BaseKind::RotationNearZams => (
            &[("near_zams_relax_omega", ".true."), ("new_omega", "1.0d-5")],
            &[],
        ),
        BaseKind::RotationNearZamsCrit => (
            &[
                ("near_zams_relax_omega_div_omega_crit", ".true."),
                ("new_omega_div_omega_crit", "0.2d0"),
            ],
            &[],
        ),
        BaseKind::RotationNearZamsSurfV => (
            &[
                ("near_zams_relax_initial_surface_rotation_v", ".true."),
                ("new_surface_rotation_v", "50.0d0"),
            ],
            &[],
        ),
        BaseKind::Burning => (
            &[
                ("change_net", ".true."),
                ("new_net_name", "'basic.net'"),
                ("auto_extend_net", ".true."),
            ],
            &[("op_split_burn", ".true.")],
        ),
        BaseKind::BurningChangeNet => (
            &[
                ("change_net", ".true."),
                ("new_net_name", "'pp_extras.net'"),
                ("auto_extend_net", ".true."),
            ],
            &[("op_split_burn", ".true.")],
        ),
        BaseKind::BurningNoSplit => (
            &[
                ("change_net", ".true."),
                ("new_net_name", "'basic.net'"),
                ("auto_extend_net", ".true."),
            ],
            &[("op_split_burn", ".false.")],
        ),
        BaseKind::BurningSpecialWeak => (
            &[
                ("use_special_weak_rates", ".true."),
                ("special_weak_states_file", "'dummy_states'"),
                ("special_weak_transitions_file", "'dummy_trans'"),
            ],
            &[],
        ),
    }
}

fn cases() -> Vec<Case> {
    let mut c = Vec::new();

    // --- Wind (all 19 WIND_KEYS) ---
    let w = Domain::Wind;
    c.extend([
        sc(
            w,
            "controls",
            "cool_wind_rgb_scheme",
            "cool_wind_rgb_scheme",
            BaseKind::Wind,
            "'Blocker'",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "cool_wind_agb_scheme",
            "cool_wind_agb_scheme",
            BaseKind::Wind,
            "'Blocker'",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "hot_wind_scheme",
            "hot_wind_scheme",
            BaseKind::Wind,
            "'Vink'",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "rgb_to_agb_wind_switch",
            "rgb_to_agb_wind_switch",
            BaseKind::Wind,
            "5.0d-2",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "reimers_scaling_factor",
            "reimers_scaling_factor",
            BaseKind::Wind,
            "1.2d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "blocker_scaling_factor",
            "blocker_scaling_factor",
            BaseKind::WindDutchOff,
            "0.25d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "vink_scaling_factor",
            "vink_scaling_factor",
            BaseKind::WindDutchOff,
            "0.9d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "de_jager_scaling_factor",
            "de_jager_scaling_factor",
            BaseKind::WindDeJagerVanLoon,
            "0.9d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "van_loon_scaling_factor",
            "van_loon_scaling_factor",
            BaseKind::WindDeJagerVanLoon,
            "0.9d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "nieuwenhuijzen_scaling_factor",
            "nieuwenhuijzen_scaling_factor",
            BaseKind::WindNieuwenhuijzenBjorklund,
            "0.9d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "bjorklund_scaling_factor",
            "bjorklund_scaling_factor",
            BaseKind::WindNieuwenhuijzenBjorklund,
            "0.9d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "dutch_scaling_factor",
            "dutch_scaling_factor",
            BaseKind::Wind,
            "0.3d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "dutch_wind_lowt_scheme",
            "dutch_wind_lowt_scheme",
            BaseKind::Wind,
            "'van Loon'",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "max_t_center_for_any_mass_loss",
            "max_t_center_for_any_mass_loss",
            BaseKind::Wind,
            "1.0d9",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "max_t_center_for_full_mass_loss",
            "max_t_center_for_full_mass_loss",
            BaseKind::Wind,
            "5.0d8",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "mass_change",
            "mass_change",
            BaseKind::Wind,
            "-1.0d-6",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "super_eddington_scaling_factor",
            "super_eddington_scaling_factor",
            BaseKind::Wind,
            "2.5d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "super_eddington_wind_ledd_factor",
            "super_eddington_wind_ledd_factor",
            BaseKind::Wind,
            "0.5d0",
            Capability::Wind,
        ),
        sc(
            w,
            "controls",
            "max_wind",
            "max_wind",
            BaseKind::Wind,
            "5.0d-3",
            Capability::Wind,
        ),
    ]);

    // --- Diffusion ---
    let d = Domain::Diffusion;
    c.extend([
        s(
            d,
            "controls",
            "do_element_diffusion",
            "do_element_diffusion",
            BaseKind::Diffusion,
            ".false.",
        ),
        s(
            d,
            "controls",
            "diffusion_use_full_net",
            "diffusion_use_full_net",
            BaseKind::Diffusion,
            ".true.",
        ),
        s(
            d,
            "controls",
            "diffusion_use_caplan",
            "diffusion_use_caplan",
            BaseKind::Diffusion,
            ".false.",
        ),
        s(
            d,
            "controls",
            "diffusion_num_classes",
            "diffusion_num_classes",
            BaseKind::Diffusion,
            "3",
        ),
        sb(
            d,
            "controls",
            "diffusion_class_representative(1)",
            "diffusion_class_representative",
            BaseKind::Diffusion,
            "'h1'",
            "'he4'",
        ),
        sb(
            d,
            "controls",
            "diffusion_class_a_max(1)",
            "diffusion_class_a_max",
            BaseKind::Diffusion,
            "1.5d0",
            "2.5d0",
        ),
        sb(
            d,
            "controls",
            "diffusion_class_factor(1)",
            "diffusion_class_factor",
            BaseKind::Diffusion,
            "1.0d0",
            "2.0d0",
        ),
        s(
            d,
            "controls",
            "d_mix_ignore_diffusion",
            "d_mix_ignore_diffusion",
            BaseKind::Diffusion,
            "2.0d5",
        ),
        s(
            d,
            "controls",
            "diffusion_dt_limit",
            "diffusion_dt_limit",
            BaseKind::Diffusion,
            "1.0d9",
        ),
        s(
            d,
            "controls",
            "diffusion_t_full_on",
            "diffusion_t_full_on",
            BaseKind::Diffusion,
            "1.0d7",
        ),
        s(
            d,
            "controls",
            "diffusion_t_full_off",
            "diffusion_t_full_off",
            BaseKind::Diffusion,
            "2.0d7",
        ),
        s(
            d,
            "controls",
            "diffusion_gamma_full_on",
            "diffusion_gamma_full_on",
            BaseKind::Diffusion,
            "15.0d0",
        ),
        s(
            d,
            "controls",
            "diffusion_gamma_full_off",
            "diffusion_gamma_full_off",
            BaseKind::Diffusion,
            "35.0d0",
        ),
        s(
            d,
            "controls",
            "diffusion_min_t_at_surface",
            "diffusion_min_t_at_surface",
            BaseKind::Diffusion,
            "5.0d4",
        ),
        s(
            d,
            "controls",
            "diffusion_min_dq_ratio_at_surface",
            "diffusion_min_dq_ratio_at_surface",
            BaseKind::Diffusion,
            "1.5d0",
        ),
        s(
            d,
            "controls",
            "diffusion_min_dq_at_surface",
            "diffusion_min_dq_at_surface",
            BaseKind::Diffusion,
            "1.0d-8",
        ),
        s(
            d,
            "controls",
            "diffusion_nsmooth_typical_charge",
            "diffusion_nsmooth_typical_charge",
            BaseKind::Diffusion,
            "4",
        ),
        s(
            d,
            "controls",
            "diffusion_v_max",
            "diffusion_v_max",
            BaseKind::Diffusion,
            "2.0d-3",
        ),
        s(
            d,
            "controls",
            "diffusion_vlimit",
            "diffusion_vlimit",
            BaseKind::Diffusion,
            "5.0d-1",
        ),
        s(
            d,
            "controls",
            "diffusion_vlimit_dm_full_on",
            "diffusion_vlimit_dm_full_on",
            BaseKind::Diffusion,
            "1.0d-6",
        ),
        s(
            d,
            "controls",
            "diffusion_vlimit_dm_full_off",
            "diffusion_vlimit_dm_full_off",
            BaseKind::Diffusion,
            "1.0d-5",
        ),
        s(
            d,
            "controls",
            "cgs_thermal_diffusion_eta_full_on",
            "cgs_thermal_diffusion_eta_full_on",
            BaseKind::Diffusion,
            "1.0d0",
        ),
        s(
            d,
            "controls",
            "cgs_thermal_diffusion_eta_full_off",
            "cgs_thermal_diffusion_eta_full_off",
            BaseKind::Diffusion,
            "3.0d0",
        ),
        s(
            d,
            "controls",
            "do_wd_sedimentation_heating",
            "do_wd_sedimentation_heating",
            BaseKind::DiffusionSedimentation,
            ".false.",
        ),
        s(
            d,
            "controls",
            "min_xa_for_wd_sedimentation_heating",
            "min_xa_for_wd_sedimentation_heating",
            BaseKind::DiffusionSedimentation,
            "5.0d-3",
        ),
        s(
            d,
            "controls",
            "eps_wd_sedimentation_factor",
            "eps_wd_sedimentation_factor",
            BaseKind::DiffusionSedimentation,
            "0.5d0",
        ),
    ]);

    // --- Mixing ---
    let m = Domain::Mixing;
    c.extend([
        s(
            m,
            "controls",
            "mixing_length_alpha",
            "mixing_length_alpha",
            BaseKind::Mixing,
            "2.1d0",
        ),
        s(
            m,
            "controls",
            "mlt_option",
            "mlt_option",
            BaseKind::Mixing,
            "'ML1'",
        ),
        s(
            m,
            "controls",
            "henyey_mlt_y_param",
            "henyey_mlt_y_param",
            BaseKind::Mixing,
            "0.5d0",
        ),
        s(
            m,
            "controls",
            "henyey_mlt_nu_param",
            "henyey_mlt_nu_param",
            BaseKind::Mixing,
            "4.0d0",
        ),
        s(
            m,
            "controls",
            "use_ledoux_criterion",
            "use_ledoux_criterion",
            BaseKind::Mixing,
            ".false.",
        ),
        s(
            m,
            "controls",
            "alpha_semiconvection",
            "alpha_semiconvection",
            BaseKind::Mixing,
            "0.1d0",
        ),
        s(
            m,
            "controls",
            "semiconvection_option",
            "semiconvection_option",
            BaseKind::Mixing,
            "'Langer_85'",
        ),
        s(
            m,
            "controls",
            "thermohaline_coeff",
            "thermohaline_coeff",
            BaseKind::Mixing,
            "2.5d0",
        ),
        s(
            m,
            "controls",
            "thermohaline_option",
            "thermohaline_option",
            BaseKind::Mixing,
            "'Traxler_Garaud_Stellmach_11'",
        ),
        s(
            m,
            "controls",
            "num_cells_for_smooth_gradl_composition_term",
            "num_cells_for_smooth_gradl_composition_term",
            BaseKind::Mixing,
            "5",
        ),
        s(
            m,
            "controls",
            "threshold_for_smooth_gradl_composition_term",
            "threshold_for_smooth_gradl_composition_term",
            BaseKind::Mixing,
            "1.0d-2",
        ),
        s(
            m,
            "controls",
            "remove_small_d_limit",
            "remove_small_d_limit",
            BaseKind::Mixing,
            "1.0d2",
        ),
        s(
            m,
            "controls",
            "overshoot_scheme(1)",
            "overshoot_scheme",
            BaseKind::MixingOvershoot,
            "'step'",
        ),
        s(
            m,
            "controls",
            "overshoot_zone_type(1)",
            "overshoot_zone_type",
            BaseKind::MixingOvershoot,
            "'burn_He'",
        ),
        s(
            m,
            "controls",
            "overshoot_zone_loc(1)",
            "overshoot_zone_loc",
            BaseKind::MixingOvershoot,
            "'shell'",
        ),
        s(
            m,
            "controls",
            "overshoot_bdy_loc(1)",
            "overshoot_bdy_loc",
            BaseKind::MixingOvershoot,
            "'bottom'",
        ),
        s(
            m,
            "controls",
            "overshoot_f(1)",
            "overshoot_f",
            BaseKind::MixingOvershoot,
            "0.025d0",
        ),
        s(
            m,
            "controls",
            "overshoot_f0(1)",
            "overshoot_f0",
            BaseKind::MixingOvershoot,
            "0.006d0",
        ),
        s(
            m,
            "controls",
            "overshoot_d0(1)",
            "overshoot_d0",
            BaseKind::MixingOvershoot,
            "1.0d5",
        ),
        s(
            m,
            "controls",
            "overshoot_delta0(1)",
            "overshoot_delta0",
            BaseKind::MixingOvershoot,
            "2.0d0",
        ),
        s(
            m,
            "controls",
            "overshoot_d_min",
            "overshoot_d_min",
            BaseKind::MixingOvershoot,
            "1.0d2",
        ),
        s(
            m,
            "controls",
            "min_overshoot_q",
            "min_overshoot_q",
            BaseKind::MixingOvershoot,
            "1.0d-2",
        ),
        s(
            m,
            "controls",
            "limit_overshoot_hp_using_size_of_convection_zone",
            "limit_overshoot_hp_using_size_of_convection_zone",
            BaseKind::MixingOvershoot,
            ".false.",
        ),
        s(
            m,
            "controls",
            "overshoot_alpha",
            "overshoot_alpha",
            BaseKind::MixingOvershoot,
            "1.5d0",
        ),
        s(
            m,
            "controls",
            "predictive_mix(1)",
            "predictive_mix",
            BaseKind::MixingPredictiveNonCore,
            ".false.",
        ),
        s(
            m,
            "controls",
            "predictive_zone_type(1)",
            "predictive_zone_type",
            BaseKind::MixingPredictiveNonCore,
            "'nonburn'",
        ),
        s(
            m,
            "controls",
            "predictive_zone_loc(1)",
            "predictive_zone_loc",
            BaseKind::MixingPredictiveNonCore,
            "'shell'",
        ),
        s(
            m,
            "controls",
            "predictive_bdy_loc(1)",
            "predictive_bdy_loc",
            BaseKind::MixingPredictiveNonCore,
            "'bottom'",
        ),
        s(
            m,
            "controls",
            "predictive_bdy_q_min(1)",
            "predictive_bdy_q_min",
            BaseKind::MixingPredictiveNonCore,
            "0.1d0",
        ),
        s(
            m,
            "controls",
            "predictive_bdy_q_max(1)",
            "predictive_bdy_q_max",
            BaseKind::MixingPredictiveNonCore,
            "0.8d0",
        ),
        s(
            m,
            "controls",
            "predictive_superad_thresh(1)",
            "predictive_superad_thresh",
            BaseKind::MixingPredictiveNonCore,
            "0.05d0",
        ),
        s(
            m,
            "controls",
            "predictive_avoid_reversal(1)",
            "predictive_avoid_reversal",
            BaseKind::MixingPredictiveNonCore,
            "'he4'",
        ),
        s(
            m,
            "controls",
            "predictive_limit_ingestion(1)",
            "predictive_limit_ingestion",
            BaseKind::MixingPredictiveNonCore,
            "'he4'",
        ),
        s(
            m,
            "controls",
            "predictive_ingestion_factor(1)",
            "predictive_ingestion_factor",
            BaseKind::MixingPredictiveIngestion,
            "0.5d0",
        ),
        s(
            m,
            "controls",
            "do_conv_premix",
            "do_conv_premix",
            BaseKind::MixingSchwarzschild,
            ".true.",
        ),
        s(
            m,
            "controls",
            "use_t_tau_gradr_factor",
            "use_t_tau_gradr_factor",
            BaseKind::Mixing,
            ".true.",
        ),
        s(
            m,
            "controls",
            "set_min_d_mix",
            "set_min_d_mix",
            BaseKind::MixingMinDMix,
            ".false.",
        ),
        s(
            m,
            "controls",
            "min_d_mix",
            "min_d_mix",
            BaseKind::MixingMinDMix,
            "5.0d3",
        ),
        s(
            m,
            "controls",
            "mass_lower_limit_for_min_d_mix",
            "mass_lower_limit_for_min_d_mix",
            BaseKind::MixingMinDMix,
            "0.2d0",
        ),
        s(
            m,
            "controls",
            "mass_upper_limit_for_min_d_mix",
            "mass_upper_limit_for_min_d_mix",
            BaseKind::MixingMinDMix,
            "1.2d0",
        ),
        s(
            m,
            "controls",
            "min_center_ye_for_min_d_mix",
            "min_center_ye_for_min_d_mix",
            BaseKind::MixingMinDMix,
            "0.4d0",
        ),
        s(
            m,
            "controls",
            "t_mix_limit",
            "t_mix_limit",
            BaseKind::Mixing,
            "1.0d8",
        ),
        s(
            m,
            "controls",
            "mlt_make_surface_no_mixing",
            "mlt_make_surface_no_mixing",
            BaseKind::Mixing,
            ".true.",
        ),
    ]);

    // --- Rotation (all non-default-only EVOLVED keys) ---
    let r = Domain::Rotation;
    c.extend([
        sc(
            r,
            "star_job",
            "change_rotation_flag",
            "change_rotation_flag",
            BaseKind::RotationOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "change_initial_rotation_flag",
            "change_initial_rotation_flag",
            BaseKind::RotationInitialFlag,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "new_rotation_flag",
            "new_rotation_flag",
            BaseKind::RotationOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "change_d_omega_flag",
            "change_d_omega_flag",
            BaseKind::RotationDOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "change_initial_d_omega_flag",
            "change_initial_d_omega_flag",
            BaseKind::RotationInitialDOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "new_d_omega_flag",
            "new_d_omega_flag",
            BaseKind::RotationDOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "change_w_div_wc_flag",
            "change_w_div_wc_flag",
            BaseKind::RotationWDivWc,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "change_initial_w_div_wc_flag",
            "change_initial_w_div_wc_flag",
            BaseKind::RotationInitialWDivWc,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "new_w_div_wc_flag",
            "new_w_div_wc_flag",
            BaseKind::RotationWDivWc,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "use_w_div_wc_flag_with_rotation",
            "use_w_div_wc_flag_with_rotation",
            BaseKind::RotationOmega,
            ".true.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "set_omega",
            "set_omega",
            BaseKind::RotationOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "set_initial_omega",
            "set_initial_omega",
            BaseKind::RotationInitialOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "new_omega",
            "new_omega",
            BaseKind::RotationOmega,
            "2.5d-5",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "near_zams_relax_omega",
            "near_zams_relax_omega",
            BaseKind::RotationNearZams,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "near_zams_relax_omega_div_omega_crit",
            "near_zams_relax_omega_div_omega_crit",
            BaseKind::RotationNearZamsCrit,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "near_zams_relax_initial_surface_rotation_v",
            "near_zams_relax_initial_surface_rotation_v",
            BaseKind::RotationNearZamsSurfV,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "new_omega_div_omega_crit",
            "new_omega_div_omega_crit",
            BaseKind::RotationNearZamsCrit,
            "0.4d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "relax_initial_omega_div_omega_crit",
            "relax_initial_omega_div_omega_crit",
            BaseKind::RotationOmegaCrit,
            ".true.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "num_steps_to_relax_rotation",
            "num_steps_to_relax_rotation",
            BaseKind::RotationNearZams,
            "40",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "relax_omega_max_yrs_dt",
            "relax_omega_max_yrs_dt",
            BaseKind::RotationNearZams,
            "1.0d5",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "new_cumulative_energy_error",
            "new_cumulative_energy_error",
            BaseKind::RotationNearZams,
            "1.0d30",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "set_surface_rotation_v",
            "set_surface_rotation_v",
            BaseKind::RotationSurfaceV,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "set_initial_surface_rotation_v",
            "set_initial_surface_rotation_v",
            BaseKind::RotationOmega,
            ".true.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "new_surface_rotation_v",
            "new_surface_rotation_v",
            BaseKind::RotationSurfaceV,
            "120.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "set_omega_div_omega_crit",
            "set_omega_div_omega_crit",
            BaseKind::RotationOmegaCrit,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "star_job",
            "set_initial_omega_div_omega_crit",
            "set_initial_omega_div_omega_crit",
            BaseKind::RotationOmega,
            ".true.",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_dsi_factor",
            "d_dsi_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_sh_factor",
            "d_sh_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_ssi_factor",
            "d_ssi_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_es_factor",
            "d_es_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_gsf_factor",
            "d_gsf_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_st_factor",
            "d_st_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_visc_factor",
            "d_visc_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_dsi_factor",
            "am_nu_dsi_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_sh_factor",
            "am_nu_sh_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_ssi_factor",
            "am_nu_ssi_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_es_factor",
            "am_nu_es_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_gsf_factor",
            "am_nu_gsf_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_st_factor",
            "am_nu_st_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_visc_factor",
            "am_nu_visc_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_factor",
            "am_nu_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_non_rotation_factor",
            "am_nu_non_rotation_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_omega_rot_factor",
            "am_nu_omega_rot_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_omega_non_rot_factor",
            "am_nu_omega_non_rot_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_j_rot_factor",
            "am_nu_j_rot_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_nu_j_non_rot_factor",
            "am_nu_j_non_rot_factor",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_d_mix_factor",
            "am_d_mix_factor",
            BaseKind::RotationOmega,
            "0.1d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "am_gradmu_factor",
            "am_gradmu_factor",
            BaseKind::RotationOmega,
            "0.2d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "skip_rotation_in_convection_zones",
            "skip_rotation_in_convection_zones",
            BaseKind::RotationOmega,
            ".true.",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "st_angsml",
            "st_angsml",
            BaseKind::RotationOmega,
            "0.1d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "st_angsmt",
            "st_angsmt",
            BaseKind::RotationOmega,
            "0.1d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_omega_mixing_rate",
            "d_omega_mixing_rate",
            BaseKind::RotationOmega,
            "1.0d-4",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_omega_mixing_across_convection_boundary",
            "d_omega_mixing_across_convection_boundary",
            BaseKind::RotationOmega,
            ".true.",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "max_q_for_d_omega_zero_in_convection_region",
            "max_q_for_d_omega_zero_in_convection_region",
            BaseKind::RotationOmega,
            "0.5d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_mix_rotation_max_logt_full_on",
            "d_mix_rotation_max_logt_full_on",
            BaseKind::RotationOmega,
            "9.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_mix_rotation_min_logt_full_off",
            "d_mix_rotation_min_logt_full_off",
            BaseKind::RotationOmega,
            "9.8d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_mix_rotation_min_tau_full_on",
            "d_mix_rotation_min_tau_full_on",
            BaseKind::RotationOmega,
            "1.0d1",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "d_mix_rotation_min_tau_full_off",
            "d_mix_rotation_min_tau_full_off",
            BaseKind::RotationOmega,
            "1.0d2",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "w_div_wcrit_max",
            "w_div_wcrit_max",
            BaseKind::RotationOmega,
            "0.8d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "w_div_wcrit_max2",
            "w_div_wcrit_max2",
            BaseKind::RotationOmega,
            "0.95d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "simple_i_rot_flag",
            "simple_i_rot_flag",
            BaseKind::RotationOmega,
            ".true.",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "use_gravity_rotation_correction",
            "use_gravity_rotation_correction",
            BaseKind::RotationOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "mlt_use_rotation_correction",
            "mlt_use_rotation_correction",
            BaseKind::RotationOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "do_adjust_j_lost",
            "do_adjust_j_lost",
            BaseKind::RotationOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "adjust_j_fraction",
            "adjust_j_fraction",
            BaseKind::RotationOmega,
            "0.5d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "min_q_for_adjust_j_lost",
            "min_q_for_adjust_j_lost",
            BaseKind::RotationOmega,
            "0.8d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "min_j_div_delta_j",
            "min_j_div_delta_j",
            BaseKind::RotationOmega,
            "10.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "premix_omega",
            "premix_omega",
            BaseKind::RotationOmega,
            ".false.",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "omega_function_weight",
            "omega_function_weight",
            BaseKind::RotationOmega,
            "1.5d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "angular_momentum_error_warn",
            "angular_momentum_error_warn",
            BaseKind::RotationOmega,
            "1.0d-4",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "angular_momentum_error_retry",
            "angular_momentum_error_retry",
            BaseKind::RotationOmega,
            "1.0d-3",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "mdot_omega_power",
            "mdot_omega_power",
            BaseKind::RotationOmega,
            "0.5d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "max_rotational_mdot_boost",
            "max_rotational_mdot_boost",
            BaseKind::RotationOmega,
            "5.0d3",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "max_mdot_jump_for_rotation",
            "max_mdot_jump_for_rotation",
            BaseKind::RotationOmega,
            "2.5d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "rotational_mdot_kh_fac",
            "rotational_mdot_kh_fac",
            BaseKind::RotationOmega,
            "2.0d0",
            Capability::Rotation,
        ),
        sc(
            r,
            "controls",
            "rotational_mdot_boost_fac",
            "rotational_mdot_boost_fac",
            BaseKind::RotationOmega,
            "3.0d0",
            Capability::Rotation,
        ),
    ]);

    // --- Burning ---
    let b = Domain::Burning;
    c.extend([
        s(
            b,
            "star_job",
            "change_net",
            "change_net",
            BaseKind::BurningChangeNet,
            ".false.",
        ),
        s(
            b,
            "star_job",
            "new_net_name",
            "new_net_name",
            BaseKind::Burning,
            "'pp_extras.net'",
        ),
        sc(
            b,
            "star_job",
            "auto_extend_net",
            "auto_extend_net",
            BaseKind::Burning,
            ".false.",
            Capability::ExtendNet,
        ),
        s(
            b,
            "star_job",
            "use_3a_fl87",
            "use_3a_fl87",
            BaseKind::Burning,
            ".true.",
        ),
        s(
            b,
            "controls",
            "op_split_burn",
            "op_split_burn",
            BaseKind::BurningNoSplit,
            ".true.",
        ),
        s(
            b,
            "controls",
            "op_split_burn_min_t",
            "op_split_burn_min_t",
            BaseKind::Burning,
            "1.5d9",
        ),
        s(
            b,
            "controls",
            "op_split_burn_eps",
            "op_split_burn_eps",
            BaseKind::Burning,
            "1.0d-4",
        ),
        s(
            b,
            "controls",
            "op_split_burn_odescal",
            "op_split_burn_odescal",
            BaseKind::Burning,
            "1.0d-7",
        ),
        s(
            b,
            "controls",
            "max_abar_for_burning",
            "max_abar_for_burning",
            BaseKind::Burning,
            "120.0d0",
        ),
        s(
            b,
            "star_job",
            "use_special_weak_rates",
            "use_special_weak_rates",
            BaseKind::BurningSpecialWeak,
            ".false.",
        ),
        s(
            b,
            "star_job",
            "ion_coulomb_corrections",
            "ion_coulomb_corrections",
            BaseKind::BurningSpecialWeak,
            "'PCR2009'",
        ),
        s(
            b,
            "star_job",
            "electron_coulomb_corrections",
            "electron_coulomb_corrections",
            BaseKind::BurningSpecialWeak,
            "'Itoh2002'",
        ),
    ]);

    c
}

fn template_extras_bytes() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| {
        let suite = mesa_dir().join("star/test_suite");
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(&suite)
            .expect("read star/test_suite")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .collect();
        dirs.sort();
        for dir in dirs {
            let p = dir.join("src/run_star_extras.f90");
            if !p.is_file() {
                continue;
            }
            if let Ok(digest) = extras::extras_digest(&dir) {
                if extras::TEMPLATE_SHA256.contains(&digest.as_str()) {
                    return std::fs::read(&p).expect("read template extras");
                }
            }
        }
        panic!("no TEMPLATE_SHA256 run_star_extras.f90 found in test inputs");
    })
}

fn write_inlist(
    star_job: &[(&str, &str)],
    controls: &[(&str, &str)],
    extra: Option<(&str, &str, &str)>,
) -> (PathBuf, PathBuf) {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir()
        .join(format!("spyres_change_test_{}_{id}", std::process::id()));
    let src_dir = dir.join("src");
    std::fs::create_dir_all(&src_dir).expect("create temp src dir");
    std::fs::write(
        src_dir.join("run_star_extras.f90"),
        template_extras_bytes(),
    )
    .expect("write template extras");
    let path = dir.join("inlist");
    let mut sj: Vec<(&str, &str)> = star_job.to_vec();
    let mut ct: Vec<(&str, &str)> = controls.to_vec();
    if let Some((g, k, v)) = extra {
        let target = if g == "star_job" { &mut sj } else { &mut ct };
        if let Some(slot) =
            target.iter_mut().find(|(ek, _)| ek.eq_ignore_ascii_case(k))
        {
            *slot = (k, v);
        } else {
            target.push((k, v));
        }
    }
    let mut buf = String::from("&star_job\n");
    for (k, v) in sj {
        buf.push_str(&format!("  {k} = {v}\n"));
    }
    buf.push_str("/\n&kap\n  Zbase = 0.02d0\n/\n&controls\n");
    for (k, v) in ct {
        buf.push_str(&format!("  {k} = {v}\n"));
    }
    buf.push_str("/\n");
    std::fs::write(&path, buf).expect("write temp inlist");
    (dir, path)
}

fn remove_inlist(dir: PathBuf, path: PathBuf) {
    let _ = std::fs::remove_file(path);
    let src_dir = dir.join("src");
    let _ = std::fs::remove_file(src_dir.join("run_star_extras.f90"));
    let _ = std::fs::remove_dir(src_dir);
    let _ = std::fs::remove_dir(dir);
}

fn settings_map(cfg: &StarConfig) -> BTreeMap<&'static str, String> {
    cfg.settings().into_iter().collect()
}

fn settings_diff(base: &StarConfig, pert: &StarConfig) -> Vec<&'static str> {
    let a = settings_map(base);
    let b = settings_map(pert);
    let mut keys: BTreeSet<&'static str> = a.keys().copied().collect();
    keys.extend(b.keys().copied());
    keys.into_iter().filter(|k| a.get(k) != b.get(k)).collect()
}

fn find_line_class<'a>(
    case: &'a CaseConfig,
    group: &str,
    inlist_key: &str,
    name: &str,
) -> Option<&'a Class> {
    case.report
        .lines
        .iter()
        .find(|l| l.group == group && (l.name == inlist_key || l.name == name))
        .map(|l| &l.class)
}

fn inlist_pair(c: &Case) -> ((PathBuf, PathBuf), (PathBuf, PathBuf)) {
    if c.name == "do_wd_sedimentation_heating" {
        let (bsj, bct) = base_entries(BaseKind::Diffusion);
        let (psj, pct) = base_entries(BaseKind::DiffusionSedimentation);
        return (write_inlist(bsj, bct, None), write_inlist(psj, pct, None));
    }
    let (sj, ct) = base_entries(c.base);
    let base_extra = c.base_val.map(|v| (c.group, c.inlist_key, v));
    let pert_extra = Some((c.group, c.inlist_key, c.value));
    (
        write_inlist(sj, ct, base_extra),
        write_inlist(sj, ct, pert_extra),
    )
}

#[test]
fn change_test_covers_all_wind_and_rotation_intake_keys() {
    let list = cases();
    let covered_wind: BTreeSet<&str> = list
        .iter()
        .filter(|c| c.domain == Domain::Wind)
        .map(|c| c.name)
        .collect();
    let missing_wind: Vec<&str> = WIND_KEYS
        .iter()
        .copied()
        .filter(|k| !covered_wind.contains(k))
        .collect();
    assert!(
        missing_wind.is_empty(),
        "change_test missing WIND_KEYS: {missing_wind:?}"
    );

    let covered_rot: BTreeSet<(&str, &str)> = list
        .iter()
        .filter(|c| c.domain == Domain::Rotation)
        .map(|c| (c.group, c.name))
        .collect();
    let default_only: BTreeSet<&str> =
        ROTATION_DEFAULT_ONLY.iter().copied().collect();
    let missing_rot: Vec<(&str, &str)> = rotation::evolved_keys()
        .filter(|&(g, n)| {
            !default_only.contains(n) && !covered_rot.contains(&(g, n))
        })
        .collect();
    assert!(
        missing_rot.is_empty(),
        "change_test missing rotation::EVOLVED keys: {missing_rot:?}"
    );
}

#[test]
fn star_and_binary_change_tests_enforce_config_reach() {
    let mesa = mesa_dir();
    let bin_opts = BinaryRunOptions::default();
    let mut failures = Vec::new();
    let mut fixed_drops = Vec::new();
    let mut star_changed: BTreeSet<(&str, &str)> = BTreeSet::new();
    let mut seen_cases: BTreeSet<(&str, &str)> = BTreeSet::new();

    for c in cases() {
        seen_cases.insert((c.group, c.name));
        let ((bdir, bpath), (pdir, ppath)) = inlist_pair(&c);
        let mut base_case = CaseConfig::read(&bpath, &mesa)
            .unwrap_or_else(|e| panic!("base read {}: {e}", c.name));
        let mut pert_case = CaseConfig::read(&ppath, &mesa)
            .unwrap_or_else(|e| panic!("pert read {}: {e}", c.name));

        let base_class =
            find_line_class(&base_case, c.group, c.inlist_key, c.name);
        let pert_class =
            find_line_class(&pert_case, c.group, c.inlist_key, c.name);
        let is_honoured = matches!(pert_class, Some(Class::Honoured(_)))
            || matches!(base_class, Some(Class::Honoured(_)));
        if !is_honoured {
            failures.push(format!(
                "intake not Honoured for ({}, {}.{} = {}): base={base_class:?} pert={pert_class:?}",
                c.domain.as_str(),
                c.group,
                c.name,
                c.value
            ));
            remove_inlist(bdir, bpath);
            remove_inlist(pdir, ppath);
            continue;
        }

        // --- star_run ---
        let s_base = prepare_run_config(&mut base_case, &[], 0.02)
            .unwrap_or_else(|e| panic!("star base {}: {e}", c.name));
        let s_pert = prepare_run_config(&mut pert_case, &[], 0.02)
            .unwrap_or_else(|e| panic!("star pert {}: {e}", c.name));
        let s_diff = settings_diff(&s_base.cfg, &s_pert.cfg);
        let s_reaches = !s_diff.is_empty();
        if s_reaches {
            star_changed.insert((c.group, c.name));
        }
        let s_drop = is_known_drop("star", c.domain, c.name);
        if s_drop && s_reaches {
            fixed_drops.push(format!(
                "KNOWN_DROP FIXED: remove (\"star\", {}, \"{}\")",
                c.domain.as_str(),
                c.name
            ));
        } else if !s_drop && !s_reaches {
            let tag = if RESOLVED_EMPTY_DIFF_FIXTURES
                .iter()
                .any(|&(g, n, _, _)| g == c.group && n == c.name)
            {
                "in RESOLVED_EMPTY_DIFF_FIXTURES (regression)"
            } else {
                "OUTSIDE RESOLVED_EMPTY_DIFF_FIXTURES (new empty diff)"
            };
            failures.push(format!(
                "driver=star domain={} control={}.{} produced empty diff [{tag}]",
                c.domain.as_str(),
                c.group,
                c.name
            ));
        }

        // --- binary_run ---
        let (_, b_base) = prepare_binary_star_config(&bpath, &mesa, &bin_opts)
            .unwrap_or_else(|e| panic!("binary base {}: {e}", c.name));
        let (_, b_pert) = prepare_binary_star_config(&ppath, &mesa, &bin_opts)
            .unwrap_or_else(|e| panic!("binary pert {}: {e}", c.name));
        let b_cap_ok = match c.cap {
            Capability::Settings => true,
            Capability::Wind => b_pert.donor_wind_wired,
            Capability::Rotation => b_pert.start_rotation_wired,
            Capability::ExtendNet => b_pert.extend_net_wired,
        };
        let b_reaches =
            b_cap_ok && !settings_diff(&b_base.cfg, &b_pert.cfg).is_empty();
        let b_drop = is_known_drop("binary", c.domain, c.name);
        if b_drop && b_reaches {
            fixed_drops.push(format!(
                "KNOWN_DROP FIXED: remove (\"binary\", {}, \"{}\")",
                c.domain.as_str(),
                c.name
            ));
        } else if !b_drop && !b_reaches {
            failures.push(format!(
                "driver=binary domain={} control={}.{} dropped (cap_ok={b_cap_ok})",
                c.domain.as_str(),
                c.group,
                c.name
            ));
        }

        remove_inlist(bdir, bpath);
        remove_inlist(pdir, ppath);
    }

    // Core edge explicitly replaces an H-core predictive set on star_run.
    let (sj, ct) = base_entries(BaseKind::MixingPredictiveCore);
    let (cdir, cpath) = write_inlist(sj, ct, None);
    let mut core_case = CaseConfig::read(&cpath, &mesa).expect("core case");
    let core_prep =
        prepare_run_config(&mut core_case, &[], 0.02).expect("core prep");
    assert!(
        core_prep.core_edge_note.is_some(),
        "star_run must record core_edge replacement of H-core predictive_mix"
    );
    remove_inlist(cdir, cpath);

    for &(g, n, cause, src) in RESOLVED_EMPTY_DIFF_FIXTURES {
        assert!(
            seen_cases.contains(&(g, n)),
            "RESOLVED_EMPTY_DIFF_FIXTURES entry {g}.{n} ({cause:?}, {src}) missing from cases()"
        );
        assert!(
            star_changed.contains(&(g, n)),
            "RESOLVED_EMPTY_DIFF_FIXTURES entry {g}.{n} ({cause:?}, {src}) did not produce a non-empty diff on star_run"
        );
    }

    assert!(
        fixed_drops.is_empty() && failures.is_empty(),
        "failures:\n{}\nfixed_drops:\n{}",
        failures.join("\n"),
        fixed_drops.join("\n")
    );
}
