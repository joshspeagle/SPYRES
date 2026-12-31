// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotation that never turns on (`#2225`, rotation plan slice S0).
//!
//! The engine does not evolve rotation. MESA reads its rotation settings
//! only while `rotation_flag` is on (`star/private/mix_info.f90:287`,
//! `rotation_mix_info.f90`, `solve_omega_mix.f90`, `winds.f90:427`,
//! `mesh_functions.f90:84`, `evolve.f90:824`). A case that sets them in a
//! run where rotation never turns on gets the same result without them, so
//! each such setting is inert, with a reason that names every condition
//! checked. Rotation turns on in MESA `26.4.1` only in these ways:
//!
//! - the start model carries it (file type bit 4, `read_model.f90:31`):
//!   checked on the model file by [`refuse_rotating_start`] and on the
//!   start state by the caller (`j_rot`);
//! - `change_rotation_flag` or `change_initial_rotation_flag` with
//!   `new_rotation_flag` (`star/job/run_star_support.f90:2131-2134`);
//! - one of the six near-ZAMS triggers with a nonzero target
//!   (`run_star_support.f90:996-1066`), which MESA tests after every step
//!   while rotation is off (`:753-758`);
//! - the case's extras calling the star library's rotation routines.
//!
//! A torque hook (`use_other_torque`, `use_other_torque_implicit`) acts
//! only with rotation (`solve_omega_mix.f90:81, 201`); a case that names
//! one asks for rotation, so it keeps every rotation setting refused.
//!
//! Rotation turned on with omega = 0 everywhere (slice S2, step 1): when
//! the only trigger is `change_rotation_flag` or
//! `change_initial_rotation_flag` with `new_rotation_flag`, no setting adds
//! angular momentum ([`am_source`]: a nonzero omega target, any
//! `relax_*omega*` or `relax_*surface_rotation_v`, accreted `j`), every
//! other rotation setting is at its default and the start carries no
//! rotation, then omega stays 0 on every face and is the exact solution:
//! `fp = ft = 1` at `w = 0` (`hydro_rotation.f90:774-800`), every
//! rotational diffusion coefficient and torque vanishes, and the mass
//! change carries `j_rot = 0` (`adjust_mass.f90:430-432, 1173-1190`). The
//! engine runs such a case without rotation, and the trigger settings are
//! inert with that reason ([`ZERO_PREFIX`]): MESA's rotation terms are the
//! identity there, so nothing they do is dropped. A setting that adds
//! angular momentum in a case that turns rotation on is refused by its
//! own name.
//!
//! Rotation evolved (`#2225`, rotation wiring): when the only triggers
//! are the flag triggers and rotation is not zero everywhere, the engine
//! evolves it. Each setting of [`EVOLVED`] is honoured, and fills
//! [`StarConfig::rotation`] and [`StarConfig::rotation_run`]
//! ([`run_settings`]); every other rotation setting the case sets is
//! refused by its own name.
//!
//! Rotation evolved from the start (`#2225`): a saved model with `omega`
//! and `j_rot` (bits 4 and 12), loaded by a case with no trigger and no
//! setting of omega, starts from the file's `j_rot`
//! (`read_model.f90:102-128`) and evolves with the same settings
//! ([`check_start_model_evolved`]).

use std::path::Path;

use spyres_next_star::recipe::StarConfig;
use spyres_next_star::relax_omega::OmegaTarget;
use spyres_next_star::rotation::{RotationControls, StructureRotation};
use spyres_next_star::rotation_coeffs::RotMixControls;
use spyres_next_star::rotation_mass::JLostControls;
use spyres_next_star::rotation_run::{
    NearZams, RotationRun, StartRelaxOmega, UniformOmega,
};
use spyres_next_star::winds::WindControls;
use spyres_schema::ControlValue;

use super::table::Values;
use super::{Class, Line, Report};

/// Allowance name of a start that carries rotation. It cannot be allowed:
/// the run would drop the star's angular momentum.
pub const START_KEY: &str = "start_carries_rotation";

/// Prefix of the reason of every setting made inert here.
pub const INERT_PREFIX: &str = "acts only with rotation, which never turns on";

/// Prefix of the reason of every setting inert as rotation with omega = 0
/// everywhere.
pub const ZERO_PREFIX: &str = "rotation on with omega = 0 everywhere";

/// The `&star_job` switches that set omega, each with the target that
/// must be zero for omega to stay 0 (`run_star_support.f90:2138-2190`).
const OMEGA_SETS: &[(&str, &str)] = &[
    ("set_omega", "new_omega"),
    ("set_initial_omega", "new_omega"),
    ("set_surface_rotation_v", "new_surface_rotation_v"),
    ("set_initial_surface_rotation_v", "new_surface_rotation_v"),
    ("set_omega_div_omega_crit", "new_omega_div_omega_crit"),
    (
        "set_initial_omega_div_omega_crit",
        "new_omega_div_omega_crit",
    ),
];

/// The `&star_job` relax switches (`run_star_support.f90:2593-2654`),
/// refused by name whenever rotation turns on, whatever their target.
const RELAX: &[&str] = &[
    "relax_omega",
    "relax_initial_omega",
    "relax_omega_div_omega_crit",
    "relax_initial_omega_div_omega_crit",
    "relax_surface_rotation_v",
    "relax_initial_surface_rotation_v",
];

/// `&controls` members MESA reads only while `rotation_flag` is on, with
/// where.
const CONTROLS: &[(&str, &str)] = &[
    ("am_d_mix_factor", "mix_info.f90:1623-1634"),
    ("am_nu_factor", "mix_info.f90:1702-1712"),
    ("am_nu_visc_factor", "mix_info.f90:1641-1712"),
    ("am_nu_dsi_factor", "mix_info.f90:1641-1712"),
    ("am_nu_sh_factor", "mix_info.f90:1641-1712"),
    ("am_nu_ssi_factor", "mix_info.f90:1641-1712"),
    ("am_nu_es_factor", "mix_info.f90:1641-1712"),
    ("am_nu_gsf_factor", "mix_info.f90:1641-1712"),
    ("am_nu_st_factor", "mix_info.f90:1641-1712"),
    ("am_gradmu_factor", "rotation_mix_info.f90"),
    ("d_dsi_factor", "mix_info.f90:1625-1634"),
    ("d_sh_factor", "mix_info.f90:1625-1634"),
    ("d_ssi_factor", "mix_info.f90:1625-1634"),
    ("d_es_factor", "mix_info.f90:1625-1634"),
    ("d_gsf_factor", "mix_info.f90:1625-1634"),
    ("d_st_factor", "mix_info.f90:1625-1634"),
    ("d_visc_factor", "mix_info.f90:1675"),
    ("smooth_d_dsi", "rotation_mix_info.f90:117"),
    ("smooth_d_sh", "rotation_mix_info.f90:130"),
    ("smooth_d_ssi", "rotation_mix_info.f90:143"),
    ("smooth_d_es", "rotation_mix_info.f90:156"),
    ("smooth_d_gsf", "rotation_mix_info.f90:171"),
    ("smooth_d_st", "rotation_mix_info.f90:188"),
    ("smooth_nu_st", "rotation_mix_info.f90:189"),
    ("smooth_d_omega", "rotation_mix_info.f90:298-306"),
    ("smooth_am_nu_rot", "mix_info.f90:1842-1848"),
    ("d_omega_mixing_rate", "rotation_mix_info.f90:308"),
    (
        "d_omega_mixing_across_convection_boundary",
        "rotation_mix_info.f90:355",
    ),
    ("omega_function_weight", "mesh_functions.f90:84, 168"),
    ("mdot_omega_power", "winds.f90:287-293, 427-438"),
    ("premix_omega", "evolve.f90:648"),
    ("surf_omega_div_omega_crit_limit", "evolve.f90:824"),
    ("surf_omega_div_omega_crit_tol", "evolve.f90:824"),
    ("rotational_mdot_kh_fac", "evolve.f90:824, 839"),
    ("rotational_mdot_boost_fac", "evolve.f90:824, 840"),
    ("max_rotational_mdot_boost", "winds.f90:439-442"),
    ("max_mdot_jump_for_rotation", "winds.f90:462-464"),
    ("use_accreted_material_j", "adjust_mass.f90:430-432, 1175"),
    ("accreted_material_j", "adjust_mass.f90:430-432, 1178-1184"),
];

/// `&star_job` members that act only while `rotation_flag` is on, or only
/// through a trigger of [`triggers`], with where.
const STAR_JOB: &[(&str, &str)] = &[
    // D_omega is read only with rotation (mix_info.f90:1594-1702,
    // rotation_mix_info.f90:255-330); without it the flag only carries
    // the unused array through mass change and remesh
    // (adjust_mass.f90:453, mesh_adjust.f90:612).
    ("change_d_omega_flag", "run_star_support.f90:2119-2121"),
    (
        "change_initial_d_omega_flag",
        "run_star_support.f90:2119-2121",
    ),
    ("new_d_omega_flag", "run_star_support.f90:2119-2121"),
    ("new_rotation_flag", "run_star_support.f90:2131-2134"),
    ("change_rotation_flag", "run_star_support.f90:2131-2134"),
    (
        "change_initial_rotation_flag",
        "run_star_support.f90:2131-2134",
    ),
    ("new_omega", "run_star_support.f90:968-990, 2138-2190"),
    (
        "new_omega_div_omega_crit",
        "run_star_support.f90:981-990, 2167-2190",
    ),
    (
        "new_surface_rotation_v",
        "run_star_support.f90:968-974, 2150-2165",
    ),
    (
        "num_steps_to_relax_rotation",
        "run_star_support.f90:1036-1063, 2593-2654",
    ),
    (
        "relax_omega_max_yrs_dt",
        "run_star_support.f90:1037-1063, 2593-2654",
    ),
    ("set_omega", "run_star_support.f90:2138"),
    ("set_initial_omega", "run_star_support.f90:2144"),
    ("set_surface_rotation_v", "run_star_support.f90:2150"),
    (
        "set_initial_surface_rotation_v",
        "run_star_support.f90:2159",
    ),
    ("set_omega_div_omega_crit", "run_star_support.f90:2167"),
    (
        "set_initial_omega_div_omega_crit",
        "run_star_support.f90:2178",
    ),
    ("relax_omega", "run_star_support.f90:2593"),
    ("relax_initial_omega", "run_star_support.f90:2602"),
    ("relax_omega_div_omega_crit", "run_star_support.f90:2611"),
    (
        "relax_initial_omega_div_omega_crit",
        "run_star_support.f90:2624",
    ),
    ("relax_surface_rotation_v", "run_star_support.f90:2636"),
    (
        "relax_initial_surface_rotation_v",
        "run_star_support.f90:2648",
    ),
    (
        "set_near_zams_surface_rotation_v_steps",
        "run_star_support.f90:1000",
    ),
    ("set_near_zams_omega_steps", "run_star_support.f90:1010"),
    (
        "set_near_zams_omega_div_omega_crit_steps",
        "run_star_support.f90:1019",
    ),
    ("near_zams_relax_omega", "run_star_support.f90:1029"),
    (
        "near_zams_relax_omega_div_omega_crit",
        "run_star_support.f90:1040",
    ),
    (
        "near_zams_relax_initial_surface_rotation_v",
        "run_star_support.f90:1053",
    ),
];

/// The settings the engine honours when it evolves rotation, with where
/// MESA reads them.
const EVOLVED: &[(&str, &str, &str)] = &[
    (
        "star_job",
        "change_rotation_flag",
        "run_star_support.f90:2131-2134",
    ),
    (
        "star_job",
        "change_initial_rotation_flag",
        "run_star_support.f90:2131-2134",
    ),
    (
        "star_job",
        "new_rotation_flag",
        "run_star_support.f90:2131-2134",
    ),
    (
        "star_job",
        "change_d_omega_flag",
        "run_star_support.f90:2119-2121",
    ),
    (
        "star_job",
        "change_initial_d_omega_flag",
        "run_star_support.f90:2119-2121",
    ),
    (
        "star_job",
        "new_d_omega_flag",
        "run_star_support.f90:2119-2121",
    ),
    ("star_job", "change_w_div_wc_flag", "hydro_eqns.f90:592-664"),
    (
        "star_job",
        "change_initial_w_div_wc_flag",
        "hydro_eqns.f90:592-664",
    ),
    ("star_job", "new_w_div_wc_flag", "hydro_eqns.f90:592-664"),
    (
        "star_job",
        "use_w_div_wc_flag_with_rotation",
        "set_flags.f90:774-781",
    ),
    ("star_job", "set_omega", "run_star_support.f90:2138-2142"),
    (
        "star_job",
        "set_initial_omega",
        "run_star_support.f90:2144-2148",
    ),
    ("star_job", "new_omega", "run_star_support.f90:2138-2148"),
    (
        "star_job",
        "near_zams_relax_omega",
        "run_star_support.f90:1029-1038, 752-757",
    ),
    (
        "star_job",
        "near_zams_relax_omega_div_omega_crit",
        "run_star_support.f90:1040-1051, 752-757",
    ),
    (
        "star_job",
        "near_zams_relax_initial_surface_rotation_v",
        "run_star_support.f90:1053-1064, 752-757",
    ),
    (
        "star_job",
        "new_omega_div_omega_crit",
        "run_star_support.f90:1040-1051; relax.f90:1357-1362",
    ),
    (
        "star_job",
        "relax_initial_omega_div_omega_crit",
        "run_star_support.f90:2624-2634",
    ),
    (
        "star_job",
        "num_steps_to_relax_rotation",
        "relax.f90:1273-1282, 1354-1356",
    ),
    ("star_job", "relax_omega_max_yrs_dt", "relax.f90:1292-1293"),
    (
        "star_job",
        "set_cumulative_energy_error_each_relax",
        "relax.f90:4153-4154",
    ),
    (
        "star_job",
        "new_cumulative_energy_error",
        "relax.f90:4153-4154",
    ),
    (
        "star_job",
        "set_surface_rotation_v",
        "run_star_support.f90:2150-2156",
    ),
    (
        "star_job",
        "set_initial_surface_rotation_v",
        "run_star_support.f90:2158-2165",
    ),
    (
        "star_job",
        "new_surface_rotation_v",
        "run_star_support.f90:2150-2165",
    ),
    (
        "star_job",
        "set_omega_div_omega_crit",
        "run_star_support.f90:2167-2176",
    ),
    (
        "star_job",
        "set_initial_omega_div_omega_crit",
        "run_star_support.f90:2178-2188",
    ),
    ("controls", "d_dsi_factor", "mix_info.f90:1625-1634"),
    ("controls", "d_sh_factor", "mix_info.f90:1625-1634"),
    ("controls", "d_ssi_factor", "mix_info.f90:1625-1634"),
    ("controls", "d_es_factor", "mix_info.f90:1625-1634"),
    ("controls", "d_gsf_factor", "mix_info.f90:1625-1634"),
    ("controls", "d_st_factor", "mix_info.f90:1625-1634"),
    ("controls", "d_visc_factor", "mix_info.f90:1675"),
    ("controls", "am_nu_dsi_factor", "mix_info.f90:1641-1712"),
    ("controls", "am_nu_sh_factor", "mix_info.f90:1641-1712"),
    ("controls", "am_nu_ssi_factor", "mix_info.f90:1641-1712"),
    ("controls", "am_nu_es_factor", "mix_info.f90:1641-1712"),
    ("controls", "am_nu_gsf_factor", "mix_info.f90:1641-1712"),
    ("controls", "am_nu_st_factor", "mix_info.f90:1641-1712"),
    ("controls", "am_nu_visc_factor", "mix_info.f90:1641-1712"),
    ("controls", "am_nu_factor", "mix_info.f90:1702-1712"),
    (
        "controls",
        "am_nu_non_rotation_factor",
        "mix_info.f90:1702-1712",
    ),
    (
        "controls",
        "am_nu_omega_rot_factor",
        "mix_info.f90:1714-1745",
    ),
    (
        "controls",
        "am_nu_omega_non_rot_factor",
        "mix_info.f90:1714-1745",
    ),
    ("controls", "am_nu_j_rot_factor", "mix_info.f90:1714-1745"),
    (
        "controls",
        "am_nu_j_non_rot_factor",
        "mix_info.f90:1714-1745",
    ),
    ("controls", "am_d_mix_factor", "mix_info.f90:1623-1634"),
    ("controls", "am_gradmu_factor", "rotation_mix_info.f90"),
    (
        "controls",
        "skip_rotation_in_convection_zones",
        "rotation_mix_info.f90",
    ),
    ("controls", "smooth_d_dsi", "rotation_mix_info.f90:117"),
    ("controls", "smooth_d_sh", "rotation_mix_info.f90:130"),
    ("controls", "smooth_d_ssi", "rotation_mix_info.f90:143"),
    ("controls", "smooth_d_es", "rotation_mix_info.f90:156"),
    ("controls", "smooth_d_gsf", "rotation_mix_info.f90:171"),
    ("controls", "smooth_d_st", "rotation_mix_info.f90:188"),
    ("controls", "smooth_nu_st", "rotation_mix_info.f90:189"),
    (
        "controls",
        "smooth_d_omega",
        "rotation_mix_info.f90:298-306",
    ),
    ("controls", "st_angsml", "rotation_mix_info.f90:151-209"),
    ("controls", "st_angsmt", "rotation_mix_info.f90:151-209"),
    (
        "controls",
        "d_omega_mixing_rate",
        "rotation_mix_info.f90:308",
    ),
    (
        "controls",
        "d_omega_mixing_across_convection_boundary",
        "rotation_mix_info.f90:355",
    ),
    (
        "controls",
        "max_q_for_d_omega_zero_in_convection_region",
        "rotation_mix_info.f90",
    ),
    (
        "controls",
        "d_mix_rotation_max_logt_full_on",
        "mix_info.f90:1597-1621",
    ),
    (
        "controls",
        "d_mix_rotation_min_logt_full_off",
        "mix_info.f90:1597-1621",
    ),
    (
        "controls",
        "d_mix_rotation_min_tau_full_on",
        "mix_info.f90:1597-1621",
    ),
    (
        "controls",
        "d_mix_rotation_min_tau_full_off",
        "mix_info.f90:1597-1621",
    ),
    ("controls", "w_div_wcrit_max", "hydro_rotation.f90"),
    ("controls", "w_div_wcrit_max2", "hydro_rotation.f90"),
    ("controls", "simple_i_rot_flag", "hydro_rotation.f90"),
    (
        "controls",
        "use_gravity_rotation_correction",
        "hydro_momentum.f90:351-352",
    ),
    (
        "controls",
        "mlt_use_rotation_correction",
        "turb_info.f90:125-134",
    ),
    ("controls", "do_adjust_j_lost", "adjust_mass.f90"),
    ("controls", "adjust_j_fraction", "adjust_mass.f90"),
    ("controls", "min_q_for_adjust_j_lost", "adjust_mass.f90"),
    ("controls", "min_j_div_delta_j", "adjust_mass.f90"),
    ("controls", "premix_omega", "evolve.f90:648-650"),
    (
        "controls",
        "omega_function_weight",
        "mesh_functions.f90:84, 168, 257-260",
    ),
    (
        "controls",
        "angular_momentum_error_warn",
        "solve_omega_mix.f90:296-313",
    ),
    (
        "controls",
        "angular_momentum_error_retry",
        "solve_omega_mix.f90:296-313",
    ),
    // The rotational wind boost (`winds.f90:287-302, 412-476`).
    ("controls", "mdot_omega_power", "winds.f90:287-293, 427-438"),
    ("controls", "max_rotational_mdot_boost", "winds.f90:439-442"),
    (
        "controls",
        "max_mdot_jump_for_rotation",
        "winds.f90:462-464",
    ),
    ("controls", "rotational_mdot_kh_fac", "winds.f90:433-436"),
    ("controls", "rotational_mdot_boost_fac", "winds.f90:433-436"),
];

/// Every `(group, name)` entry honoured when rotation evolves, for
/// completeness checks against the driver change test.
pub fn evolved_keys() -> impl Iterator<Item = (&'static str, &'static str)> {
    EVOLVED.iter().map(|&(g, n, _)| (g, n))
}

/// `&controls` members of [`CONTROLS`] the engine does not port, each with
/// why its MESA default turns nothing on. While rotation evolves, a member
/// of [`CONTROLS`] that is neither honoured nor listed here is refused
/// even at its default (`#2225`): a default that acts and is not ported
/// would otherwise pass as *not looked at yet*.
const DEFAULT_OFF: &[(&str, &str)] = &[
    (
        "smooth_am_nu_rot",
        "no smoothing at its default 0 (mix_info.f90:1842-1848)",
    ),
    (
        "surf_omega_div_omega_crit_limit",
        "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 \
         (evolve.f90:794, 824)",
    ),
    (
        "surf_omega_div_omega_crit_tol",
        "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 \
         (evolve.f90:794, 824)",
    ),
    (
        "use_accreted_material_j",
        "off at its default .false. (adjust_mass.f90:430-432, 1175)",
    ),
    (
        "accreted_material_j",
        "read only with use_accreted_material_j (adjust_mass.f90:1175-1184)",
    ),
];

/// The six near-ZAMS triggers (`run_star_support.f90:996-1066`): the
/// switch, whether it is a step count, and the target that must be
/// nonzero.
const NEAR_ZAMS: &[(&str, bool, &str, &str)] = &[
    (
        "set_near_zams_surface_rotation_v_steps",
        true,
        "new_surface_rotation_v",
        "1000-1007",
    ),
    ("set_near_zams_omega_steps", true, "new_omega", "1010-1017"),
    (
        "set_near_zams_omega_div_omega_crit_steps",
        true,
        "new_omega_div_omega_crit",
        "1019-1027",
    ),
    ("near_zams_relax_omega", false, "new_omega", "1029-1038"),
    (
        "near_zams_relax_omega_div_omega_crit",
        false,
        "new_omega_div_omega_crit",
        "1040-1051",
    ),
    (
        "near_zams_relax_initial_surface_rotation_v",
        false,
        "new_surface_rotation_v",
        "1053-1064",
    ),
];

/// The `star_job` members of [`EVOLVED`] that only the near-ZAMS start
/// reads ([`near_zams_start`]).
const NEAR_ZAMS_ONLY: &[&str] = &[
    "near_zams_relax_omega",
    "near_zams_relax_omega_div_omega_crit",
    "near_zams_relax_initial_surface_rotation_v",
    "new_omega_div_omega_crit",
    "num_steps_to_relax_rotation",
    "relax_omega_max_yrs_dt",
    "set_cumulative_energy_error_each_relax",
    "new_cumulative_energy_error",
];

/// Routines of the star library through which extras turn rotation on or
/// act on it.
const EXTRAS_CALLS: &[&str] = &[
    "set_rotation_flag",
    "set_uniform_omega",
    "relax_uniform_omega",
    "other_torque",
];

fn flag(v: &dyn Values, name: &str) -> bool {
    matches!(
        v.get("star_job", name, 1),
        Some(ControlValue::Logical(true))
    ) || matches!(
        v.get("controls", name, 1),
        Some(ControlValue::Logical(true))
    )
}

#[allow(clippy::cast_precision_loss)]
fn number(v: &dyn Values, name: &str) -> f64 {
    match v.get("star_job", name, 1) {
        Some(ControlValue::Float(x)) => x,
        Some(ControlValue::Integer(i)) => i as f64,
        _ => 0.0,
    }
}

/// What turns rotation on in this case, other than the start model: each
/// item names the settings and the MESA lines. Empty when nothing does.
#[must_use]
pub fn triggers(v: &dyn Values) -> Vec<String> {
    let mut on = flag_triggers(v);
    on.extend(other_triggers(v));
    on
}

/// The first armed near-ZAMS switch of [`NEAR_ZAMS`], in MESA's
/// `else if` order (`run_star_support.f90:996-1066`), with its target's
/// value: only that one acts.
fn near_zams_armed(
    v: &dyn Values,
) -> Option<(&'static str, bool, &'static str, &'static str, f64)> {
    NEAR_ZAMS.iter().find_map(|&(switch, steps, target, at)| {
        let armed = if steps {
            number(v, switch) > 0.0
        } else {
            flag(v, switch)
        };
        let x = number(v, target);
        (armed && x != 0.0).then_some((switch, steps, target, at, x))
    })
}

/// Whether `w_div_wc_flag` is enabled (local Roche solve inside the
/// structure row; `hydro_eqns.f90:592-664`, `set_flags.f90:774-781`).
fn w_div_wc_flag_on(v: &dyn Values) -> bool {
    flag(v, "use_w_div_wc_flag_with_rotation")
        || ((flag(v, "change_w_div_wc_flag")
            || flag(v, "change_initial_w_div_wc_flag"))
            && flag(v, "new_w_div_wc_flag"))
}

/// Whether `j_rot_flag` is turned on (unported alongside `w_div_wc_flag`).
fn j_rot_flag_on(v: &dyn Values) -> bool {
    (flag(v, "change_j_rot_flag") || flag(v, "change_initial_j_rot_flag"))
        && flag(v, "new_j_rot_flag")
}

/// Whether `relax_initial_omega_div_omega_crit` runs at start time
/// (`run_star_support.f90:2624-2634`): the switch is on and rotation turns
/// on from the start via flag triggers.
fn relax_initial_omega_crit_on(v: &dyn Values) -> bool {
    flag(v, "relax_initial_omega_div_omega_crit")
        && !flag_triggers(v).is_empty()
}

/// The near-ZAMS rotation start the engine runs, when the case asks for
/// one of the three relaxations (`near_zams_relax_*`,
/// `run_star_support.f90:1029-1064`) and nothing turns rotation on from
/// the start (the switch acts only while `rotation_flag` is off, `:754`):
/// the switch, where MESA reads it, and the target.
fn near_zams_start(
    v: &dyn Values,
) -> Option<(&'static str, &'static str, OmegaTarget)> {
    if !flag_triggers(v).is_empty() {
        return None;
    }
    let (switch, steps, _, at, x) = near_zams_armed(v)?;
    if steps {
        return None;
    }
    let target = match switch {
        "near_zams_relax_omega" => OmegaTarget::Omega(x),
        "near_zams_relax_omega_div_omega_crit" => {
            OmegaTarget::OmegaDivOmegaCrit(x)
        }
        _ => OmegaTarget::SurfaceV(x),
    };
    Some((switch, at, target))
}

/// What turns on the rotation the engine evolves: the flag triggers, or
/// the near-ZAMS start.
fn evolved_triggers(v: &dyn Values) -> Vec<String> {
    let mut on = flag_triggers(v);
    if let Some((switch, at, target)) = near_zams_start(v) {
        on.push(format!(
            "{switch} ({target:?}), after the first step that reaches \
             Lnuc_div_L_zams_limit (run_star_support.f90:{at}, 752-757)"
        ));
    }
    on
}

/// Whether the case asks to turn rotation off via `change_rotation_flag` or
/// `change_initial_rotation_flag` with `new_rotation_flag = .false.`
/// (`run_star_support.f90:2131-2134`, `set_flags.f90:748-804`).
#[must_use]
pub fn turns_rotation_off(v: &dyn Values) -> bool {
    !flag(v, "new_rotation_flag")
        && (flag(v, "change_rotation_flag")
            || flag(v, "change_initial_rotation_flag"))
}

/// Reads `(turns_off, change_rotation_flag, change_initial_rotation_flag)`
/// from an intake [`Report`] (`run_star_support.f90:2131-2134`,
/// `set_flags.f90:748-804`).
#[must_use]
pub fn report_turns_rotation_off(report: &Report) -> (bool, bool, bool) {
    use spyres_next_star::receipts::ReceiptValue;
    let is_true = |name: &str| {
        report
            .lines
            .iter()
            .find(|l| l.group == "star_job" && l.name == name)
            .is_some_and(|l| {
                matches!(
                    ReceiptValue::parse_fortran(&l.value),
                    ReceiptValue::Bool(true)
                )
            })
    };
    let change = is_true("change_rotation_flag");
    let change_init = is_true("change_initial_rotation_flag");
    let new_flag = is_true("new_rotation_flag");
    (!new_flag && (change || change_init), change, change_init)
}

/// The triggers that only switch the flag on:
/// `change_rotation_flag` or `change_initial_rotation_flag` with
/// `new_rotation_flag` (`run_star_support.f90:2131-2134`).
fn flag_triggers(v: &dyn Values) -> Vec<String> {
    let mut on = Vec::new();
    if flag(v, "new_rotation_flag") {
        for c in ["change_rotation_flag", "change_initial_rotation_flag"] {
            if flag(v, c) {
                on.push(format!(
                    "{c} with new_rotation_flag (run_star_support.f90:2131-2134)"
                ));
            }
        }
    }
    on
}

/// Every trigger but [`flag_triggers`]: a near-ZAMS target, a torque
/// hook, a rotation call in the extras.
fn other_triggers(v: &dyn Values) -> Vec<String> {
    let mut on = Vec::new();
    // Only the first armed switch acts; the engine runs it when it is a
    // relaxation and rotation is otherwise off ([`near_zams_start`]).
    if near_zams_start(v).is_none() {
        if let Some((switch, _, target, at, x)) = near_zams_armed(v) {
            on.push(format!(
                "{switch} with {target} = {x} (run_star_support.f90:{at})"
            ));
        }
    }
    for hook in ["use_other_torque", "use_other_torque_implicit"] {
        if hook == "use_other_torque" && v.declared_other_torque() {
            continue;
        }
        if flag(v, hook) {
            on.push(format!(
                "{hook}, a torque hook, which acts only with rotation \
                 (solve_omega_mix.f90:81, 201)"
            ));
        }
    }
    if let Some(dir) = v.case_dir() {
        match super::extras::mentions(dir, EXTRAS_CALLS) {
            Ok(calls) => {
                for call in calls {
                    let fn_name = call.split_whitespace().next().unwrap_or("");
                    if fn_name == "other_torque" && v.declared_other_torque() {
                        continue;
                    }
                    if v.declared_inactive_extras_calls().contains(&fn_name) {
                        continue;
                    }
                    on.push(format!("the case's extras call {call}"));
                }
            }
            Err(e) => on.push(format!(
                "the case's extras cannot be checked for rotation calls ({e})"
            )),
        }
    }
    on
}

/// Why setting `name` of `group` adds angular momentum (makes omega
/// nonzero), if it does: a switch of [`OMEGA_SETS`] on with a nonzero
/// target, a switch of [`RELAX`] on, or `use_accreted_material_j` on.
#[must_use]
pub fn am_source(v: &dyn Values, group: &str, name: &str) -> Option<String> {
    match group {
        "star_job" => {
            if let Some((_, target)) =
                OMEGA_SETS.iter().find(|(s, _)| *s == name)
            {
                let x = number(v, target);
                return (flag(v, name) && x != 0.0).then(|| {
                    format!(
                        "sets omega from {target} = {x}, not zero \
                         (run_star_support.f90:2138-2190)"
                    )
                });
            }
            (RELAX.contains(&name) && flag(v, name)).then(|| {
                "relaxes omega towards a target \
                 (run_star_support.f90:2593-2654)"
                    .to_owned()
            })
        }
        "controls" => (name == "use_accreted_material_j" && flag(v, name))
            .then(|| {
                "gives accreted material the angular momentum \
                 accreted_material_j (adjust_mass.f90:1175-1190)"
                    .to_owned()
            }),
        _ => None,
    }
}

/// Whether rotation turns on with omega = 0 everywhere (module
/// documentation): the flag triggers only, no [`am_source`], and every
/// other rotation setting at its default.
#[must_use]
pub fn zero_rotation(v: &dyn Values) -> bool {
    if flag_triggers(v).is_empty() || !other_triggers(v).is_empty() {
        return false;
    }
    let tables = [("controls", CONTROLS), ("star_job", STAR_JOB)];
    tables.iter().all(|(group, table)| {
        table.iter().all(|(name, _)| {
            am_source(v, group, name).is_none()
                && (zero_ok(group, name) || v.at_default(group, name, 1))
        })
    })
}

/// The settings a zero-rotation case may set: the flag triggers and the
/// omega switches with their targets (checked zero by [`am_source`]).
fn zero_ok(group: &str, name: &str) -> bool {
    group == "star_job"
        && (matches!(
            name,
            "change_rotation_flag"
                | "change_initial_rotation_flag"
                | "new_rotation_flag"
                | "new_omega"
                | "new_surface_rotation_v"
                | "new_omega_div_omega_crit"
        ) || OMEGA_SETS.iter().any(|(s, _)| *s == name))
}

/// Whether the engine evolves rotation in this case (module
/// documentation): the flag triggers only, and rotation not zero
/// everywhere ([`zero_rotation`]).
#[must_use]
pub fn evolved(v: &dyn Values) -> bool {
    !evolved_triggers(v).is_empty()
        && other_triggers(v).is_empty()
        && !zero_rotation(v)
}

fn ctl(v: &dyn Values, name: &str) -> Option<ControlValue> {
    v.get("controls", name, 1)
}

/// A real `&controls` member, or `default` when it is not a number.
#[allow(clippy::cast_precision_loss)]
fn ctl_real(v: &dyn Values, name: &str, default: f64) -> f64 {
    match ctl(v, name) {
        Some(ControlValue::Float(x)) => x,
        Some(ControlValue::Integer(i)) => i as f64,
        _ => default,
    }
}

/// An integer `&controls` member, or `0` (MESA's default for the
/// `smooth_*` widths) when it is not an integer.
fn ctl_int(v: &dyn Values, name: &str) -> i64 {
    match ctl(v, name) {
        Some(ControlValue::Integer(i)) => i,
        _ => 0,
    }
}

/// An integer `&star_job` member, or `default` when it is not an integer.
fn job_int(v: &dyn Values, name: &str, default: i64) -> i64 {
    match v.get("star_job", name, 1) {
        Some(ControlValue::Integer(i)) => i,
        _ => default,
    }
}

/// A real `&star_job` member, or `default` when it is not a number.
#[allow(clippy::cast_precision_loss)]
fn job_real(v: &dyn Values, name: &str, default: f64) -> f64 {
    match v.get("star_job", name, 1) {
        Some(ControlValue::Float(x)) => x,
        Some(ControlValue::Integer(i)) => i as f64,
        _ => default,
    }
}

/// `set_cumulative_energy_error_each_relax` (default `.true.`,
/// `star_job.defaults:2374`).
fn each_relax(v: &dyn Values) -> bool {
    !matches!(
        v.get("star_job", "set_cumulative_energy_error_each_relax", 1),
        Some(ControlValue::Logical(false))
    )
}

/// A logical `&controls` member, or `default` when it is not logical.
fn ctl_flag(v: &dyn Values, name: &str, default: bool) -> bool {
    match ctl(v, name) {
        Some(ControlValue::Logical(b)) => b,
        _ => default,
    }
}

/// `am_nu_rot_flag` as `star_job` sets it: `change_am_nu_rot_flag` or
/// `change_initial_am_nu_rot_flag` with `new_am_nu_rot_flag`
/// (`run_star_support.f90`, `star_job.defaults:1818-1824`).
fn am_nu_rot_flag(v: &dyn Values) -> bool {
    (flag(v, "change_am_nu_rot_flag")
        || flag(v, "change_initial_am_nu_rot_flag"))
        && flag(v, "new_am_nu_rot_flag")
}

/// The rotational wind boost's controls (`winds.f90:412-476`) from the
/// case into `w`, for a run whose rotation evolves.
fn set_wind_boost(v: &dyn Values, w: &mut WindControls) {
    let r = |n: &str, d: f64| ctl_real(v, n, d);
    w.mdot_omega_power = r("mdot_omega_power", w.mdot_omega_power);
    w.max_rotational_mdot_boost =
        r("max_rotational_mdot_boost", w.max_rotational_mdot_boost);
    w.max_mdot_jump_for_rotation =
        r("max_mdot_jump_for_rotation", w.max_mdot_jump_for_rotation);
    w.rotational_mdot_kh_fac =
        r("rotational_mdot_kh_fac", w.rotational_mdot_kh_fac);
    w.rotational_mdot_boost_fac =
        r("rotational_mdot_boost_fac", w.rotational_mdot_boost_fac);
}

/// The run's rotation settings from the case's values (MESA's defaults
/// for what the case leaves unset): the structure's, `adjust_J_lost`'s,
/// and the transport, mixing and start settings.
#[must_use]
pub fn run_settings(
    v: &dyn Values,
) -> (StructureRotation, JLostControls, RotationRun) {
    let r = |n: &str, d: f64| ctl_real(v, n, d);
    let b = |n: &str, d: bool| ctl_flag(v, n, d);
    let rc = RotationControls::default();
    let structure = StructureRotation {
        controls: RotationControls {
            w_max: r("w_div_wcrit_max", rc.w_max),
            w_max2: r("w_div_wcrit_max2", rc.w_max2),
            // Local `do1_w_div_wc_eqn` solve inside the structure row
            // (`hydro_eqns.f90:592-664`, `set_flags.f90:774-781`).
            w_div_wc_flag: w_div_wc_flag_on(v),
            simple_i_rot: b("simple_i_rot_flag", rc.simple_i_rot),
        },
        gravity_correction: b("use_gravity_rotation_correction", true),
        mlt_correction: b("mlt_use_rotation_correction", true),
    };
    let jd = JLostControls::default();
    let use_acc_j = b("use_accreted_material_j", jd.use_accreted_material_j);
    let j_lost = JLostControls {
        do_adjust: b("do_adjust_j_lost", jd.do_adjust),
        fraction: r("adjust_j_fraction", jd.fraction),
        min_q: r("min_q_for_adjust_j_lost", jd.min_q),
        min_j_div_delta_j: r("min_j_div_delta_j", jd.min_j_div_delta_j),
        use_accreted_material_j: use_acc_j,
        accreted_material_j: use_acc_j.then(|| r("accreted_material_j", 0.0)),
    };
    let d = RotMixControls::default();
    let change_d_omega = flag(v, "change_d_omega_flag")
        || flag(v, "change_initial_d_omega_flag");
    let mix = RotMixControls {
        d_dsi_factor: r("d_dsi_factor", d.d_dsi_factor),
        d_sh_factor: r("d_sh_factor", d.d_sh_factor),
        d_ssi_factor: r("d_ssi_factor", d.d_ssi_factor),
        d_es_factor: r("d_es_factor", d.d_es_factor),
        d_gsf_factor: r("d_gsf_factor", d.d_gsf_factor),
        d_st_factor: r("d_st_factor", d.d_st_factor),
        d_visc_factor: r("d_visc_factor", d.d_visc_factor),
        am_nu_dsi_factor: r("am_nu_dsi_factor", d.am_nu_dsi_factor),
        am_nu_sh_factor: r("am_nu_sh_factor", d.am_nu_sh_factor),
        am_nu_ssi_factor: r("am_nu_ssi_factor", d.am_nu_ssi_factor),
        am_nu_es_factor: r("am_nu_es_factor", d.am_nu_es_factor),
        am_nu_gsf_factor: r("am_nu_gsf_factor", d.am_nu_gsf_factor),
        am_nu_st_factor: r("am_nu_st_factor", d.am_nu_st_factor),
        am_nu_visc_factor: r("am_nu_visc_factor", d.am_nu_visc_factor),
        am_nu_factor: r("am_nu_factor", d.am_nu_factor),
        am_nu_non_rotation_factor: r(
            "am_nu_non_rotation_factor",
            d.am_nu_non_rotation_factor,
        ),
        am_nu_omega_rot_factor: r(
            "am_nu_omega_rot_factor",
            d.am_nu_omega_rot_factor,
        ),
        am_nu_omega_non_rot_factor: r(
            "am_nu_omega_non_rot_factor",
            d.am_nu_omega_non_rot_factor,
        ),
        am_nu_j_rot_factor: r("am_nu_j_rot_factor", d.am_nu_j_rot_factor),
        am_nu_j_non_rot_factor: r(
            "am_nu_j_non_rot_factor",
            d.am_nu_j_non_rot_factor,
        ),
        am_d_mix_factor: r("am_d_mix_factor", d.am_d_mix_factor),
        am_gradmu_factor: r("am_gradmu_factor", d.am_gradmu_factor),
        skip_rotation_in_convection_zones: b(
            "skip_rotation_in_convection_zones",
            d.skip_rotation_in_convection_zones,
        ),
        clip_d_limit: r("clip_d_limit", d.clip_d_limit),
        st_angsml: r("st_angsml", d.st_angsml),
        st_angsmt: r("st_angsmt", d.st_angsmt),
        d_omega_flag: change_d_omega && flag(v, "new_d_omega_flag"),
        // Its default, the only value the engine takes: any other is
        // refused where the table reads it.
        use_d_omega_for_am_nu_rot: d.use_d_omega_for_am_nu_rot,
        d_omega_mixing_rate: r("d_omega_mixing_rate", d.d_omega_mixing_rate),
        d_omega_mixing_across_convection_boundary: b(
            "d_omega_mixing_across_convection_boundary",
            d.d_omega_mixing_across_convection_boundary,
        ),
        max_q_for_d_omega_zero_in_convection_region: r(
            "max_q_for_d_omega_zero_in_convection_region",
            d.max_q_for_d_omega_zero_in_convection_region,
        ),
        d_mix_rotation_max_log_t_full_on: r(
            "d_mix_rotation_max_logt_full_on",
            d.d_mix_rotation_max_log_t_full_on,
        ),
        d_mix_rotation_min_log_t_full_off: r(
            "d_mix_rotation_min_logt_full_off",
            d.d_mix_rotation_min_log_t_full_off,
        ),
        d_mix_rotation_min_tau_full_on: r(
            "d_mix_rotation_min_tau_full_on",
            d.d_mix_rotation_min_tau_full_on,
        ),
        d_mix_rotation_min_tau_full_off: r(
            "d_mix_rotation_min_tau_full_off",
            d.d_mix_rotation_min_tau_full_off,
        ),
        // At its default (off); set, the table refuses it.
        smooth: spyres_next_star::rotation_coeffs::RotSmooth {
            d_dsi: ctl_int(v, "smooth_d_dsi"),
            d_sh: ctl_int(v, "smooth_d_sh"),
            d_ssi: ctl_int(v, "smooth_d_ssi"),
            d_es: ctl_int(v, "smooth_d_es"),
            d_gsf: ctl_int(v, "smooth_d_gsf"),
            d_st: ctl_int(v, "smooth_d_st"),
            nu_st: ctl_int(v, "smooth_nu_st"),
            d_omega: ctl_int(v, "smooth_d_omega"),
        },
        stop_for_bad_nums: d.stop_for_bad_nums,
    };
    // Each switch that is on replaces the last uniform omega, in MESA's
    // order (run_star_support.f90:2138-2188).
    let mut start = None;
    for (switch, kind) in [
        ("set_omega", 0),
        ("set_initial_omega", 0),
        ("set_surface_rotation_v", 1),
        ("set_initial_surface_rotation_v", 1),
        ("set_omega_div_omega_crit", 2),
        ("set_initial_omega_div_omega_crit", 2),
    ] {
        if flag(v, switch) {
            start = Some(match kind {
                0 => UniformOmega::Omega(number(v, "new_omega")),
                1 => {
                    UniformOmega::SurfaceV(number(v, "new_surface_rotation_v"))
                }
                _ => UniformOmega::OmegaDivOmegaCrit(number(
                    v,
                    "new_omega_div_omega_crit",
                )),
            });
        }
    }
    let rd = RotationRun::default();
    let run = RotationRun {
        mix,
        start,
        premix_omega: b("premix_omega", rd.premix_omega),
        j_error_warn: r("angular_momentum_error_warn", rd.j_error_warn),
        j_error_retry: r("angular_momentum_error_retry", rd.j_error_retry),
        omega_function_weight: r(
            "omega_function_weight",
            rd.omega_function_weight,
        ),
        retry_fault: 0,
        st_follow: true,
        species_d_follow: true,
        near_zams: near_zams_start(v).map(|(_, _, target)| NearZams {
            lnuc_div_l_zams_limit: r("lnuc_div_l_zams_limit", 0.9),
            target,
            num_steps: job_int(v, "num_steps_to_relax_rotation", 100),
            max_yrs_dt: job_real(v, "relax_omega_max_yrs_dt", 1e9),
            cumulative_energy_error: each_relax(v)
                .then(|| job_real(v, "new_cumulative_energy_error", 0.0)),
        }),
        relax_start: relax_initial_omega_crit_on(v).then(|| StartRelaxOmega {
            target: OmegaTarget::OmegaDivOmegaCrit(job_real(
                v,
                "new_omega_div_omega_crit",
                0.0,
            )),
            num_steps: job_int(v, "num_steps_to_relax_rotation", 100),
            max_yrs_dt: job_real(v, "relax_omega_max_yrs_dt", 1e9),
        }),
    };
    (structure, j_lost, run)
}

/// Where the engine honours `name` of `group` when it evolves rotation,
/// if it does.
fn evolved_at(group: &str, name: &str) -> Option<&'static str> {
    EVOLVED
        .iter()
        .find(|(g, n, _)| *g == group && *n == name)
        .map(|(_, _, at)| *at)
}

/// Where MESA reads `name` of `group` only with rotation, if it does.
fn rotation_only(group: &str, name: &str) -> Option<&'static str> {
    let table = match group {
        "controls" => CONTROLS,
        "star_job" => STAR_JOB,
        _ => return None,
    };
    table.iter().find(|(n, _)| *n == name).map(|(_, at)| *at)
}

/// The class of a rotation setting the case sets, or `None` for any other
/// member and for one at MESA's default (left to the table).
pub(crate) fn classify(
    group: &str,
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    // The near-ZAMS settings are honoured only where the engine runs
    // that start; elsewhere nothing it ports reads them (except
    // `new_omega_div_omega_crit`, which `set_*_omega_div_omega_crit` also
    // reads).
    let omega_crit_set = group == "star_job"
        && name == "new_omega_div_omega_crit"
        && (flag(v, "set_omega_div_omega_crit")
            || flag(v, "set_initial_omega_div_omega_crit"));
    let relax_init_w_crit = relax_initial_omega_crit_on(v);
    let relax_init_key = relax_init_w_crit
        && group == "star_job"
        && matches!(
            name,
            "relax_initial_omega_div_omega_crit"
                | "new_omega_div_omega_crit"
                | "num_steps_to_relax_rotation"
                | "relax_omega_max_yrs_dt"
        );
    let honoured = evolved_at(group, name).filter(|_| {
        if group == "star_job" && name == "relax_initial_omega_div_omega_crit" {
            return relax_init_w_crit;
        }
        !(group == "star_job" && NEAR_ZAMS_ONLY.contains(&name))
            || near_zams_start(v).is_some()
            || omega_crit_set
            || relax_init_key
    });
    let only = rotation_only(group, name);
    if honoured.is_none() && only.is_none() {
        return None;
    }
    if group == "star_job"
        && turns_rotation_off(v)
        && matches!(
            name,
            "change_rotation_flag"
                | "change_initial_rotation_flag"
                | "new_rotation_flag"
        )
    {
        return Some(Class::Honoured(
            "turns rotation off: clears omega/j_rot/D_omega/am_nu_rot and \
             disables w_div_wc_flag/j_rot_flag (run_star_support.f90:2131-2134, \
             set_flags.f90:748-804)"
                .to_owned(),
        ));
    }
    if group == "star_job"
        && j_rot_flag_on(v)
        && matches!(
            name,
            "change_j_rot_flag"
                | "change_initial_j_rot_flag"
                | "new_j_rot_flag"
                | "change_w_div_wc_flag"
                | "change_initial_w_div_wc_flag"
                | "new_w_div_wc_flag"
                | "use_w_div_wc_flag_with_rotation"
        )
    {
        return Some(Class::Refused {
            key: name.to_owned(),
            why: "j_rot_flag (and w_div_wc_flag with j_rot_flag) is not ported"
                .to_owned(),
        });
    }
    if group == "controls"
        && name == "smooth_am_nu_rot"
        && !v.at_default(group, name, 1)
        && !am_nu_rot_flag(v)
    {
        return Some(Class::InertByCase(
            "read only with am_nu_rot_flag (mix_info.f90:1814, \
             1842-1848), which the case leaves off"
                .to_owned(),
        ));
    }
    if evolved(v) {
        if honoured.is_some() && relax_init_key {
            match name {
                "new_omega_div_omega_crit" => {
                    let x = job_real(v, name, 0.0);
                    if !x.is_finite() {
                        return Some(Class::Refused {
                            key: name.to_owned(),
                            why: "must be finite".to_owned(),
                        });
                    }
                }
                "num_steps_to_relax_rotation" => {
                    let n = job_int(v, name, 100);
                    if n <= 0 {
                        return Some(Class::Refused {
                            key: name.to_owned(),
                            why: "must be > 0 (relax.f90:1278-1282)".to_owned(),
                        });
                    }
                }
                "relax_omega_max_yrs_dt" => {
                    let x = job_real(v, name, 1e9);
                    if !x.is_finite() || x <= 0.0 {
                        return Some(Class::Refused {
                            key: name.to_owned(),
                            why: "must be finite and > 0 (relax.f90:1292-1293)"
                                .to_owned(),
                        });
                    }
                }
                _ => {}
            }
        }
        if honoured.is_some()
            && name == "set_cumulative_energy_error_each_relax"
            && !each_relax(v)
        {
            return Some(Class::Refused {
                key: name.to_owned(),
                why: "with a near-ZAMS rotation start the engine sets the \
                      cumulative energy error after the relax \
                      (relax.f90:4153-4154); it does not add up the relax's \
                      own steps, which .false. asks for"
                    .to_owned(),
            });
        }
        if let Some(at) = honoured {
            if cfg.rotation_run.is_none() {
                let (structure, j_lost, run) = run_settings(v);
                cfg.rotation = Some((structure, j_lost));
                cfg.rotation_run = Some(run);
                set_wind_boost(v, &mut cfg.winds);
            }
            return Some(Class::Honoured(format!(
                "rotation evolved, which the case turns on: {} ({at})",
                evolved_triggers(v).join("; ")
            )));
        }
        if matches!(name, "use_accreted_material_j" | "accreted_material_j")
            && group == "controls"
            && ctl_flag(v, "use_accreted_material_j", false)
        {
            let j_val = ctl_real(v, "accreted_material_j", 0.0);
            if !j_val.is_finite() {
                return Some(Class::Refused {
                    key: "accreted_material_j".to_owned(),
                    why: "must be finite".to_owned(),
                });
            }
            cfg.use_accreted_material_j = true;
            cfg.accreted_material_j = j_val;
            return Some(Class::Honoured(
                if name == "use_accreted_material_j" {
                    "accreted material uses accreted_material_j (adjust_mass.f90:1175-1184)"
                    .to_owned()
                } else {
                    format!(
                    "specific angular momentum of accreted material {j_val:e} cm^2/s (adjust_mass.f90:1178-1184)"
                )
                },
            ));
        }
        if matches!(
            name,
            "surf_omega_div_omega_crit_limit" | "surf_omega_div_omega_crit_tol"
        ) && group == "controls"
            && ctl_int(v, "max_mdot_redo_cnt") > 0
        {
            let x = ctl_real(
                v,
                name,
                if name == "surf_omega_div_omega_crit_limit" {
                    0.99
                } else {
                    0.05
                },
            );
            if name == "surf_omega_div_omega_crit_limit" {
                if x.is_finite() && x > 0.0 {
                    cfg.implicit_mdot.surf_omega_div_omega_crit_limit = x;
                    return Some(Class::Honoured(format!(
                        "critical-rotation mdot redo target {x:e} (evolve.f90:753, 824)"
                    )));
                }
                return Some(Class::Refused {
                    key: name.to_owned(),
                    why: "must be finite and > 0".to_owned(),
                });
            }
            if x.is_finite() && x >= 0.0 {
                cfg.implicit_mdot.surf_omega_div_omega_crit_tol = x;
                return Some(Class::Honoured(format!(
                    "critical-rotation mdot redo bracket tolerance {x:e} (evolve.f90:942, 1002)"
                )));
            }
            return Some(Class::Refused {
                key: name.to_owned(),
                why: "must be finite and >= 0".to_owned(),
            });
        }
        if matches!(
            name,
            "surf_omega_div_omega_crit_limit" | "surf_omega_div_omega_crit_tol"
        ) && group == "controls"
            && ctl_int(v, "max_mdot_redo_cnt") <= 0
        {
            return Some(Class::InertByCase(
                "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 (evolve.f90:794, 824)"
                    .to_owned(),
            ));
        }
        if group == "star_job"
            && name == "new_omega_div_omega_crit"
            && !flag(v, "set_omega_div_omega_crit")
            && !flag(v, "set_initial_omega_div_omega_crit")
            && !flag(v, "relax_omega_div_omega_crit")
            && !flag(v, "relax_initial_omega_div_omega_crit")
            && near_zams_start(v).is_none()
        {
            return Some(Class::InertByCase(
                "read only with set_*/relax_*/near_zams_*omega_div_omega_crit (run_star_support.f90:981-990, 2167-2190)"
                    .to_owned(),
            ));
        }
        if group == "star_job"
            && name == "relax_omega_max_yrs_dt"
            && !RELAX.iter().any(|k| flag(v, k))
            && near_zams_start(v).is_none()
        {
            return Some(Class::InertByCase(
                "read only with relax_*rotation/omega or near_zams_relax_* (run_star_support.f90:1037-1063, 2593-2654)"
                    .to_owned(),
            ));
        }
        if v.at_default(group, name, 1) {
            if group != "controls" {
                return None;
            }
            return Some(match DEFAULT_OFF.iter().find(|(n, _)| *n == name) {
                Some((_, why)) => Class::AtDefault(why),
                None => Class::Refused {
                    key: name.to_owned(),
                    why: format!(
                        "acts at its MESA default with rotation ({}), in \
                             a case where the engine evolves rotation; the \
                             engine does not port this setting",
                        only.unwrap_or("rotation")
                    ),
                },
            });
        }
        let what = am_source(v, group, name).unwrap_or_else(|| {
            format!("acts with rotation ({})", only.unwrap_or("rotation"))
        });
        return Some(Class::Refused {
            key: name.to_owned(),
            why: format!(
                "{what}, in a case where the engine evolves rotation; the \
                 engine does not port this setting"
            ),
        });
    }
    let at = only?;
    if v.at_default(group, name, 1) {
        return None;
    }
    let on = triggers(v);
    if !on.is_empty() && zero_rotation(v) {
        return Some(Class::InertByCase(format!(
            "{ZERO_PREFIX} ({at}): {}; no setting adds angular momentum and \
             the start is checked to carry none, so omega = 0 is exact \
             (fp = ft = 1, hydro_rotation.f90:774-800; no rotational mixing \
             or torque; j_rot = 0 through mass change, adjust_mass.f90:430-432) \
             and the engine runs without rotation",
            on.join("; ")
        )));
    }
    if !on.is_empty() {
        if let Some(why) = am_source(v, group, name) {
            return Some(Class::Refused {
                key: name.to_owned(),
                why: format!(
                    "{why}, in a case that turns rotation on: {}; the engine \
                     does not evolve rotation",
                    on.join("; ")
                ),
            });
        }
    }
    Some(if on.is_empty() {
        Class::InertByCase(format!(
            "{INERT_PREFIX} ({at}): no change_rotation_flag or \
             change_initial_rotation_flag with new_rotation_flag, every \
             near-ZAMS target zero or its switch off \
             (run_star_support.f90:996-1066, 2131-2134), no torque hook, no \
             rotation call in the case's extras; the start is checked to \
             carry no rotation"
        ))
    } else if group == "star_job"
        && name == "new_rotation_flag"
        && !flag(v, "change_rotation_flag")
        && !flag(v, "change_initial_rotation_flag")
    {
        Class::Inert(
            "read only with change_rotation_flag or \
             change_initial_rotation_flag (run_star_support.f90:2131-2136); \
             every do_rotation_near_zams branch overwrites it to .true. \
             (run_star_support.f90:1002-1056)",
        )
    } else {
        Class::Refused {
            key: name.to_owned(),
            why: format!(
                "acts only with rotation ({at}), which the case turns on: {}; \
                 the engine does not evolve rotation",
                on.join("; ")
            ),
        }
    })
}

/// The rotation bits of the saved model at `path`: bit 4 (`omega`) and
/// bit 12 (`j_rot`) of its file type (`read_model.f90:31, 39`), the
/// integer that opens the line `<type> -- model for mesa/star`.
///
/// # Errors
///
/// An unreadable file, or one without that line.
pub fn model_rotation_bits(path: &Path) -> Result<(bool, bool), String> {
    let kind = model_file_type(path)?;
    Ok((kind & (1 << 4) != 0, kind & (1 << 12) != 0))
}

/// Whether the saved model at `path` carries rotation: bit 4 (`omega`) or
/// bit 12 (`j_rot`) of its file type (`read_model.f90:31, 39`), the
/// integer that opens the line `<type> -- model for mesa/star`.
///
/// # Errors
///
/// An unreadable file, or one without that line.
pub fn model_rotates(path: &Path) -> Result<bool, String> {
    let (omega, j_rot) = model_rotation_bits(path)?;
    Ok(omega || j_rot)
}

/// The file type of the saved model at `path` (see [`model_rotates`]).
fn model_file_type(path: &Path) -> Result<u64, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let kind = text
        .lines()
        .take(50)
        .find_map(|l| {
            let (n, rest) = l.trim_start().split_once(' ')?;
            rest.trim_start()
                .starts_with("-- model for mesa/star")
                .then(|| n.parse::<u64>().ok())
                .flatten()
        })
        .ok_or_else(|| {
            format!(
                "{}: no `<type> -- model for mesa/star` line",
                path.display()
            )
        })?;
    Ok(kind)
}

/// Records that the start carries rotation (`what` says how it was seen):
/// a refusal under [`START_KEY`], which no allowance lifts, and every
/// setting made inert here refused again, by name.
pub fn refuse_rotating_start(report: &mut Report, what: &str) {
    for l in &mut report.lines {
        let Class::InertByCase(why) = &l.class else {
            continue;
        };
        if why.starts_with(INERT_PREFIX) || why.starts_with(ZERO_PREFIX) {
            l.class = Class::Refused {
                key: l.name.clone(),
                why: format!(
                    "acts only with rotation, and the start carries it \
                     ({what}); the engine does not evolve rotation"
                ),
            };
        }
    }
    if !report.lines.iter().any(|l| l.name == START_KEY) {
        report.lines.push(Line {
            group: "star_job",
            name: START_KEY.to_owned(),
            value: what.to_owned(),
            source: "start".to_owned(),
            class: Class::Refused {
                key: START_KEY.to_owned(),
                why: format!(
                    "the start carries rotation ({what}); the engine does not \
                     evolve it and will not drop it"
                ),
            },
        });
    }
}

/// [`refuse_rotating_start`] when the model the case loads, at `path`,
/// carries rotation. A file that cannot be read is left to the run's
/// start-state check.
pub fn check_start_model(report: &mut Report, path: &Path) {
    if let Ok(true) = model_rotates(path) {
        let what = format!(
            "the start model {} has rotation in its file type",
            path.file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
        );
        refuse_rotating_start(report, &what);
    }
}

/// Rotation evolved from a rotating start (`#2225`): when the model the
/// case loads, at `path`, carries rotation and nothing else turns it on or
/// sets omega (no trigger, no omega switch, no relaxation of omega), MESA
/// takes `j_rot` from the file and forms omega from it
/// (`read_model.f90:102-128`), and the engine evolves rotation from that
/// `j_rot` with the case's settings: each setting of [`EVOLVED`] that was
/// made inert as rotation never turning on is honoured, and every other
/// one refused by its own name. A file with `omega` or `j_rot` alone, as
/// the reader refuses it, gets [`refuse_rotating_start`], as does any other
/// rotating start.
pub fn check_start_model_evolved(
    report: &mut Report,
    path: &Path,
    v: &dyn Values,
    cfg: &mut StarConfig,
) {
    let Ok((omega, j_rot)) = model_rotation_bits(path) else {
        return;
    };
    if !omega && !j_rot {
        return;
    }
    let what = format!(
        "the start model {} has rotation in its file type",
        path.file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
    );
    let sets_omega = OMEGA_SETS.iter().any(|(s, _)| flag(v, s))
        || RELAX.iter().any(|s| flag(v, s));
    // The reader takes `j_rot` only with `omega` (`init_mod`): a file with
    // either bit alone keeps the refusal.
    if (omega && j_rot)
        && turns_rotation_off(v)
        && triggers(v).is_empty()
        && !sets_omega
    {
        // MESA `set_rotation_flag(id, .false.)` (`set_flags.f90:748-804`,
        // `run_star_support.f90:2131-2134`): disables rotation and clears
        // `omega`/`j_rot`/`D_omega`/`am_nu_rot` and `w_div_wc`/`j_rot` flags.
        cfg.rotation = None;
        cfg.rotation_run = None;
        for l in &mut report.lines {
            if l.group == "star_job"
                && matches!(
                    l.name.as_str(),
                    "change_rotation_flag"
                        | "change_initial_rotation_flag"
                        | "new_rotation_flag"
                )
            {
                l.class = Class::Honoured(format!(
                    "turns rotation off on {what}: clears omega/j_rot/\
                     D_omega/am_nu_rot and disables w_div_wc_flag/\
                     j_rot_flag (run_star_support.f90:2131-2134, \
                     set_flags.f90:748-804)"
                ));
            }
        }
        return;
    }
    // The flag triggers do nothing here: `star_set_rotation_flag(.true.)`
    // returns at once on a star that rotates (`set_flags.f90:759`).
    if !(omega && j_rot) || !other_triggers(v).is_empty() || sets_omega {
        refuse_rotating_start(report, &what);
        return;
    }
    let (structure, j_lost, run) = run_settings(v);
    cfg.rotation = Some((structure, j_lost));
    cfg.rotation_run = Some(run);
    set_wind_boost(v, &mut cfg.winds);
    for l in &mut report.lines {
        // A rotation control at its default, which the table left *not
        // looked at yet*: judged as in [`classify`] for evolved rotation.
        if matches!(l.class, Class::NotLookedAt)
            && l.group == "controls"
            && rotation_only("controls", &l.name).is_some()
        {
            l.class = if let Some(at) = evolved_at("controls", &l.name) {
                Class::Honoured(format!(
                    "rotation evolved from the start ({what}; j_rot from the \
                     file, read_model.f90:107-116) ({at})"
                ))
            } else if matches!(
                l.name.as_str(),
                "use_accreted_material_j" | "accreted_material_j"
            ) && cfg.use_accreted_material_j
            {
                Class::Honoured(
                    "accreted material specific angular momentum (adjust_mass.f90:1175-1184)"
                        .to_owned(),
                )
            } else if matches!(
                l.name.as_str(),
                "surf_omega_div_omega_crit_limit"
                    | "surf_omega_div_omega_crit_tol"
            ) && cfg.implicit_mdot.max_mdot_redo_cnt > 0
            {
                classify_omega_crit_redo(&l.name, &l.value, cfg)
            } else if let Some((_, why)) =
                DEFAULT_OFF.iter().find(|(n, _)| *n == l.name)
            {
                Class::AtDefault(why)
            } else {
                Class::Refused {
                    key: l.name.clone(),
                    why: format!(
                        "acts at its MESA default with rotation, which the \
                         start carries ({what}); the engine does not port \
                         this setting"
                    ),
                }
            };
            continue;
        }
        let Class::InertByCase(why) = &l.class else {
            continue;
        };
        if !why.starts_with(INERT_PREFIX) {
            continue;
        }
        let base = l.name.split('(').next().unwrap_or(&l.name).to_owned();
        if matches!(
            base.as_str(),
            "surf_omega_div_omega_crit_limit" | "surf_omega_div_omega_crit_tol"
        ) && cfg.implicit_mdot.max_mdot_redo_cnt > 0
        {
            l.class = classify_omega_crit_redo(&base, &l.value, cfg);
            continue;
        }
        l.class = match evolved_at(l.group, &base) {
            Some(at) => Class::Honoured(format!(
                "rotation evolved from the start ({what}; j_rot from the \
                 file, read_model.f90:107-116) ({at})"
            )),
            None => Class::Refused {
                key: base,
                why: format!(
                    "acts with rotation, which the start carries ({what}); \
                     the engine does not port this setting"
                ),
            },
        };
    }
}

fn classify_omega_crit_redo(
    name: &str,
    raw: &str,
    cfg: &mut StarConfig,
) -> Class {
    let parsed = spyres_next_star::receipts::ReceiptValue::parse_fortran(raw);
    let val = match parsed {
        spyres_next_star::receipts::ReceiptValue::Float(x) => Some(x),
        #[allow(clippy::cast_precision_loss)]
        spyres_next_star::receipts::ReceiptValue::Int(i) => Some(i as f64),
        _ => None,
    };
    if name == "surf_omega_div_omega_crit_limit" {
        match val {
            Some(x) if x.is_finite() && x > 0.0 => {
                cfg.implicit_mdot.surf_omega_div_omega_crit_limit = x;
                Class::Honoured(format!(
                    "critical-rotation mdot redo target {x:e} \
                     (evolve.f90:753, 824)"
                ))
            }
            _ => Class::Refused {
                key: name.to_owned(),
                why: "must be finite and > 0".to_owned(),
            },
        }
    } else {
        match val {
            Some(x) if x.is_finite() && x >= 0.0 => {
                cfg.implicit_mdot.surf_omega_div_omega_crit_tol = x;
                Class::Honoured(format!(
                    "critical-rotation mdot redo bracket tolerance {x:e} \
                     (evolve.f90:942, 1002)"
                ))
            }
            _ => Class::Refused {
                key: name.to_owned(),
                why: "must be finite and >= 0".to_owned(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_omega_crit_redo_parses_fortran_and_validates_bounds() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let c_tol = classify_omega_crit_redo(
            "surf_omega_div_omega_crit_tol",
            "0.06d0",
            &mut cfg,
        );
        assert!(matches!(c_tol, Class::Honoured(_)), "{c_tol:?}");
        assert_eq!(cfg.implicit_mdot.surf_omega_div_omega_crit_tol, 0.06);

        let c_lim = classify_omega_crit_redo(
            "surf_omega_div_omega_crit_limit",
            "0.985d0",
            &mut cfg,
        );
        assert!(matches!(c_lim, Class::Honoured(_)), "{c_lim:?}");
        assert_eq!(cfg.implicit_mdot.surf_omega_div_omega_crit_limit, 0.985);

        let bad_tol = classify_omega_crit_redo(
            "surf_omega_div_omega_crit_tol",
            "-0.1d0",
            &mut cfg,
        );
        assert!(matches!(bad_tol, Class::Refused { .. }), "{bad_tol:?}");

        let bad_lim = classify_omega_crit_redo(
            "surf_omega_div_omega_crit_limit",
            "0.0d0",
            &mut cfg,
        );
        assert!(matches!(bad_lim, Class::Refused { .. }), "{bad_lim:?}");
    }
}
