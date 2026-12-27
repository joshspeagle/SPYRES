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

use std::path::Path;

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
    ("smooth_d_st", "rotation_mix_info.f90"),
    ("smooth_nu_st", "rotation_mix_info.f90"),
    ("smooth_d_omega", "rotation_mix_info.f90:314"),
    ("smooth_am_nu_rot", "mix_info.f90"),
    ("d_omega_mixing_rate", "rotation_mix_info.f90:308"),
    (
        "d_omega_mixing_across_convection_boundary",
        "rotation_mix_info.f90:355",
    ),
    ("omega_function_weight", "mesh_functions.f90:84, 168"),
    ("mdot_omega_power", "winds.f90:427"),
    ("premix_omega", "evolve.f90:648"),
    ("surf_omega_div_omega_crit_limit", "evolve.f90:824"),
    ("surf_omega_div_omega_crit_tol", "evolve.f90:824"),
    ("rotational_mdot_kh_fac", "evolve.f90:824, 839"),
    ("rotational_mdot_boost_fac", "evolve.f90:824, 840"),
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
    for (switch, steps, target, at) in NEAR_ZAMS {
        let armed = if *steps {
            number(v, switch) > 0.0
        } else {
            flag(v, switch)
        };
        if armed && number(v, target) != 0.0 {
            on.push(format!(
                "{switch} with {target} = {} (run_star_support.f90:{at})",
                number(v, target)
            ));
        }
    }
    for hook in ["use_other_torque", "use_other_torque_implicit"] {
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
) -> Option<Class> {
    let at = rotation_only(group, name)?;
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

/// Whether the saved model at `path` carries rotation: bit 4 (`omega`) or
/// bit 12 (`j_rot`) of its file type (`read_model.f90:31, 39`), the
/// integer that opens the line `<type> -- model for mesa/star`.
///
/// # Errors
///
/// An unreadable file, or one without that line.
pub fn model_rotates(path: &Path) -> Result<bool, String> {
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
    Ok(kind & (1 << 4) != 0 || kind & (1 << 12) != 0)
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
