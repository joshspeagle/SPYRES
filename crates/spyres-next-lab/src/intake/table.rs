// SPDX-License-Identifier: GPL-3.0-or-later
//! The class of every control of a case (`#2225`): what the engine does
//! with it, and the settings it sets. Controls not named here are judged
//! by the generic rule of [`super::CaseConfig`]: inert at MESA's default,
//! refused away from it.

use spyres_schema::ControlValue;

use super::Class;
use spyres_next_micro::KapError;
use spyres_next_star::accretion::AccretionComposition;
use spyres_next_star::not_reached::Reach;
use spyres_next_star::recipe::StarConfig;

mod velocity;

/// What the case asks for that the run takes from it besides
/// [`StarConfig`]: the stop conditions `star_run` applies.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CaseStops {
    /// `max_model_number` (`None`: no limit).
    pub max_model_number: Option<u64>,
    /// `&star_job steps_to_take_before_terminate` (`None`: unset or `< 0`):
    /// `max_model_number = model_number + n` at the start of the run, in
    /// place of `max_model_number` (`run_star_support.f90:2014-2019`).
    pub steps_to_take_before_terminate: Option<u64>,
}

/// Effective values of the case, by group and name, defaults included.
pub trait Values {
    /// Element `k` (1 for a scalar) of a member, defaults included.
    fn get(&self, group: &str, name: &str, k: usize) -> Option<ControlValue>;
    /// Whether the value of element `k` is MESA's default.
    fn at_default(&self, group: &str, name: &str, k: usize) -> bool;
    /// Elements of an array the case sets.
    fn set_elements(&self, group: &str, name: &str) -> Vec<usize>;
    /// The case's work directory (its inlists and shipped models), when
    /// known.
    fn case_dir(&self) -> Option<&std::path::Path> {
        None
    }
    /// Whether the case's hook declaration accounts for `use_other_torque`
    /// (`Hook("other_torque")` or `NotPointed`). `false` when no declaration
    /// is attached, keeping undeclared `use_other_torque` refused.
    fn declared_other_torque(&self) -> bool {
        false
    }
    /// Whether the case's start `.mod` file carries `u_flag` (`bit_for_u`,
    /// `read_model.f90:345`). `false` when unset or unknown.
    fn start_has_u(&self) -> bool {
        false
    }

    /// Star-library rotation call names declared inactive for this part of
    /// a multi-part test (skipped by static `EXTRAS_CALLS` scanning).
    fn declared_inactive_extras_calls(&self) -> &[&str] {
        &[]
    }
}

fn real(v: Option<ControlValue>) -> Option<f64> {
    #[allow(clippy::cast_precision_loss)]
    match v? {
        ControlValue::Float(x) => Some(x),
        ControlValue::Integer(i) => Some(i as f64),
        _ => None,
    }
}

fn flag(v: Option<ControlValue>) -> Option<bool> {
    match v? {
        ControlValue::Logical(b) => Some(b),
        _ => None,
    }
}

fn text(v: Option<ControlValue>) -> String {
    match v {
        Some(ControlValue::String(s)) => s.trim().to_owned(),
        _ => String::new(),
    }
}

/// `Skye_solid_mixing_rule`: MESA's two rules, compared as written
/// (`eos/private/skye_coulomb_solid.f90:332-339`).
fn skye_solid_mixing_rule(rule: &str, cfg: &mut StarConfig) -> Class {
    use spyres_next_star::recipe::SkyeSolidMixingRule;
    match rule {
        "PC" => {
            cfg.skye_solid_mixing_rule = SkyeSolidMixingRule::Pc;
            Class::Honoured(
                "MESA's default: the Potekhin & Chabrier solid mixing rule"
                    .to_owned(),
            )
        }
        "Ogata" => {
            cfg.skye_solid_mixing_rule = SkyeSolidMixingRule::Ogata;
            Class::Honoured(
                "the Ogata, Iyetomi & Ichimaru (1993) solid mixing rule (skye_coulomb_solid.f90:332-333): the solid free energy's mixing term on the engine's fast paths and smooth Skye phase form, as with 'PC'"
                    .to_owned(),
            )
        }
        _ => refused(
            "skye_solid_mixing_rule",
            "MESA stops on a rule other than 'Ogata' or 'PC' (skye_coulomb_solid.f90:334-339)",
        ),
    }
}

/// `use_Skye`, `use_FreeEOS` and `use_OPAL_SCVH`: the components of the
/// `eosDT` blend (`eosdt_eval.f90:471,600,665`, `eos.defaults:92,135,175`).
/// Off, the component's region falls to the next one in MESA's order,
/// down to `HELM`; any component off sends every zone through the frozen
/// cascade, which reads the same switches.
fn eos_component(name: &str, on: Option<bool>, cfg: &mut StarConfig) -> Class {
    let Some(on) = on else {
        return refused(name, "not a logical");
    };
    let (slot, label) = match name {
        "use_skye" => (&mut cfg.eos_components.skye, "Skye"),
        "use_freeeos" => (&mut cfg.eos_components.free_eos, "FreeEOS"),
        _ => (&mut cfg.eos_components.opal_scvh, "OPAL/SCVH"),
    };
    *slot = on;
    Class::Honoured(if on {
        format!("{label} on, MESA's default")
    } else {
        format!(
            "{label} off: its region falls to the next component of the eosDT blend (eosdt_eval.f90:471,600,665), every zone through the frozen cascade"
        )
    })
}

/// `&eos` PC density limits (`logRho1_PC_limit`, `logRho2_PC_limit`;
/// `pc/mod.rs:40-42`) and Skye rectangular blend switches
/// (`use_simple_Skye_blends`, `logRho_min_for_any_Skye`,
/// `logRho_min_for_all_skye`; `blend_dt.rs:649`, `skye/mod.rs:49-51`).
fn eos_blend_control(
    name: &str,
    v: Option<ControlValue>,
    cfg: &mut StarConfig,
) -> Class {
    match name {
        "use_simple_skye_blends" => {
            let Some(on) = flag(v) else {
                return refused(name, "not a logical");
            };
            cfg.eos_blends.use_simple_skye_blends = Some(on);
            Class::Honoured(format!(
                "use_simple_Skye_blends = {on} passed to EosConfig::skye (blend_dt.rs:649)"
            ))
        }
        "logrho1_pc_limit"
        | "logrho2_pc_limit"
        | "logrho_min_for_any_skye"
        | "logrho_min_for_all_skye"
        | "mass_fraction_limit_for_skye" => {
            let Some(x) = real(v).filter(|x| x.is_finite()) else {
                return refused(name, "expected finite real");
            };
            let slot = match name {
                "logrho1_pc_limit" => &mut cfg.eos_blends.log_rho1_pc_limit,
                "logrho2_pc_limit" => &mut cfg.eos_blends.log_rho2_pc_limit,
                "logrho_min_for_any_skye" => {
                    &mut cfg.eos_blends.log_rho_min_for_any_skye
                }
                "logrho_min_for_all_skye" => {
                    &mut cfg.eos_blends.log_rho_min_for_all_skye
                }
                _ => {
                    if x < 0.0 || x > 1.0 {
                        return refused(
                            name,
                            "mass_fraction_limit_for_Skye must be in [0, 1]",
                        );
                    }
                    &mut cfg.eos_blends.mass_fraction_limit_for_skye
                }
            };
            *slot = Some(x);
            Class::Honoured(format!(
                "{name} = {x} passed to EosConfig (frozen eosDT cascade)"
            ))
        }
        _ => refused(name, "not an eos blend override"),
    }
}

fn refused(key: &str, why: &str) -> Class {
    Class::Refused {
        key: key.to_owned(),
        why: why.to_owned(),
    }
}

/// MESA's special rates (`#2225`): every slot with a reaction and a file
/// replaces that reaction's rate table (`read_rates_from_files`,
/// `rates/public/rates_lib.f90:135-150`, from `star/private/net.f90:735`),
/// whatever `num_special_rate_factors` is; slots
/// `1..=num_special_rate_factors` with a reaction set its rate factor
/// (`set_rate_factors`, `star/job/run_star_support.f90:1476-1527`). The
/// run's network carries both ([`StarConfig::special_rates`]); a reaction
/// with a factor that is not in the network stops the run when the network
/// is built, as MESA stops (`:1510-1517, 1525`).
fn special_rates(name: &str, v: &dyn Values, cfg: &mut StarConfig) -> Class {
    const G: &str = "star_job";
    let mut slots = v.set_elements(G, "reaction_for_special_factor");
    slots.extend(v.set_elements(G, "filename_of_special_rate"));
    slots.extend(v.set_elements(G, "special_rate_factor"));
    slots.sort_unstable();
    slots.dedup();
    let rxn = |k: usize| text(v.get(G, "reaction_for_special_factor", k));
    let tables: Vec<(String, String)> = slots
        .iter()
        .map(|&k| (rxn(k), text(v.get(G, "filename_of_special_rate", k))))
        .filter(|(r, f)| !r.is_empty() && !f.is_empty())
        .collect();
    let num = match v.get(G, "num_special_rate_factors", 1) {
        Some(ControlValue::Integer(n)) => usize::try_from(n).unwrap_or(0),
        _ => 0,
    };
    let mut factors = Vec::new();
    for k in 1..=num {
        let r = rxn(k);
        if r.is_empty() {
            continue;
        }
        let Some(f) = real(v.get(G, "special_rate_factor", k)) else {
            return refused(name, "special_rate_factor is not a number");
        };
        factors.push((r, f));
    }
    cfg.special_rates.tables = tables;
    cfg.special_rates.factors = factors;
    cfg.special_rates.dir = v.case_dir().map(std::path::Path::to_path_buf);
    let sr = &cfg.special_rates;
    let list = |xs: Vec<String>| {
        if xs.is_empty() {
            "none".to_owned()
        } else {
            xs.join(", ")
        }
    };
    let t = list(
        sr.tables
            .iter()
            .map(|(r, f)| format!("{r} from {f}"))
            .collect(),
    );
    let f = list(
        sr.factors
            .iter()
            .map(|(r, x)| format!("{r} x {x}"))
            .collect(),
    );
    match name {
        "reaction_for_special_factor" | "filename_of_special_rate" => Class::Borrowed(format!(
            "special rate tables through the frozen network construction ({t}); factors: {f}"
        )),
        _ => Class::Honoured(format!(
            "special rate factors on the run's network ({f}); tables: {t}"
        )),
    }
}

/// `new_Z`: MESA reads it only to change or relax Z when the run starts
/// (`run_star_support.f90:2290-2298, 2386-2398`), before the capture the
/// engine starts from.
fn new_z(v: &dyn Values) -> Class {
    let on = |n: &str| flag(v.get("star_job", n, 1)) == Some(true);
    if on("change_z") || on("change_initial_z") {
        return Class::Honoured(
            "the metals of a loaded model scaled to it (set_z, \
             adjust_xyz.f90:1223-1353; run_star_support.f90:2290-2298); \
             other starts refuse change_Z"
                .to_owned(),
        );
    }
    if ["relax_z", "relax_initial_z"].iter().any(|n| on(n)) {
        Class::Honoured(
            "target metallicity for relax_Z / relax_initial_Z \
             (relax.f90:3536-3685)"
                .to_owned(),
        )
    } else {
        Class::Inert(
            "read only with change_Z, change_initial_Z, relax_Z or relax_initial_Z (run_star_support.f90:2290-2298, 2386-2398), all off",
        )
    }
}

/// Convective premixing (`do_conv_premix`,
/// `star/private/conv_premix.f90`) and the controls that act with it, set
/// in `cfg` at once, with the class of `name` (`#2225`); `None` while it
/// is off (the tables class the controls then).
fn premix_controls(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    const NAMES: [&str; 6] = [
        "do_conv_premix",
        "do_premix_heating",
        "conv_premix_fix_pgas",
        "conv_premix_avoid_increase",
        "conv_premix_time_factor",
        "conv_premix_dump_snapshots",
    ];
    let get = |n: &str| v.get("controls", n, 1);
    if !NAMES.contains(&name) || flag(get("do_conv_premix")) != Some(true) {
        return None;
    }
    let heating = flag(get("do_premix_heating"))?;
    cfg.premix = Some(spyres_next_star::premix::PremixSettings {
        heating,
        lazy: true,
    });
    Some(match name {
        "do_conv_premix" => {
            let predictive = (1..=NUM_PREDICTIVE_SETS)
                .any(|j| flag(v.get("controls", "predictive_mix", j)) == Some(true));
            if predictive {
                refused(
                    name,
                    "with predictive mixing on, MESA stops at the first boundary it treats (predictive_mix.f90:158-161)",
                )
            } else if text(v.get("controls", "energy_eqn_option", 1)) == "eps_grav" {
                refused(
                    name,
                    "premixing with energy_eqn_option = 'eps_grav' (the local-work form) is not built: premixing changes rho at fixed P against a start rho taken before it",
                )
            } else {
                Class::Honoured(
                    "MESA's premixing before each try's mixing: each convective boundary advances a cell at a time, shortest mixing time first, each new cell mixed into the zone at its start P_gas and T until the face inside the boundary stops convecting (evolve.f90:609-620, conv_premix.f90:82-182)"
                        .to_owned(),
                )
            }
        }
        "do_premix_heating" => {
            if heating {
                Class::Honoured(
                    "premixing's energy change at fixed P_gas and T is heat (eps_pre_mix, hydro_energy.f90:259-260); with the held start energy it stays in e - e_start"
                        .to_owned(),
                )
            } else {
                refused(name, "premixing without its heat is not built")
            }
        }
        "conv_premix_fix_pgas" => match flag(get(name)) {
            Some(true) => Class::Honoured(
                "mixed cells keep their P_gas and T (conv_premix.f90:414, 1311-1317)".to_owned(),
            ),
            _ => refused(name, "only the fixed-P_gas update is built (MESA's default)"),
        },
        "conv_premix_avoid_increase" => match flag(get(name)) {
            Some(false) => Class::Honoured("MESA's default: no fuel-increase check".to_owned()),
            _ => refused(name, "the fuel-increase check (conv_premix.f90:562-594) is not ported"),
        },
        "conv_premix_time_factor" => match real(get(name)) {
            Some(f) if f <= 0.0 => Class::Honoured(
                "MESA's default: no limit on a boundary's time (conv_premix.f90:330-334)".to_owned(),
            ),
            _ => refused(name, "the limit on a boundary's time (conv_premix.f90:330-370) is not ported"),
        },
        _ => match flag(get(name)) {
            Some(false) => Class::Inert("output control"),
            _ => refused(name, "premixing snapshots are not written"),
        },
    })
}

/// Phase separation on crystallisation (`do_phase_separation`,
/// `star/private/phase_separation.f90`) and the controls that act with
/// it, set in `cfg` at once, with the class of `name` (`#2225`); `None`
/// while it is off (the tables class the controls then).
fn phase_separation_controls(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    use spyres_next_star::phase_separation::{
        Diagram, PhaseSeparationSettings,
    };
    const NAMES: [&str; 5] = [
        "do_phase_separation",
        "phase_separation_option",
        "do_phase_separation_heating",
        "phase_separation_mixing_use_brunt",
        "phase_separation_no_diffusion",
    ];
    let get = |n: &str| v.get("controls", n, 1);
    if !NAMES.contains(&name) || flag(get("do_phase_separation")) != Some(true)
    {
        return None;
    }
    let option = text(get("phase_separation_option"));
    let diagram = match option.as_str() {
        "CO" => Diagram::Co,
        "ONe" => Diagram::ONe,
        _ => {
            return Some(refused(
                name,
                "MESA stops on a phase_separation_option other than 'CO' or 'ONe' (phase_separation.f90:43-49)",
            ))
        }
    };
    let heating = flag(get("do_phase_separation_heating"))?;
    let use_brunt = flag(get("phase_separation_mixing_use_brunt"))?;
    cfg.phase_separation = Some(PhaseSeparationSettings {
        diagram,
        heating,
        use_brunt,
        min_dq: real(get("min_dq"))?,
        // MESA applies the no-mixing rules whenever it runs
        // (`turb_info.f90:143-159`).
        mask_faces: true,
    });
    Some(match name {
        "do_phase_separation" => {
            if flag(get("do_conv_premix")) == Some(true) {
                refused(
                    name,
                    "phase separation after premixing needs the microphysics after premixing, which is not built",
                )
            } else if flag(get("calculate_brunt_b")) == Some(false) {
                refused(
                    name,
                    "MESA stops: each moved cell's update computes B (phase_separation.f90:206, 373-377)",
                )
            } else {
                Class::Honoured(
                    "MESA's phase separation on crystallisation after premixing and before the mixing (evolve.f90:622-630): each cell frozen since the last step takes the Blouin et al. (2021) enrichment, the cell above the released light species, and the liquid above is mixed outward until stable, at fixed P_gas and T with Skye's ion offsets off (phase_separation.f90:53-267); with the crystallised and phase-separation no-mixing rules of the mixing (turb_info.f90:143-159), formed on the state the operator leaves and held through the try where MESA re-reads phase and mu at each solver iteration (departure #2415); not built: the remesher's refusal to merge across the crystal boundary (is_crystal_boundary, mesh_plan.f90:794-795, 962-971)"
                        .to_owned(),
                )
            }
        }
        "phase_separation_option" => Class::Honoured(format!(
            "the '{option}' phase diagram (phase_separation.f90:269-331)"
        )),
        "do_phase_separation_heating" => Class::Honoured(if heating {
            "eps_phase_separation in the sources (hydro_energy.f90:261-262); against the held start energy and density, the source also gives back the operator's change of e and its work at the start pressure".to_owned()
        } else {
            "no eps_phase_separation; against the held start energy and density, the source gives back the operator's change of e and its work at the start pressure".to_owned()
        }),
        "phase_separation_mixing_use_brunt" => Class::Honoured(if use_brunt {
            "outward mixing until the face is Ledoux-stable with the unsmoothed B (phase_separation.f90:247-254)".to_owned()
        } else {
            "outward mixing until the mean molecular weight does not fall inward (phase_separation.f90:255-259)".to_owned()
        }),
        _ => match flag(get(name)) {
            Some(false) => Class::Honoured(
                "MESA's default: diffusion is not cut at the phase-separation mixing".to_owned(),
            ),
            _ => refused(
                name,
                "the diffusion region cut at the phase-separation mixing (element_diffusion.f90:211-219) is not built",
            ),
        },
    })
}

/// MESA's operator-split burn (`op_split_burn`, `#2205`): with it on, the
/// run burns the cells at or above `op_split_burn_min_T` alone before the
/// composition solve ([`spyres_next_star::opsplit`]); `None` with it off
/// (the other rules then apply).
fn op_split_controls(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    let get = |n: &str| v.get("controls", n, 1);
    if flag(get("op_split_burn")) != Some(true) {
        return None;
    }
    Some(match name {
        "op_split_burn" => {
            let (Some(min_t), Some(eps), Some(odescal), Some(steps)) = (
                real(get("op_split_burn_min_t")),
                real(get("op_split_burn_eps")),
                real(get("op_split_burn_odescal")),
                real(get("burn_steps_hard_limit")),
            ) else {
                return Some(refused(name, "an op_split_burn control has no value"));
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let max_steps = steps.max(1.0) as usize;
            cfg.op_split = Some(spyres_next_star::opsplit::OpSplitSettings {
                min_t,
                burn: spyres_next_net::split_burn::SplitBurnControls {
                    eps,
                    odescal,
                    max_steps,
                },
                neu: spyres_next_net::split_burn::NEU_LOSS_DEFAULT,
                mesa_fallback: true,
            });
            Class::Honoured(format!(
                "cells with T_start >= {min_t:e} K burn alone at their start rho and T over the step, before the composition solve, with no burn terms in that solve, eps_nuc = burn_avg_epsnuc without partials and the start energy after the burn (struct_burn_mix.f90:100-118, 954-1151; hydro_energy.f90:230-232); cooler cells keep the engine's composition solve before the structure, where MESA couples them in one Newton solve"
            ))
        }
        "op_split_burn_min_t" | "op_split_burn_eps" | "op_split_burn_odescal" => Class::Honoured(
            "the split burn's threshold and one-zone integrator controls (struct_burn_mix.f90:860, 1013-1014)".to_owned(),
        ),
        "op_split_burn_min_t_for_variable_t_solver" => match real(get(name)) {
            Some(t) if t >= 1e99 => Class::Honoured(
                "no cell takes the constant-density solver at 1d99 (struct_burn_mix.f90:825, 1053)".to_owned(),
            ),
            _ => refused(
                name,
                "the constant-density one-zone burn (struct_burn_mix.f90:1053-1077) is not ported; only values >= 1d99 are taken",
            ),
        },
        "op_split_burn_eps_nuc_infall_limit" => match real(get(name)) {
            Some(t) if t >= 1e99 => Class::Honoured(
                "no infall skips the burn at 1d99 (struct_burn_mix.f90:875)"
                    .to_owned(),
            ),
            _ => refused(
                name,
                "skipping the split burn on infall (struct_burn_mix.f90:875) is not ported; only values >= 1d99 are taken",
            ),
        },
        _ => return None,
    })
}

/// MESA's `make_gradr_sticky_in_solver_iters` and its temperature switch
/// (`turb_info.f90:48-62, 213-224`), honoured by the engine's latch
/// (`spyres_next_star::sticky`, `#2222`); `None` for other controls.
fn gradr_sticky_controls(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    const SWITCH: &str = "make_gradr_sticky_in_solver_iters";
    const MIN_LOG_T: &str = "min_logt_for_make_gradr_sticky_in_solver_iters";
    if name != SWITCH && name != MIN_LOG_T {
        return None;
    }
    let get = |n: &str| v.get("controls", n, 1);
    let (Some(on), Some(min_log_t)) = (flag(get(SWITCH)), real(get(MIN_LOG_T)))
    else {
        return Some(refused(
            name,
            "the latch's switch or threshold has no value",
        ));
    };
    cfg.gradr_sticky = (on, min_log_t);
    Some(Class::Honoured(format!(
        "{}: a face found with no_mixing in a Newton evaluation after the fourth correction (MESA's solver_iter > 3, the engine's evaluation 5 on) stays radiative, gradT = gradr, for the rest of the solve; on when the switch is or when the threshold is below 1d20 and the hottest start cell reaches it (turb_info.f90:48-62, 213-224, 291-330); cleared at each structure solve (hydro_vars.f90:567-570)",
        if on || min_log_t < 1e20 { "on" } else { "off" }
    )))
}

/// MESA's controls of the excess reduction, `okay_to_reduce_gradT_excess`
/// and the `gradT_excess_*` set
/// ([`spyres_next_star::gradt_excess`]), in the order of the fields.
const GRADT_EXCESS: &[&str] = &[
    "gradt_excess_f1",
    "gradt_excess_f2",
    "gradt_excess_age_fraction",
    "gradt_excess_max_change",
    "gradt_excess_lambda1",
    "gradt_excess_beta1",
    "gradt_excess_lambda2",
    "gradt_excess_beta2",
    "gradt_excess_dlambda",
    "gradt_excess_dbeta",
    "gradt_excess_max_center_h1",
    "gradt_excess_min_center_he4",
    "gradt_excess_max_logt",
];

/// The two optical-depth limits of the reduction; only MESA's default
/// `-99`, where they cannot act, is accepted.
const GRADT_EXCESS_TAU: &[&str] = &[
    "gradt_excess_min_log_tau_full_on",
    "gradt_excess_max_log_tau_full_off",
];

fn int_val(v: Option<ControlValue>) -> Option<i64> {
    match v {
        Some(ControlValue::Integer(i)) => Some(i),
        _ => None,
    }
}

fn implicit_mdot_controls(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    let is_redo_key = matches!(
        name,
        "max_mdot_redo_cnt"
            | "min_years_dt_for_redo_mdot"
            | "mdot_revise_factor"
            | "implicit_mdot_boost"
            | "max_tries_for_implicit_wind"
            | "iwind_tolerance"
            | "iwind_lambda"
    );
    if !is_redo_key {
        return None;
    }
    let max_cnt = match int_val(v.get("controls", "max_mdot_redo_cnt", 1)) {
        Some(n) => n,
        None if name == "max_mdot_redo_cnt" => {
            return Some(refused(name, "max_mdot_redo_cnt must be an integer"));
        }
        None => 0,
    };
    if max_cnt <= 0 {
        return Some(Class::AtDefault(
            at_default_reason(name).unwrap_or(
                "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 (evolve.f90:794)",
            ),
        ));
    }
    let m = &mut cfg.implicit_mdot;
    match name {
        "max_mdot_redo_cnt" => {
            let Ok(cnt) = i32::try_from(max_cnt) else {
                return Some(refused(
                    name,
                    "max_mdot_redo_cnt must fit in i32",
                ));
            };
            m.max_mdot_redo_cnt = cnt;
            Some(Class::Honoured(format!(
                "implicit wind / critical-rotation mdot redo loop (max {cnt} redos, evolve.f90:748-1055)"
            )))
        }
        "min_years_dt_for_redo_mdot" => {
            match real(v.get("controls", name, 1)) {
                Some(x) if x.is_finite() && x >= 0.0 => {
                    m.min_years_dt_for_redo_mdot = x;
                    Some(Class::Honoured(format!(
                    "skip critical-rotation mdot redo when dt/yr < {x:e} (evolve.f90:896)"
                )))
                }
                _ => Some(refused(name, "must be finite and >= 0")),
            }
        }
        "mdot_revise_factor" => match real(v.get("controls", name, 1)) {
            Some(x) if x.is_finite() && x > 1.0 => {
                m.mdot_revise_factor = x;
                Some(Class::Honoured(format!(
                    "mdot revision factor {x:e} (evolve.f90:917, 1025)"
                )))
            }
            _ => Some(refused(name, "must be finite and > 1")),
        },
        "implicit_mdot_boost" => match real(v.get("controls", name, 1)) {
            Some(x) if x.is_finite() && x >= 0.0 => {
                m.implicit_mdot_boost = x;
                Some(Class::Honoured(format!(
                    "implicit mdot additive boost factor {x:e} (evolve.f90:1020)"
                )))
            }
            _ => Some(refused(name, "must be finite and >= 0")),
        },
        "max_tries_for_implicit_wind" => {
            match int_val(v.get("controls", name, 1)) {
                Some(n) if n >= 0 => match i32::try_from(n) {
                    Ok(cnt) => {
                        m.max_tries_for_implicit_wind = cnt;
                        Some(Class::Honoured(format!(
                            "implicit wind relaxation tries cap {cnt} (evolve.f90:781, 798)"
                        )))
                    }
                    Err(_) => Some(refused(name, "must fit in i32")),
                },
                _ => Some(refused(name, "must be an integer >= 0")),
            }
        }
        "iwind_tolerance" => match real(v.get("controls", name, 1)) {
            Some(x) if x.is_finite() && x >= 0.0 => {
                m.iwind_tolerance = x;
                Some(Class::Honoured(format!(
                    "implicit wind relative tolerance {x:e} (evolve.f90:782, 808)"
                )))
            }
            _ => Some(refused(name, "must be finite and >= 0")),
        },
        "iwind_lambda" => match real(v.get("controls", name, 1)) {
            Some(x) if x.is_finite() && (0.0..=1.0).contains(&x) => {
                m.iwind_lambda = x;
                Some(Class::Honoured(format!(
                    "implicit wind relaxation factor {x:e} (evolve.f90:783, 811)"
                )))
            }
            _ => Some(refused(name, "must be finite in [0, 1]")),
        },
        _ => None,
    }
}

/// `okay_to_reduce_gradT_excess` and its controls: with the switch on,
/// the controls reach the engine's reduction (`turb_info.f90:358-517`,
/// `#2225`); `None` with it off, for the other rules.
fn gradt_excess_controls(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    const SWITCH: &str = "okay_to_reduce_gradt_excess";
    if name != SWITCH
        && !GRADT_EXCESS.contains(&name)
        && !GRADT_EXCESS_TAU.contains(&name)
    {
        return None;
    }
    let get = |n: &str| v.get("controls", n, 1);
    match flag(get(SWITCH)) {
        Some(true) => {}
        Some(false) if name == SWITCH => {
            return Some(Class::Honoured(
                "off: alpha is 0 and no face is reduced (turb_info.f90:422-425)"
                    .to_owned(),
            ));
        }
        _ => return None,
    }
    let mut x = [0.0; 13];
    for (slot, n) in x.iter_mut().zip(GRADT_EXCESS) {
        let Some(value) = real(get(n)) else {
            return Some(refused(name, &format!("{n} has no value")));
        };
        *slot = value;
    }
    for n in GRADT_EXCESS_TAU {
        #[allow(clippy::float_cmp)]
        if real(get(n)) != Some(-99.0) {
            return Some(refused(
                name,
                &format!(
                    "{n} away from -99 needs the optical depth of each cell, \
                     which the engine's reduction does not form \
                     (turb_info.f90:372-377)"
                ),
            ));
        }
    }
    let [f1, f2, age_fraction, max_change, lambda1, beta1, lambda2, beta2, dlambda, dbeta, max_center_h1, min_center_he4, max_log_t] =
        x;
    cfg.gradt_excess =
        Some(spyres_next_star::gradt_excess::GradTExcessControls {
            f1,
            f2,
            age_fraction,
            max_change,
            lambda1,
            beta1,
            lambda2,
            beta2,
            dlambda,
            dbeta,
            max_center_h1,
            min_center_he4,
            max_log_t,
        });
    Some(Class::Honoured(format!(
        "the superadiabatic excess above f1 = {f1} is cut to alfa times itself, alfa = f2 + (1 - f2)(1 - alpha) with f2 = {f2}, in cells with log T <= {max_log_t}; alpha from the start model's min Pgas/P and max Lrad/Ledd ({}), held over each try (turb_info.f90:358-517); departures from MESA (#2225): the factor on beta takes the central h1 by name, not the network's first species, and the reduced gradient is formed as grad_ad + alfa (gradT - grad_ad), which can differ from MESA's alfa gradT + (1 - alfa) grad_ad in the last bit",
        if lambda1 < 0.0 {
            "lambda1 < 0: full boost always, unsmoothed".to_owned()
        } else {
            format!("smoothed with age fraction {age_fraction}")
        }
    )))
}

/// Controls set away from MESA's default that act only inside MESA's own
/// Newton iteration or behind a switch that is off (`#2225`); `None` for
/// the others.
fn solver_and_switch_controls(name: &str, v: &dyn Values) -> Option<Class> {
    let get = |n: &str| v.get("controls", n, 1);
    Some(match name {
        "convergence_ignore_equl_residuals" => Class::Shortcut(format!(
            "{NEWTON_STOP_TEXT}; MESA here leaves the temperature-gradient equation out of its residual norms (solver_support.f90:217)"
        )),
        "scale_max_correction" | "ignore_species_in_max_correction" => {
            Class::Shortcut(format!(
                "{NEWTON_ITERATION_TEXT}; MESA here caps or measures its largest correction (star_solver.f90:398-411, solver_support.f90:443-488)"
            ))
        }
        "warning_limit_for_max_residual" => {
            Class::Inert("prints a warning only (star_solver.f90:615-617)")
        }
        // With op_split_burn on, `op_split_controls` classes it.
        "op_split_burn_min_t" => {
            Class::Inert("acts only with op_split_burn (evolve.f90:1221-1225)")
        }
        n if n.starts_with("gradt_excess_")
            && flag(get("okay_to_reduce_gradt_excess")) != Some(true) =>
        {
            Class::Inert(
                "acts only with okay_to_reduce_gradT_excess, off: gradT_excess_alpha is then 0 and no cell is boosted (turb_info.f90:369, 422-425)",
            )
        }
        _ => return None,
    })
}

/// What the opacity's fast route serves, for the run record (`#2225`).
const KAP_ROUTES: &str = "the fast route serves Type 1 points above the low-T blend; low T, the blends, Type 2 and Compton points take the frozen kap_get";

/// Accepts a table prefix only as MESA spells one of its own sets
/// (`kap_ctrls_io.f90:274-284` and the matching loops): any other string
/// is a user table set, which the engine does not read.
fn kap_prefix<T>(
    name: &str,
    value: &str,
    parse: fn(&str) -> Result<T, KapError>,
    spell: fn(&T) -> &'static str,
) -> Result<T, Class> {
    match parse(value) {
        Ok(o) if spell(&o) == value => Ok(o),
        _ => Err(refused(
            name,
            "not one of MESA's own table sets: a user table set (kap_ctrls_io.f90:274-284), which the engine does not read",
        )),
    }
}

/// The `&kap` controls passed to the opacity (`#2225`); `None` for the
/// others and for these at MESA's default (the caller then records the
/// frozen default).
fn classify_kap(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    let get = |n: &str| v.get("kap", n, 1);
    let type2 = flag(get("use_type2_opacities")) != Some(false);
    if name == "zbase" {
        let z = real(get(name)).unwrap_or(-1.0);
        // With `use_simple_es_for_kap` star never calls the opacity
        // module (kap_support.f90:302-307), so Zbase is not read.
        let simple_es =
            flag(v.get("controls", "use_simple_es_for_kap", 1)) == Some(true);
        if z < 0.0 && type2 && !simple_es {
            return Some(refused(
                name,
                "Zbase unset with Type 2 opacities on: MESA stops at the first high-T opacity (kap_eval.f90:520-526)",
            ));
        }
        cfg.zbase = z;
        return Some(Class::Honoured(if z < 0.0 {
            "Zbase unset; with Type 2 off or use_simple_es_for_kap the opacity does not read it"
                .to_owned()
        } else {
            format!("Zbase {z} of the opacities")
        }));
    }
    if v.at_default("kap", name, 1) {
        return None;
    }
    let value = text(get(name));
    let class = match name {
        "kap_file_prefix" => kap_prefix(
            name,
            &value,
            spyres_next_micro::KapOption::from_prefix,
            |o| o.prefix(),
        )
        .map(|o| cfg.kap.kap_option = o),
        "kap_co_prefix" => kap_prefix(
            name,
            &value,
            spyres_next_micro::KapCoOption::from_prefix,
            |o| o.prefix(),
        )
        .map(|o| cfg.kap.kap_co_option = o),
        "kap_lowt_prefix" => kap_prefix(
            name,
            &value,
            spyres_next_micro::KapLowTOption::from_prefix,
            |o| o.prefix(),
        )
        .map(|o| cfg.kap.kap_low_t_option = o),
        "aesopus_filename" => {
            if text(get("kap_lowt_prefix")) != "AESOPUS" {
                return Some(Class::Inert(
                    "read only with kap_lowT_prefix = 'AESOPUS' (load_kap.f90:119-125)",
                ));
            }
            cfg.kap.aesopus_filename = value;
            Ok(())
        }
        "kap_blend_logt_lower_bdy" | "kap_blend_logt_upper_bdy" => {
            let x = real(get(name))?;
            if name.ends_with("lower_bdy") {
                cfg.kap.kap_blend_log_t_lower_bdy = x;
            } else {
                cfg.kap.kap_blend_log_t_upper_bdy = x;
            }
            Ok(())
        }
        "use_type2_opacities" => {
            cfg.kap.use_type2_opacities = type2;
            Ok(())
        }
        "use_zbase_for_type1" => {
            cfg.kap.use_zbase_for_type1 = flag(get(name))?;
            Ok(())
        }
        "user_num_kap_xs"
        | "user_kap_xs"
        | "user_num_kap_zs"
        | "user_kap_zs"
        | "user_num_kap_xs_for_this_z" => {
            let prefix = text(get("kap_file_prefix"));
            let builtin = prefix.is_empty()
                || spyres_next_micro::KapOption::from_prefix(&prefix)
                    .is_ok_and(|o| o.prefix() == prefix);
            if builtin {
                return Some(Class::Inert(
                    "read only for a custom (non-built-in) kap_file_prefix \
                     (kap_ctrls_io.f90:273-308)",
                ));
            }
            return None;
        }
        _ => return None,
    };
    Some(match class {
        Ok(()) => Class::Honoured(format!("opacity {name}; {KAP_ROUTES}")),
        Err(c) => c,
    })
}

/// `&star_job pre_ms_*` controls mapped by `intake::start::parse_pre_ms_start_request`
/// into `init_prems::PreMsSpec` (`#2489`: explicit list instead of `starts_with("pre_ms_")`).
pub const PRE_MS_MAPPED_KEYS: &[&str] = &[
    "pre_ms_t_c",
    "pre_ms_guess_rho_c",
    "pre_ms_d_log10_p",
    "pre_ms_logt_surf_limit",
    "pre_ms_logp_surf_limit",
    "pre_ms_relax_num_steps",
    "pre_ms_relax_to_start_radiative_core",
];

/// `&star_job pre_ms_*` radiative-core relaxation thresholds (`init.f90:1102`,
/// `relax.f90:3442-3523`) that `PreMsRelax::mesa` currently holds at MESA's
/// defaults (`#2489`): inert when pre-MS radiative-core relaxation is off,
/// borrowed at MESA default, and refused when customized while active.
pub const PRE_MS_RADIATIVE_CORE_THRESHOLDS: &[&str] = &[
    "pre_ms_min_steps_before_check_radiative_core",
    "pre_ms_check_radiative_core_start",
    "pre_ms_check_radiative_core_stop",
    "pre_ms_check_radiative_core_lnuc_div_l_limit",
    "pre_ms_check_radiative_core_min_mass",
];

/// Include directives accepted as inert in `&eos` and `&kap`
/// (`#2489`: exact names, never a broad `extra_` prefix).
pub const EOS_KAP_INCLUDE_KEYS: &[(&str, &str)] = &[
    ("eos", "read_extra_eos_inlist"),
    ("eos", "extra_eos_inlist_name"),
    ("kap", "read_extra_kap_inlist"),
    ("kap", "extra_kap_inlist_name"),
];

/// Output, terminal and diagnostic controls of `&controls` and `&star_job`,
/// by prefix or exact name: they change what is written, not the run.
///
/// `#2489`: uses exact `extra_*` include/terminal names rather than a broad
/// `"extra_"` prefix so physics keys (`extra_power_source`,
/// `extra_mass_retained_by_remove_H_env`) cannot be silently swallowed.
pub const INERT_PREFIXES: &[&str] = &[
    "history_",
    "profile_",
    "photo_",
    "terminal_",
    "write_",
    "trace_history_",
    "num_trace_history_values",
    "log_directory",
    "star_history",
    "max_num_profile_models",
    "do_history_file",
    "report_",
    "show_",
    "save_",
    "pgstar",
    "first_model_for_timing",
    "filename_for_profile_when_terminate",
    "warn_when_",
    "echo_",
    "pause_",
    "read_extra_",
    "extra_star_job_inlist_name",
    "extra_controls_inlist_name",
    "extra_kap_inlist_name",
    "extra_eos_inlist_name",
    "extra_pgstar_inlist_name",
    "extra_binary_job_inlist_name",
    "extra_binary_controls_inlist_name",
    "extra_terminal_output_file",
];

/// `&star_job` controls that act only when the start model is built or
/// loaded, before the capture the run starts from.
pub(crate) const START_ONLY: &[&str] = &[
    "load_saved_model",
    "load_model_filename",
    "set_initial_model_number",
    "initial_model_number",
    "set_initial_age",
    "initial_age",
    "set_initial_cumulative_energy_error",
    "new_cumulative_energy_error",
    "set_initial_number_retries",
    "initial_number_retries",
    "create_pre_main_sequence_model",
    "set_initial_dt",
    "limit_initial_dt",
    "years_for_initial_dt",
    "seconds_for_initial_dt",
    "relax_mass",
    "relax_initial_mass",
    "relax_initial_mass_to_remove_h_env",
    "extra_mass_retained_by_remove_h_env",
    "new_mass",
    "lg_max_abs_mdot",
    // `relax_initial_mass_scale` / `relax_mass_scale` with its step and time
    // scale (`run_star_support.f90:2480-2487`, `relax.f90:2195-2336`).
    "relax_initial_mass_scale",
    "relax_mass_scale",
    "dlgm_per_step",
    "change_mass_years_for_dt",
    // `relax_Z` / `relax_initial_Z` and `relax_Y` / `relax_initial_Y`
    // (`run_star_support.f90:2386-2418`, `relax.f90:3536-3875`).
    "relax_z",
    "relax_initial_z",
    "relax_z_minq",
    "relax_z_maxq",
    "relax_y",
    "relax_initial_y",
    "relax_y_minq",
    "relax_y_maxq",
    "new_y",
    // `relax_initial_to_xaccrete` over `num_steps_to_relax_composition`
    // models (`run_star_support.f90:2241-2244`, `relax.f90:550-684`).
    "relax_initial_to_xaccrete",
    "num_steps_to_relax_composition",
    // `relax_initial_composition`, `relax_initial_angular_momentum`, and
    // `relax_initial_entropy` (`run_star_support.f90:2236-2259`,
    // `relax.f90:316-545, 694-945, 947-1238`).
    "relax_initial_composition",
    "relax_composition_filename",
    "timescale_for_relax_composition",
    "relax_initial_angular_momentum",
    "relax_angular_momentum_filename",
    "timescale_for_relax_angular_momentum",
    "max_dt_for_relax_angular_momentum",
    "num_timescales_for_relax_angular_momentum",
    "max_steps_to_relax_angular_momentum",
    "relax_angular_momentum_constant_omega_center",
    "relax_initial_entropy",
    "relax_entropy_filename",
    "timescale_for_relax_entropy",
    "max_dt_for_relax_entropy",
    "num_timescales_for_relax_entropy",
    "max_steps_to_relax_entropy",
    // Read only when a start model's composition is built: the pre-main-
    // sequence and initial models and set_uniform_initial_composition
    // (run_star_support.f90:1665, 1694, 2232).
    "dump_missing_metals_into_heaviest",
];

/// MESA's mass-fraction limits (`xa_limits.rs`), applied at their defaults.
const XA_LIMITS: &[&str] = &[
    "min_xa_hard_limit",
    "min_xa_hard_limit_for_hight",
    "logt_max_for_min_xa_hard_limit",
    "logt_min_for_min_xa_hard_limit_for_hight",
    "sum_xa_hard_limit",
    "sum_xa_hard_limit_for_hight",
    "logt_max_for_sum_xa_hard_limit",
    "logt_min_for_sum_xa_hard_limit_for_hight",
    "corr_coeff_limit",
    "xa_clip_limit",
];

/// Stop conditions MESA checks that the run does not (`#2225`, P11), and
/// that the history row cannot test: refused when set.
const STOPS_NOT_IMPLEMENTED: &[&str] = &[
    "center_degeneracy_limit",
    "xa_surface_lower_limit",
    "xa_surface_upper_limit",
    "xa_average_lower_limit",
    "xa_average_upper_limit",
    "fe_core_mass_limit",
];

/// Stops of the engine's table (`spyres_next_star::stops::KINDS`) read
/// by the rules below rather than as a plain limit.
const STOPS_OWN_RULE: &[&str] = &[
    "max_abs_rel_run_e_err",
    "max_model_number",
    "log_l_upper_limit",
    "stop_near_zams",
    "stop_at_phase_tp_agb",
    "stop_at_phase_c_burn",
    "stop_at_phase_ne_burn",
    "stop_at_phase_o_burn",
    "xa_central_lower_limit",
    "xa_central_upper_limit",
    "star_species_mass_min_limit",
    "star_species_mass_max_limit",
];

/// Whether `name` is one of MESA's stop conditions, run by the engine or
/// refused by name (the scoreboard's grouping).
pub(crate) fn is_stop_control(name: &str) -> bool {
    STOPS_NOT_IMPLEMENTED.contains(&name)
        || STOPS_OWN_RULE.contains(&name)
        || table_stop(name)
}

/// A stop of the engine's table with a plain limit.
fn table_stop(name: &str) -> bool {
    !STOPS_OWN_RULE.contains(&name)
        && spyres_next_star::stops::KINDS
            .iter()
            .any(|k| k.control == name)
}

/// The line of a stop's test in MESA's `do_check_limits`.
fn stop_line(name: &str) -> u32 {
    spyres_next_star::stops::KINDS
        .iter()
        .find(|k| k.control == name)
        .map_or(0, |k| k.line)
}

/// Adds the stop `name` at `limit` to the run's table.
fn table_push(cfg: &mut StarConfig, name: &str, limit: f64) -> Class {
    match cfg.stops.push(name, limit) {
        Ok(true) => Class::Honoured(format!(
            "stop condition (do_one_utils.f90:{})",
            stop_line(name)
        )),
        Ok(false) => Class::Honoured("off at this value".to_owned()),
        Err(e) => refused(name, &e.0),
    }
}

/// The central mass-fraction limits `xa_central_<lower|upper>_limit` with
/// their species: each element the case names is added to the run's
/// table, placed by the network at the run's start.
fn central_limits(v: &dyn Values, cfg: &mut StarConfig, lower: bool) -> Class {
    let (sp, lim) = if lower {
        ("xa_central_lower_limit_species", "xa_central_lower_limit")
    } else {
        ("xa_central_upper_limit_species", "xa_central_upper_limit")
    };
    let group = "controls";
    let mut elems = v.set_elements(group, sp);
    elems.extend(v.set_elements(group, lim));
    elems.sort_unstable();
    elems.dedup();
    let mut named = Vec::new();
    for j in elems {
        let species = text(v.get(group, sp, j));
        let Some(limit) = real(v.get(group, lim, j)) else {
            continue;
        };
        if species.is_empty() {
            continue;
        }
        cfg.stops.push_central_named(lower, j, &species, limit);
        named.push(format!("{species} {limit:e}"));
    }
    if named.is_empty() {
        Class::Honoured("off".to_owned())
    } else {
        Class::Honoured(format!(
            "stop on center_avg_x of {} (do_one_utils.f90:{}); a species \
             outside the network is skipped, as MESA skips it",
            named.join(", "),
            stop_line(lim)
        ))
    }
}

/// `star_species_mass_<min|max>_limit` with its `_iso` species: added to
/// the run's table when the case sets either, placed by the network at the
/// run's start (a species outside it has mass -1, as MESA's
/// `get_species_mass`, `do_one_utils.f90:1450-1462`).
fn species_mass_limit(
    v: &dyn Values,
    cfg: &mut StarConfig,
    min: bool,
) -> Class {
    let lim = if min {
        "star_species_mass_min_limit"
    } else {
        "star_species_mass_max_limit"
    };
    let iso = format!("{lim}_iso");
    let species = text(v.get("controls", &iso, 1));
    let Some(limit) = real(v.get("controls", lim, 1)) else {
        return refused(lim, "a number");
    };
    // At the defaults (no species, limit 0) the mass is -1 and neither
    // test can hold.
    #[allow(clippy::float_cmp)]
    if species.is_empty() && limit == 0.0 {
        return Class::Honoured("off".to_owned());
    }
    cfg.stops.push_species_mass_named(min, &species, limit);
    Class::Honoured(format!(
        "stop when the star's {species} mass is {} {limit:e} Msun \
         (do_one_utils.f90:{})",
        if min { "at most" } else { "at least" },
        stop_line(lim)
    ))
}

/// MESA's burning-gradient factors of the mesh (`mesh_dlog_<cat>_dlogP_extra`,
/// `adjust_mesh_support.f90:125-148`), one per category.
const BURN_FACTORS: &[&str] = &[
    "mesh_dlog_pp_dlogp_extra",
    "mesh_dlog_cno_dlogp_extra",
    "mesh_dlog_3alf_dlogp_extra",
    "mesh_dlog_burn_c_dlogp_extra",
    "mesh_dlog_burn_n_dlogp_extra",
    "mesh_dlog_burn_o_dlogp_extra",
    "mesh_dlog_burn_ne_dlogp_extra",
    "mesh_dlog_burn_na_dlogp_extra",
    "mesh_dlog_burn_mg_dlogp_extra",
    "mesh_dlog_burn_si_dlogp_extra",
    "mesh_dlog_burn_s_dlogp_extra",
    "mesh_dlog_burn_ar_dlogp_extra",
    "mesh_dlog_burn_ca_dlogp_extra",
    "mesh_dlog_burn_ti_dlogp_extra",
    "mesh_dlog_burn_cr_dlogp_extra",
    "mesh_dlog_burn_fe_dlogp_extra",
    "mesh_dlog_cc_dlogp_extra",
    "mesh_dlog_co_dlogp_extra",
    "mesh_dlog_oo_dlogp_extra",
    "mesh_dlog_pnhe4_dlogp_extra",
    "mesh_dlog_photo_dlogp_extra",
    "mesh_dlog_other_dlogp_extra",
];

/// The controls MESA's burning-gradient factors share (thresholds and the
/// smoothing of the factors).
const BURN_SHARED: &[&str] = &[
    "mesh_dlog_eps_min_for_extra",
    "mesh_dlog_eps_dlogp_full_on",
    "mesh_dlog_eps_dlogp_full_off",
    "mesh_delta_coeff_factor_smooth_iters",
];

/// The category of each of [`BURN_FACTORS`] (0-based, MESA's
/// `chem_def.f90:414-446`: `pnhe4` 19, `photo` 20, `other` 23).
const BURN_CATEGORY: [usize; 22] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    23,
];

/// MESA's burning-gradient factors of the mesh from all their controls at
/// once ([`spyres_next_star::remesh::BurnFactors`]), with the class of
/// `name`.
fn mesh_burn(name: &str, values: &dyn Values, cfg: &mut StarConfig) -> Class {
    let get = |n: &str| real(values.get("controls", n, 1));
    let read = || -> Option<spyres_next_star::remesh::BurnFactors> {
        let mut b = spyres_next_star::remesh::BurnFactors {
            extra: [0.0; 24],
            eps_min_log10: get("mesh_dlog_eps_min_for_extra")?,
            full_on: get("mesh_dlog_eps_dlogp_full_on")?,
            full_off: get("mesh_dlog_eps_dlogp_full_off")?,
            smooth_iters: {
                let i = get("mesh_delta_coeff_factor_smooth_iters")?;
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let n = i.max(0.0) as usize;
                n
            },
        };
        for (n, &cat) in BURN_FACTORS.iter().zip(&BURN_CATEGORY) {
            b.extra[cat] = get(n)?;
        }
        Some(b)
    };
    let Some(b) = read() else {
        return refused(
            name,
            "a burning-gradient mesh control has no real value",
        );
    };
    cfg.mesh_burn = Some(b);
    Class::Honoured(if BURN_FACTORS.contains(&name) {
        let f = get(name).unwrap_or(f64::NAN);
        if f > 0.0 && f < 1.0 {
            format!("MESA's burning-gradient factor {f}")
        } else {
            "factor outside (0, 1): no reduction".to_owned()
        }
    } else {
        "MESA's burning-gradient factors".to_owned()
    })
}

/// Controls the engine does not read that are inactive at MESA's default
/// for a stated reason, by prefix. A control at its default that no
/// prefix covers is *not looked at yet*.
const AT_DEFAULT_REASONS: &[(&str, &str)] = &[
    ("use_other_", "a user hook, off at its default"),
    ("x_ctrl", "read only by run_star_extras"),
    ("x_integer_ctrl", "read only by run_star_extras"),
    ("x_logical_ctrl", "read only by run_star_extras"),
    ("x_character_ctrl", "read only by run_star_extras"),
    // Mesh functions of weight 0 are not built (mesh_functions.f90:71-84).
    ("e_function_weight", "mesh function off at weight 0 (mesh_functions.f90:72)"),
    ("e_function_param", "parameter of a mesh function of weight 0 (mesh_functions.f90:193)"),
    ("gam_function_weight", "mesh function off at weight 0 (mesh_functions.f90:83)"),
    ("gam_function_param1", "parameter of a mesh function of weight 0 (mesh_functions.f90:253)"),
    ("gam_function_param2", "parameter of a mesh function of weight 0 (mesh_functions.f90:253)"),
    ("gradt_function_weight", "mesh function off at weight 0 (mesh_functions.f90:80)"),
    ("log_kap_function_weight", "mesh function off at weight 0 (mesh_functions.f90:82)"),
    ("log_tau_function_weight", "mesh function off at weight 0 (mesh_functions.f90:81)"),
    ("m_function_weight", "mesh function off at weight 0 (mesh_functions.f90:79)"),
    ("m_function_param", "parameter of a mesh function of weight 0 (mesh_functions.f90:233)"),
    ("omega_function_weight", "mesh function off at weight 0 (mesh_functions.f90:84)"),
    ("r_function_weight", "mesh function off at weight 0 (mesh_functions.f90:76)"),
    ("r_function_param", "parameter of a mesh function of weight 0 (mesh_functions.f90:215)"),
    ("r_function2_weight", "mesh function off at weight 0 (mesh_functions.f90:77)"),
    ("r_function2_param1", "parameter of a mesh function of weight 0 (mesh_functions.f90:221)"),
    ("r_function2_param2", "parameter of a mesh function of weight 0 (mesh_functions.f90:221)"),
    ("r_function3_weight", "mesh function off at weight 0 (mesh_functions.f90:78)"),
    ("t_function2_weight", "mesh function off at weight 0 (mesh_functions.f90:75)"),
    ("t_function2_param", "parameter of a mesh function of weight 0 (mesh_functions.f90:209)"),
    ("convective_bdy_weight", "mesh function off at weight 0 (mesh_functions.f90:71)"),
    ("convective_bdy_dq_limit", "parameter of a mesh function of weight 0 (mesh_functions.f90:171)"),
    ("convective_bdy_min_dt_yrs", "parameter of a mesh function of weight 0 (mesh_functions.f90:171)"),
    // Off at the default value by MESA's own test.
    ("xa_mesh_delta_coeff", "a factor of 1 is skipped (adjust_mesh.f90:172)"),
    ("mesh_pgas_div_p_exponent", "acts only when nonzero (adjust_mesh_support.f90:98)"),
    ("mesh_min_dr_div_cs", "acts only when positive (mesh_plan.f90:501, adjust_mesh.f90:234)"),
    ("merge_if_dr_div_cs_too_small", "needs mesh_min_dr_div_cs > 0, off at its default -1 (mesh_plan.f90:840-846)"),
    ("mesh_min_dr_div_drstar", "acts only when positive (mesh_plan.f90:506, 618)"),
    ("merge_if_dr_div_drstar_too_small", "needs mesh_min_dr_div_dRstar > 0, off at its default -1 (mesh_plan.f90:618)"),
    ("remesh_dt_limit", "acts only for dt below it, off at -1 (adjust_mesh.f90:99)"),
    ("opacity_min", "acts only when positive (micro.f90:648)"),
    ("opacity_max", "acts only when positive (micro.f90:642)"),
    ("min_logt_for_opacity_factor_off", "acts only when positive (micro.f90:623)"),
    ("min_logt_for_opacity_factor_on", "acts only with min_logT_for_opacity_factor_off > 0 (micro.f90:623-634)"),
    ("max_logt_for_opacity_factor_off", "acts only with min_logT_for_opacity_factor_off > 0 (micro.f90:623-630)"),
    ("max_logt_for_opacity_factor_on", "acts only with min_logT_for_opacity_factor_off > 0 (micro.f90:623-630)"),
    ("mlt_gradt_fraction", "acts only between 0 and 1 (turb_info.f90:237)"),
    ("smooth_outer_xa_big", "acts only with both smooth_outer_xa values positive (adjust_mass.f90:480)"),
    ("smooth_outer_xa_small", "acts only with both smooth_outer_xa values positive (adjust_mass.f90:480)"),
    // Bounds no finite state reaches.
    ("max_abs_eps_nuc", "clips |eps_nuc| above 1e99 erg/g/s (net.f90:311)"),
    ("max_conv_vel_div_csound", "caps the convective velocity at 1e99 times the sound speed (turb_support.f90:273)"),
    ("max_logt_for_mlt", "MLT is skipped above log T 99 (hydro_temperature.f90:83)"),
    // The Jacobian's composition partials: composition is not an unknown
    // of the structure solve.
    ("fix_d_eos_dxa_partials", "Jacobian partials in composition only (hydro_eqns.f90:131); composition is not an unknown of the structure solve"),
    // evolve.f90: physics and step rules off at their defaults.
    ("do_phase_separation", "off at its default (evolve.f90:622)"),
    ("do_conv_premix", "off at its default (evolve.f90:609)"),
    ("premix_omega", "acts only with rotation (evolve.f90:648, struct_burn_mix.f90:235-243)"),
    ("use_split_merge_amr", "off at its default (evolve.f90:1975)"),
    ("op_split_burn_min_t", "acts only with op_split_burn (evolve.f90:1221-1225)"),
    ("max_timestep_hi_t_limit", "acts only when positive (evolve.f90:705)"),
    ("hi_t_max_years_for_timestep", "acts only with max_timestep_hi_T_limit > 0 (evolve.f90:705-709)"),
    ("force_timestep_min", "with force_timestep_min_years also 0, no step is below it (evolve.f90:1917-1919)"),
    ("force_timestep_min_years", "with force_timestep_min also 0, no step is below it (evolve.f90:1917-1919)"),
    ("force_timestep_min_factor", "acts only with a positive forced minimum step (evolve.f90:1920-1921)"),
    ("force_timestep_years", "acts only when positive (evolve.f90:1926-1928)"),
    ("max_age_in_days", "acts only when positive (evolve.f90:1834, 2083-2085)"),
    ("max_age_in_seconds", "acts only when positive (evolve.f90:1835, 2086-2088)"),
    ("num_adjusted_dt_steps_before_max_age", "acts only when positive (evolve.f90:2089)"),
    ("dt_years_for_steps_before_max_age", "acts only with num_adjusted_dt_steps_before_max_age > 0 (evolve.f90:2089-2114)"),
    ("reduction_factor_for_max_timestep", "acts only with num_adjusted_dt_steps_before_max_age > 0 (evolve.f90:2089-2119)"),
    ("extra_power_source", "uniform extra heating; acts only when nonzero (evolve.f90:1646)"),
    ("inject_uniform_extra_heat", "acts only when nonzero (evolve.f90:1656)"),
    ("min_q_for_uniform_extra_heat", "acts only with inject_uniform_extra_heat nonzero (evolve.f90:1656-1658)"),
    ("max_q_for_uniform_extra_heat", "acts only with inject_uniform_extra_heat nonzero (evolve.f90:1656-1659)"),
    ("nonlocal_nico_decay_heat", "off at its default (evolve.f90:1675)"),
    ("nonlocal_nico_kap_gamma", "acts only with nonlocal_NiCo_decay_heat (evolve.f90:1675-1676)"),
    ("dtau_gamma_nico_decay_heat", "acts only with nonlocal_NiCo_decay_heat (evolve.f90:1675-1682)"),
    ("total_mass_for_inject_extra_ergs_sec", "energy injection acts only when positive (evolve.f90:1692-1693)"),
    ("inject_until_reach_model_with_total_energy", "energy injection acts only with total_mass_for_inject_extra_ergs_sec > 0 (evolve.f90:1692-1693)"),
    ("inject_extra_ergs_sec", "energy injection acts only with total_mass_for_inject_extra_ergs_sec > 0 (evolve.f90:1692-1693)"),
    ("base_of_inject_extra_ergs_sec", "energy injection acts only with total_mass_for_inject_extra_ergs_sec > 0 (evolve.f90:1692-1693)"),
    ("start_time_for_inject_extra_ergs_sec", "energy injection acts only with total_mass_for_inject_extra_ergs_sec > 0 (evolve.f90:1692-1693)"),
    ("duration_for_inject_extra_ergs_sec", "energy injection acts only with total_mass_for_inject_extra_ergs_sec > 0 (evolve.f90:1692-1693)"),
    // MESA's wind redo loop returns at once with max_mdot_redo_cnt = 0
    // (evolve.f90:794); the implicit wind and the rotational limits live in it.
    ("max_mdot_redo_cnt", "the wind redo loop is off at its default 0 (evolve.f90:794)"),
    ("max_tries_for_implicit_wind", "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 (evolve.f90:781, 794)"),
    ("iwind_tolerance", "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 (evolve.f90:782, 794)"),
    ("iwind_lambda", "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 (evolve.f90:783, 794)"),
    ("implicit_mdot_boost", "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 (evolve.f90:794, 1020)"),
    ("mdot_revise_factor", "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 (evolve.f90:794, 917)"),
    ("min_years_dt_for_redo_mdot", "acts only in the wind redo loop, off at max_mdot_redo_cnt = 0 (evolve.f90:794, 896)"),
    ("surf_omega_div_omega_crit_limit", "acts only in the wind redo loop with rotation (evolve.f90:794, 824)"),
    ("surf_omega_div_omega_crit_tol", "acts only in the wind redo loop with rotation (evolve.f90:794, 824)"),
    ("rotational_mdot_kh_fac", "acts only with rotation (evolve.f90:824, 839; winds.f90)"),
    ("rotational_mdot_boost_fac", "acts only with rotation (evolve.f90:824, 840; winds.f90)"),
    ("absolute_cumulative_energy_err", "how the cumulative energy error adds up (evolve.f90:1357-1362); it feeds only output and the stop max_abs_rel_run_E_err, and the engine reports neither"),
    // Debugging aids, off at their defaults.
    ("energy_conservation_dump_model_number", "a debugging dump, off at -1 (evolve.f90:1380)"),
    ("solver_save_photo_call_number", "a debugging photo, off at -1 (evolve.f90:2345)"),
    ("trace_evolve", "terminal tracing, off at its default (evolve.f90:55)"),
    ("fill_arrays_with_nans", "a debugging fill, off at its default (evolve.f90:62)"),
    ("stop_for_bad_nums", "a debugging stop, off at its default (star_solver.f90:374, 429)"),
    ("solver_test_partials_", "the Jacobian check runs only at a call number given (star_solver.f90:636-640)"),
    ("warning_limit_for_max_residual", "prints a warning only (star_solver.f90:615)"),
    ("use_dgesvx_in_bcyclic", "off at its default (star_solver.f90:1015)"),
    // star_solver.f90: correction checks no finite solve reaches.
    ("scale_max_correction", "the correction cap of 1e99 is never reached (star_solver.f90:398)"),
    ("ignore_min_corr_coeff_for_scale_max_correction", "acts only when scale_max_correction caps a correction (star_solver.f90:398-411)"),
    ("corr_norm_jump_limit", "a jump of 1e99 times the smallest correction norm is never reached (star_solver.f90:543)"),
    ("resid_norm_jump_limit", "a jump of 1e99 times the smallest residual norm is never reached (star_solver.f90:546)"),
];

/// The reason a control at its default is inactive, if the table has one.
#[must_use]
pub fn at_default_reason(name: &str) -> Option<&'static str> {
    AT_DEFAULT_REASONS
        .iter()
        .find(|(p, _)| name == *p || (p.ends_with('_') && name.starts_with(p)))
        .map(|(_, why)| *why)
}

/// Every control name of the tables of reasons and rules below that are
/// matched by name (not by prefix), for the test that each is a member
/// of `&controls`.
#[must_use]
pub fn table_names() -> Vec<&'static str> {
    AT_DEFAULT_REASONS
        .iter()
        .map(|(n, _)| *n)
        .filter(|n| !n.ends_with('_'))
        .chain(UNIT_FACTORS.iter().copied())
        .chain(OFF_SWITCHES.iter().map(|(n, _)| *n))
        .chain(NEWTON_STOP.iter().copied())
        .chain(NEWTON_ITERATION.iter().copied())
        .chain(STEP_RULES.iter().map(|(n, _, _)| *n))
        .collect()
}

/// Factors MESA applies to its microphysics, with no effect at `1`; the
/// engine applies none (`net.f90:202`, `micro.f90:156`). `eps_nuc_factor`
/// and `non_nuc_neu_factor` are applied by [`classify`], and
/// `dxdt_nuc_factor` belongs to the limits, which pass it on.
const UNIT_FACTORS: &[&str] = &[
    "opacity_factor",
    "weak_rate_factor",
    "reaction_neuqs_factor",
];

/// Switches of MESA physics the engine does not have, off at MESA's
/// default `.false.`, with the line that reads them.
const OFF_SWITCHES: &[(&str, &str)] = &[
    ("use_starting_composition_for_kap", "micro.f90:589"),
    ("use_mass_corrections", "hydro_momentum.f90, brunt.f90:139"),
    ("use_superad_reduction", "turb_support.f90:346"),
    ("use_compression_outer_bc", "hydro_eqns.f90"),
    ("use_zero_pgas_outer_bc", "hydro_eqns.f90"),
    ("use_fixed_psurf_outer_bc", "hydro_eqns.f90"),
    ("use_rsp_l_eqn_outer_bc", "hydro_temperature.f90:255"),
];

/// MESA's Newton tolerances, read only by its own convergence test
/// (`star_solver.f90`, `solver_support.f90`, `struct_burn_mix.f90`).
const NEWTON_STOP: &[&str] = &[
    "tol_correction_norm",
    "tol_max_correction",
    "tol_residual_norm1",
    "tol_residual_norm2",
    "tol_residual_norm3",
    "tol_max_residual1",
    "tol_max_residual2",
    "tol_max_residual3",
    "tol_correction_high_t_limit",
    "tol_correction_norm_high_t",
    "tol_max_correction_high_t",
    "tol_correction_extreme_t_limit",
    "tol_correction_norm_extreme_t",
    "tol_max_correction_extreme_t",
    "gold_tol_residual_norm1",
    "gold_tol_residual_norm2",
    "gold_tol_residual_norm3",
    "gold_tol_max_residual1",
    "gold_tol_max_residual2",
    "gold_tol_max_residual3",
    "gold2_tol_residual_norm1",
    "gold2_tol_residual_norm2",
    "gold2_tol_residual_norm3",
    "gold2_tol_max_residual1",
    "gold2_tol_max_residual2",
    "gold2_tol_max_residual3",
    "solver_itermin",
    "dedt_eqn_r_scale",
    "iter_for_resid_tol2",
    "iter_for_resid_tol3",
    "gold_iter_for_resid_tol2",
    "gold_iter_for_resid_tol3",
    "gold2_iter_for_resid_tol2",
    "gold2_iter_for_resid_tol3",
    // Which tolerance set applies from which model
    // (`struct_burn_mix.f90:517-525`).
    "steps_before_use_gold_tolerances",
    "steps_before_use_gold2_tolerances",
];

/// The class of the engine's own Newton stop in place of MESA's norms.
const NEWTON_STOP_TEXT: &str = "the engine's own Newton stop (the remaining error at a tenth of its share of the step tolerance, newton_target, default 1e-6) in place of MESA's correction and residual norms; it sets each step's energy balance and log L: against 1e-4 it cut the summed step energy error over the total energy from 1.9e-5 to 2.6e-8 (1.3M), 4.3e-6 to 5.0e-10 (16M) and 3.5e-7 to 3.9e-10 (timing), and moved log L by at most 1.4e-5, log Teff by 5.4e-6 and log R by 1.1e-5, with the same steps and ends";

/// MESA's Newton iteration in `star_solver.f90`: correction scaling
/// (383-411), rejection of a try (540-560), and iterations per try by
/// retry count (284-296).
const NEWTON_ITERATION: &[&str] = &[
    "ignore_too_large_correction",
    "corr_param_factor",
    "scale_correction_norm",
    "solver_itermin_until_reduce_min_corr_coeff",
    "solver_reduced_min_corr_coeff",
    "tiny_corr_coeff_limit",
    "tiny_corr_factor",
    "max_corr_jump_limit",
    "max_resid_jump_limit",
    "max_tries1",
    "max_tries_for_retry",
    "max_tries_after_5_retries",
    "max_tries_after_10_retries",
    "max_tries_after_20_retries",
    "solver_max_tries_before_reject",
];

/// The class of the engine's own Newton iteration in place of MESA's.
const NEWTON_ITERATION_TEXT: &str = "difference, effect on rejected tries not measured: the engine's own Newton iteration (trust-region damping, at most max_newton_iterations = 25 per solve) in place of MESA's correction scaling, jump tests and tries per retry count (star_solver.f90:284-296, 383-411, 540-560)";

/// MESA's run-level step rules that the engine does differently, at
/// MESA's default value, with what the engine does instead.
const STEP_RULES: &[(&str, f64, &str)] = &[
    ("retry_limit", 100.0, "difference, not reached on timing, 1.3M and 16M (at most one retry in a step): a step fails after max_tries = 12 rejected tries, not counting failed solves, which end only at the smallest step; MESA stops after 100 retries of one step (evolve.f90:2214)"),
    ("redo_limit", 100.0, "the engine never redoes a step (MESA redoes on a request from the extras or the wind loop, evolve.f90:2155-2168), so the limit is not reached"),
];

/// MESA's time-dependent convection controls (`star/defaults/
/// controls.defaults:2343-2426`), read with `MLT_option = 'TDC'`
/// ([`mlt_option`], [`tdc_control`]).
pub(crate) const TDC: &[&str] = &[
    "tdc_alpha_d",
    "tdc_alpha_r",
    "tdc_alpha_pt",
    "tdc_alpha_c",
    "tdc_alpha_s",
    "tdc_alpha_m",
    "tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation",
    "include_mlt_corr_to_tdc",
    "use_tdc_enthalpy_flux_limiter",
    "tdc_include_eturb_in_energy_equation",
    "tdc_num_innermost_cells_forced_nonturbulent",
    "tdc_num_outermost_cells_forced_nonturbulent",
];

/// `atm_option = 'irradiated_grey'` with `atm_irradiated_opacity =
/// 'fixed'` ([`spyres_next_star::surface_irradiated`]); `'iterated'` is
/// refused under its own name.
fn irradiated_grey(v: &dyn Values, cfg: &mut StarConfig) -> Option<Class> {
    use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
    use spyres_next_star::surface_irradiated::Irradiated;
    let g = "controls";
    if text(v.get(g, "atm_irradiated_opacity", 1)) != "fixed" {
        return Some(Class::Honoured(
            "irradiated_grey, but its opacity is not implemented (refused under its own name)".to_owned(),
        ));
    }
    let p_surf = real(v.get(g, "atm_irradiated_p_surf", 1))?;
    if !(p_surf > 0.0 && p_surf.is_finite()) {
        return Some(Class::Honoured(
            "irradiated_grey, but its P_surf is refused under its own name"
                .to_owned(),
        ));
    }
    let s = Irradiated {
        base: TTau {
            relation: TTauRelation::Eddington,
            tau_base: TTauRelation::Eddington.tau_base(),
            opacity: TTauOpacity::Fixed,
            pextra_factor: 0.0,
            tau_factor: 1.0,
            surface_no_mixing: flag(v.get(g, "mlt_make_surface_no_mixing", 1))?,
        },
        t_eq: real(v.get(g, "atm_irradiated_t_eq", 1))?,
        p_surf,
        kap_v: real(v.get(g, "atm_irradiated_kap_v", 1))?,
        kap_v_div_kap_th: real(v.get(g, "atm_irradiated_kap_v_div_kap_th", 1))?,
        kap_at_iterate: true,
    };
    cfg.surface = Surface::Irradiated(s);
    Some(Class::Honoured(format!(
        "MESA's {} at the surface face with the half-cell offsets (star/private/atm_support.f90:736-888, hydro_eqns.f90:857-865); the photosphere is the surface face while tau_factor = P_surf kap / g / (2/3) >= 1 (star_utils.f90:1155-1157)",
        cfg.surface.describe()
    )))
}

/// The `atm_irradiated_*` controls: read under `'irradiated_grey'` with
/// `'fixed'` opacity, except the iteration's own two.
fn irradiated_control(v: &dyn Values, name: &str, on: bool) -> Option<Class> {
    let g = "controls";
    if !on {
        return Some(Class::Honoured(
            "not read: atm_option is not 'irradiated_grey' (atm_support.f90:93-99)".to_owned(),
        ));
    }
    let opacity = text(v.get(g, "atm_irradiated_opacity", 1));
    Some(match name {
        "atm_irradiated_opacity" if opacity == "fixed" => Class::Honoured(
            "the outer cell's opacity at the start of the step (atm_support.f90:771-775)".to_owned(),
        ),
        "atm_irradiated_opacity" => refused(
            name,
            "only 'fixed' is implemented ('iterated' iterates the opacity with the EOS, atm_support.f90:808-820)",
        ),
        "atm_irradiated_errtol" | "atm_irradiated_max_iters" => {
            Class::Honoured(format!(
                "not read under atm_irradiated_opacity '{opacity}' (only 'iterated' iterates, atm_support.f90:794-799)"
            ))
        }
        "atm_irradiated_p_surf" => {
            let p = real(v.get(g, name, 1))?;
            if p > 0.0 && p.is_finite() {
                Class::Honoured(format!("P_surf {p} dyn cm^-2 at the base of the atmosphere (atm_support.f90:830)"))
            } else {
                refused(name, "must be positive: MESA takes its log (atm_support.f90:830)")
            }
        }
        _ => Class::Honoured(format!("{}", real(v.get(g, name, 1))?)),
    })
}

/// The surface boundary (`#2225`): MESA's `atm_option = 'T_tau'` with
/// one of its four relations, `'fixed'`, `'iterated'` or `'varying'`
/// opacity and any `Pextra_factor` ([`spyres_next_star::surface`]), or
/// `'table'` with one of MESA's tables, blended with that `T_tau`
/// atmosphere off the table or without one
/// ([`spyres_next_star::surface_table`]); every other choice is refused.
/// Each control is classed on its own; `atm_option` sets the boundary
/// when all of them are implemented.
#[allow(clippy::too_many_lines)] // one arm per control
fn atmosphere(
    v: &dyn Values,
    cfg: &mut StarConfig,
    name: &str,
) -> Option<Class> {
    use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
    use spyres_next_star::surface_table::{AtmTableName, TableAtm};
    let g = "controls";
    let option = text(v.get(g, "atm_option", 1));
    let rel_name = text(v.get(g, "atm_t_tau_relation", 1));
    let opacity = text(v.get(g, "atm_t_tau_opacity", 1));
    let relation = TTauRelation::from_mesa(&rel_name);
    let table_name = text(v.get(g, "atm_table", 1));
    let table = AtmTableName::from_mesa(&table_name);
    let off_table = text(v.get(g, "atm_off_table_option", 1));
    let t_tau = option == "T_tau";
    let tabled = option == "table";
    let irradiated = option == "irradiated_grey";
    Some(match name {
        "atm_option" if irradiated => irradiated_grey(v, cfg)?,
        "atm_irradiated_opacity"
        | "atm_irradiated_t_eq"
        | "atm_irradiated_kap_v"
        | "atm_irradiated_kap_v_div_kap_th"
        | "atm_irradiated_p_surf"
        | "atm_irradiated_errtol"
        | "atm_irradiated_max_iters" => irradiated_control(v, name, irradiated)?,
        "atm_option" if !(t_tau || tabled) => refused(
            "atm_option",
            "only 'T_tau', 'table' and 'irradiated_grey' are implemented (MESA's atmosphere at the surface face with the half-cell offsets)",
        ),
        "atm_option" => match (relation, t_tau_opacity(v, &opacity)?, tau_factor(v)) {
            (_, _, Err(why)) => refused("tau_factor", &why),
            // MESA stops a table run with tau_factor /= 1, an exact test
            // (`star/private/atm_support.f90:487-490`).
            #[allow(clippy::float_cmp)]
            (_, _, Ok(t)) if tabled && t != 1.0 => refused(
                "tau_factor",
                &format!("tau_factor {t} under atm_option 'table', which MESA stops (star/private/atm_support.f90:487-490)"),
            ),
            (Some(relation), OpacityChoice::Known(opacity), Ok(tau_factor)) => {
                let pextra_factor = real(v.get(g, "pextra_factor", 1))?;
                let surface_no_mixing =
                    flag(v.get(g, "mlt_make_surface_no_mixing", 1))?;
                let t = TTau {
                    relation,
                    tau_base: relation.tau_base(),
                    opacity,
                    pextra_factor,
                    tau_factor,
                    surface_no_mixing,
                };
                match (tabled, table, off_table.as_str()) {
                    (false, _, _) => cfg.surface = Surface::TTau(t),
                    (true, Some(table), o @ ("T_tau" | "")) => {
                        cfg.surface = Surface::Table(TableAtm {
                            table,
                            off_table: t,
                            off_table_t_tau: o == "T_tau",
                        });
                    }
                    // Refused under its own name.
                    (true, _, _) => {
                        return Some(Class::Honoured(
                            "table, but its table or off-table option is not implemented (refused under its own name)".to_owned(),
                        ))
                    }
                }
                Class::Honoured(format!(
                    "MESA's {} at the surface face with the half-cell offsets (star/private/hydro_eqns.f90:857-865)",
                    cfg.surface.describe()
                ))
            }
            // Its relation or opacity is refused under its own name.
            _ => Class::Honoured(
                "T_tau, but its relation or opacity is not implemented (refused under its own name)".to_owned(),
            ),
        },
        "atm_table" | "atm_off_table_option" if !tabled => Class::Honoured(
            "not read: atm_option is not 'table' (refused under its own name)"
                .to_owned(),
        ),
        "atm_table" => match table {
            Some(t) => Class::Honoured(format!(
                "table {} (tau_base {}); wholly off the table, tau_base \
                 is the T_tau relation's and back on it the table's, as \
                 MESA switches it at each evaluation \
                 (star/private/atm_support.f90:530-566)",
                t.mesa_name(),
                t.tau_base()
            )),
            None => refused("atm_table", "not one of MESA's seven tables"),
        },
        "atm_off_table_option" => match off_table.as_str() {
            "T_tau" => Class::Honoured(
                "the T_tau atmosphere off the table and in its margins (star/private/atm_support.f90:607-619)".to_owned(),
            ),
            "" => Class::Honoured(
                "none: a state off the table or in its margins fails the step, naming the table, where MESA stops (star/private/atm_support.f90:621-625)".to_owned(),
            ),
            _ => refused(
                "atm_off_table_option",
                "not 'T_tau' or blank (star/private/atm_support.f90:627-630)",
            ),
        },
        "atm_t_tau_relation"
        | "atm_t_tau_opacity"
        | "pextra_factor"
        | "atm_t_tau_errtol"
        | "atm_t_tau_max_iters"
        | "atm_t_tau_max_steps"
            if !(t_tau || tabled) =>
        {
            Class::Honoured(
                "not read: atm_option is not 'T_tau' or 'table' (refused under its own name)".to_owned(),
            )
        }
        "atm_t_tau_relation" => match relation {
            Some(r) => Class::Honoured(format!("T(tau) relation {}", r.mesa_name())),
            None => refused("atm_t_tau_relation", "not one of MESA's four T(tau) relations"),
        },
        "atm_t_tau_opacity" => match t_tau_opacity(v, &opacity)? {
            OpacityChoice::Known(TTauOpacity::Fixed) => Class::Honoured("the outer cell's current opacity (star/private/atm_support.f90:283-284)".to_owned()),
            OpacityChoice::Known(o) => {
                // Said here too: the tolerance may be MESA's default, which
                // has no line of its own.
                let set = real(v.get(g, "atm_t_tau_errtol", 1));
                let max = spyres_next_star::surface::ITERATED_ERRTOL_MAX;
                let note = match (o, set) {
                    (TTauOpacity::Iterated { .. }, Some(e)) if e > max => {
                        format!("; atm_T_tau_errtol {e:e} TIGHTENED to {max:e}, a departure from MESA")
                    }
                    _ => String::new(),
                };
                Class::Honoured(format!("{} (star/private/atm_support.f90:293-336){note}", o.describe()))
            }
            OpacityChoice::Unknown => refused("atm_t_tau_opacity", "not one of 'fixed', 'iterated' and 'varying'"),
        },
        // Read by the opacity choices that use them; MESA does not read
        // them under the others.
        "atm_t_tau_errtol" | "atm_t_tau_max_iters" | "atm_t_tau_max_steps" => {
            let used = matches!(
                (name, opacity.as_str()),
                ("atm_t_tau_errtol", "iterated" | "varying")
                    | ("atm_t_tau_max_iters", "iterated")
                    | ("atm_t_tau_max_steps", "varying")
            );
            let val = real(v.get(g, name, 1))?;
            let floor = spyres_next_star::surface::ITERATED_ERRTOL_MAX;
            Class::Honoured(if used && name == "atm_t_tau_errtol" && opacity == "iterated" && val > floor {
                format!("{val:e} TIGHTENED to {floor:e} (atm_T_tau_opacity 'iterated'; a departure from MESA: at the setting the surface pressure jumps with the number of rounds and the Newton solve can cycle)")
            } else if used {
                format!("{val} (atm_T_tau_opacity '{opacity}')")
            } else {
                format!("{val}: not read under atm_T_tau_opacity '{opacity}' (star/private/atm_support.f90:280-336)")
            })
        }
        // `pextra_factor` under T_tau.
        _ => Class::Honoured(format!(
            "Pextra_factor {}",
            real(v.get(g, "pextra_factor", 1))?
        )),
    })
}

/// `&star_job` controls that set MESA's `tau_factor`.
const TAU_FACTOR_CONTROLS: &[&str] = &[
    "set_tau_factor",
    "set_initial_tau_factor",
    "set_to_this_tau_factor",
    "relax_tau_factor",
    "relax_initial_tau_factor",
    "relax_to_this_tau_factor",
    "dlogtau_factor",
    "set_tau_factor_after_core_he_burn",
    "set_tau_factor_after_core_c_burn",
    "relax_tau_factor_after_core_he_burn",
    "relax_tau_factor_after_core_c_burn",
    "adjust_tau_factor_to_surf_density",
    "base_for_adjust_tau_factor_to_surf_density",
];

/// The `&star_job` switches whose `.true.` or positive value changes
/// `tau_factor` from 1 in some part of a case.
const TAU_FACTOR_SWITCHES: &[&str] = &[
    "set_tau_factor",
    "set_initial_tau_factor",
    "relax_tau_factor",
    "relax_initial_tau_factor",
    "set_tau_factor_after_core_he_burn",
    "set_tau_factor_after_core_c_burn",
    "relax_tau_factor_after_core_he_burn",
    "relax_tau_factor_after_core_c_burn",
    "adjust_tau_factor_to_surf_density",
];

/// MESA's `tau_factor` at the start state, or why it cannot be taken.
///
/// MESA starts from 1 (`init.f90:342`), takes a loaded model's saved
/// value (`read_model.f90:307-315`; `write_model.f90:150-152` writes it
/// only when it is not 1), then `set_to_this_tau_factor` under
/// `set_tau_factor` or `set_initial_tau_factor`
/// (`run_star_support.f90:1949-1953`), then relaxes to
/// `relax_to_this_tau_factor` under `relax_tau_factor` or
/// `relax_initial_tau_factor` (`run_star_support.f90:2542-2548`; the
/// relaxation ends at the target, `relax.f90:1480-1485`). The run starts
/// from the frozen engine's capture, taken after all of this. A model
/// saved by an earlier part is not shipped, so its value is known only
/// when no inlist of the case changes `tau_factor`. The changes during
/// the run (after core He or C burning, or to the surface density) are
/// not implemented. A value below 1 puts the photosphere inside the
/// model (`get_phot_info`, [`spyres_next_star::photosphere`]), which is
/// implemented for the `T_tau` boundary.
fn tau_factor(v: &dyn Values) -> Result<f64, String> {
    let j = "star_job";
    let on = |n: &str| flag(v.get(j, n, 1)) == Some(true);
    let num = |n: &str| real(v.get(j, n, 1)).unwrap_or(f64::NAN);
    for n in [
        "set_tau_factor_after_core_he_burn",
        "set_tau_factor_after_core_c_burn",
        "relax_tau_factor_after_core_he_burn",
        "relax_tau_factor_after_core_c_burn",
    ] {
        if num(n) > 0.0 {
            return Err(format!(
                "{n}: changing tau_factor during the run is not implemented"
            ));
        }
    }
    if on("adjust_tau_factor_to_surf_density") {
        return Err("adjust_tau_factor_to_surf_density: changing tau_factor during the run is not implemented".to_owned());
    }
    let value = if on("relax_tau_factor") || on("relax_initial_tau_factor") {
        num("relax_to_this_tau_factor")
    } else if on("set_tau_factor") || on("set_initial_tau_factor") {
        num("set_to_this_tau_factor")
    } else if flag(v.get(j, "load_saved_model", 1)) == Some(true) {
        saved_tau_factor(v)?
    } else {
        1.0
    };
    if value.is_nan() || value <= 0.0 {
        Err(format!("tau_factor {value} is not positive"))
    } else if value < 1.0 && text(v.get("controls", "atm_option", 1)) != "T_tau"
    {
        Err(format!(
            "tau_factor {value} < 1 puts the photosphere inside the model (star_utils.f90, get_phot_info), which is implemented only for atm_option 'T_tau'"
        ))
    } else {
        Ok(value)
    }
}

/// `tau_factor` of the saved model the case loads: from its header when
/// the model is shipped with the case, else 1 when no inlist of the case
/// changes `tau_factor`.
fn saved_tau_factor(v: &dyn Values) -> Result<f64, String> {
    let dir = v
        .case_dir()
        .ok_or("the case directory is not known, so the saved model's tau_factor cannot be read")?;
    let file = text(v.get("star_job", "load_model_filename", 1));
    let path = dir.join(file.trim());
    if let Ok(model) = std::fs::read_to_string(&path) {
        return Ok(model
            .lines()
            // The header's name-value lines; data rows start with a
            // cell number.
            .take(400)
            .find_map(|l| {
                let mut w = l.split_whitespace();
                (w.next() == Some("tau_factor"))
                    .then(|| {
                        w.next()?.replace(['D', 'd'], "e").parse::<f64>().ok()
                    })
                    .flatten()
            })
            .unwrap_or(1.0));
    }
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("reading the case directory: {e}"))?;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("inlist") {
            continue;
        }
        let Ok(body) = std::fs::read_to_string(e.path()) else {
            continue;
        };
        for line in body.lines() {
            let code =
                line.split('!').next().unwrap_or("").to_ascii_lowercase();
            let Some((key, val)) = code.split_once('=') else {
                continue;
            };
            let (key, val) = (key.trim(), val.trim().trim_end_matches(','));
            let at_default =
                val == ".false." || val.parse::<f64>().is_ok_and(|x| x <= 0.0);
            if TAU_FACTOR_SWITCHES.contains(&key) && !at_default {
                return Err(format!(
                    "the loaded model {file} is saved by an earlier part and {name} sets {key}, so its tau_factor is not known"
                ));
            }
        }
    }
    Ok(1.0)
}

/// A `T_tau` opacity choice as the intake reads it.
enum OpacityChoice {
    /// One of MESA's three, with its controls.
    Known(spyres_next_star::surface::TTauOpacity),
    /// A name MESA does not know.
    Unknown,
}

/// The `T_tau` opacity choice named `name`, with its controls (`None`
/// when a control cannot be read).
fn t_tau_opacity(v: &dyn Values, name: &str) -> Option<OpacityChoice> {
    use spyres_next_star::surface::TTauOpacity;
    let g = "controls";
    let count = |key: &str| -> Option<u32> {
        let n = real(v.get(g, key, 1))?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Some(n.max(0.0) as u32)
    };
    Some(match name {
        "fixed" => OpacityChoice::Known(TTauOpacity::Fixed),
        "iterated" => OpacityChoice::Known(TTauOpacity::iterated(
            real(v.get(g, "atm_t_tau_errtol", 1))?,
            count("atm_t_tau_max_iters")?,
        )),
        "varying" => OpacityChoice::Known(TTauOpacity::Varying {
            errtol: real(v.get(g, "atm_t_tau_errtol", 1))?,
            max_steps: count("atm_t_tau_max_steps")?,
        }),
        _ => OpacityChoice::Unknown,
    })
}

/// MESA's `steps_before_use_TDC` (0 when unset or not an integer).
fn steps_before_use_tdc(v: &dyn Values) -> i64 {
    match v.get("controls", "steps_before_use_tdc", 1) {
        Some(ControlValue::Integer(n)) => n,
        _ => 0,
    }
}

/// The `MLT_option` MESA runs: `'TDC'` (with `'Cox'` before the switch)
/// whenever `steps_before_use_TDC > 0`, which overrides the inlist's
/// choice (`star/private/evolve.f90:390-396`,
/// `star/defaults/controls.defaults:2339`), else the inlist's.
fn mlt_choice(v: &dyn Values) -> String {
    if steps_before_use_tdc(v) > 0 {
        "TDC".to_owned()
    } else {
        text(v.get("controls", "mlt_option", 1))
    }
}

/// `controls` keys configuring OP monochromatic opacities
/// (`star/defaults/controls.defaults:7666-7817`).
const OP_MONO_CONTROLS: &[&str] = &[
    "op_mono_data_path",
    "op_mono_data_cache_filename",
    "op_mono_method",
    "emesh_data_for_op_mono_path",
    "high_logt_op_mono_full_off",
    "high_logt_op_mono_full_on",
    "low_logt_op_mono_full_off",
    "low_logt_op_mono_full_on",
    "op_mono_min_x_to_include",
    "use_op_mono_alt_get_kap",
];

fn resolve_op_mono_path(
    raw: String,
    env_var: &str,
    case_dir: Option<&std::path::Path>,
) -> String {
    let mut s = raw.trim_end().to_owned();
    if s.is_empty() {
        if let Some(val) = std::env::var_os(env_var) {
            s = val.to_string_lossy().into_owned();
        }
    }
    let trimmed = s.trim_end();
    if !trimmed.is_empty() && std::path::Path::new(trimmed).is_relative() {
        if let Some(dir) = case_dir {
            return dir.join(trimmed).to_string_lossy().into_owned();
        }
    }
    trimmed.to_owned()
}

fn op_mono_control(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    let g = "controls";
    let method_raw = text(v.get(g, "op_mono_method", 1));
    let method =
        match spyres_next_micro::OpMonoMethod::from_control(&method_raw) {
            Ok(m) => m,
            Err(why) => return Some(refused("op_mono_method", &why)),
        };
    let high_off = real(v.get(g, "high_logt_op_mono_full_off", 1))?;
    let high_on = real(v.get(g, "high_logt_op_mono_full_on", 1))?;
    let low_on = real(v.get(g, "low_logt_op_mono_full_on", 1))?;
    let low_off = real(v.get(g, "low_logt_op_mono_full_off", 1))?;
    let min_x = real(v.get(g, "op_mono_min_x_to_include", 1))?;
    let alt = flag(v.get(g, "use_op_mono_alt_get_kap", 1))?;
    let case_dir = v.case_dir();
    let om = spyres_next_micro::OpMonoConfig {
        op_mono_data_path: resolve_op_mono_path(
            text(v.get(g, "op_mono_data_path", 1)),
            "MESA_OP_MONO_DATA_PATH",
            case_dir,
        ),
        op_mono_data_cache_filename: resolve_op_mono_path(
            text(v.get(g, "op_mono_data_cache_filename", 1)),
            "MESA_OP_MONO_DATA_CACHE_FILENAME",
            case_dir,
        ),
        op_mono_method: method.as_str().to_owned(),
        emesh_data_for_op_mono_path: resolve_op_mono_path(
            text(v.get(g, "emesh_data_for_op_mono_path", 1)),
            "MESA_OP_MONO_MASTER_GRID",
            case_dir,
        ),
        high_logt_op_mono_full_off: high_off,
        high_logt_op_mono_full_on: high_on,
        low_logt_op_mono_full_off: low_off,
        low_logt_op_mono_full_on: low_on,
        op_mono_min_x_to_include: min_x,
        use_op_mono_alt_get_kap: alt,
    };
    if let Err(why) = spyres_next_micro::frac_op_mono(&om, 5.0) {
        return Some(refused(name, &why));
    }
    if !om.is_active() {
        const OFF: &str = "OP mono opacities are off when high_logT_op_mono_full_{on,off} <= 0 (kap_support.f90:167-170)";
        return Some(if v.at_default(g, name, 1) {
            Class::AtDefault(OFF)
        } else {
            Class::Inert(OFF)
        });
    }
    let desc = format!(
        "OP mono '{}' (alt={}, logT [{low_off}, {low_on}, {high_on}, {high_off}], min_x={min_x:e})",
        method.as_str(),
        om.use_op_mono_alt_get_kap
    );
    cfg.op_mono = Some(om);
    Some(Class::Honoured(desc))
}

/// `MLT_option`: `'Henyey'`, `'Cox'`, `'ML1'`, `'ML2'`, `'Mihalas'`,
/// `'none'`, or `'TDC'` (MESA's default) with the
/// parameters of its kernel read at once
/// (`spyres_next_star::tdc::TdcControls`); with `tdc` off (`STAR_TDC=0`),
/// `'TDC'` is refused. `steps_before_use_TDC > 0` makes it `'TDC'`
/// ([`mlt_choice`]).
fn mlt_option(
    v: &dyn Values,
    cfg: &mut StarConfig,
    tdc: bool,
) -> Option<Class> {
    use spyres_next_star::mlt::MltOption;
    let g = "controls";
    let steps = steps_before_use_tdc(v);
    if steps > 0 && !tdc {
        return Some(refused(
            "mlt_option",
            "steps_before_use_TDC > 0 asks for time-dependent convection, which is turned off (STAR_TDC=0)",
        ));
    }
    Some(match mlt_choice(v).as_str() {
        "Henyey" => {
            cfg.conv.option = MltOption::Henyey;
            Class::Honoured("Henyey MLT".to_owned())
        }
        "Cox" => {
            cfg.conv.option = MltOption::Cox;
            Class::Honoured("Cox MLT (turb/private/mlt.f90:77)".to_owned())
        }
        "ML1" => {
            cfg.conv.option = MltOption::Ml1;
            Class::Honoured(
                "ML1 MLT, Henyey's formula with ff1..ff4 = (1/8, 1/2, 24, 0) (turb/private/mlt.f90:91-95)"
                    .to_owned(),
            )
        }
        "ML2" => {
            cfg.conv.option = MltOption::Ml2;
            Class::Honoured(
                "ML2 MLT, Henyey's formula with ff1..ff4 = (1, 2, 16, 0) (turb/private/mlt.f90:96-100)"
                    .to_owned(),
            )
        }
        "Mihalas" => {
            cfg.conv.option = MltOption::Mihalas;
            Class::Honoured(
                "Mihalas MLT, Henyey's formula with ff1..ff4 = (1/8, 1/2, 16, 2) (turb/private/mlt.f90:101-105)"
                    .to_owned(),
            )
        }
        "none" => {
            cfg.conv.option = MltOption::Radiative;
            Class::Honoured(
                "radiative gradient and no mixing at every face, before any criterion, semiconvection or thermohaline mixing (turb_support.f90:283-293)"
                    .to_owned(),
            )
        }
        "TDC" if !tdc => refused(
            "mlt_option",
            "time-dependent convection is turned off (STAR_TDC=0)",
        ),
        "TDC" => {
            let r = |n: &str| real(v.get(g, n, 1));
            let k = spyres_next_star::tdc::TdcControls {
                alpha: cfg.conv.alpha,
                alpha_d: r("tdc_alpha_d")?,
                alpha_r: r("tdc_alpha_r")?,
                alpha_pt: r("tdc_alpha_pt")?,
                alpha_c: r("tdc_alpha_c")?,
                alpha_s: r("tdc_alpha_s")?,
                include_mlt_corr: flag(v.get(g, "include_mlt_corr_to_tdc", 1))?,
                use_flux_limiter: false,
            };
            cfg.conv.option = MltOption::Tdc(k);
            let over = if steps > 0 {
                format!(" (MLT_option {:?} overridden by steps_before_use_TDC = {steps}, evolve.f90:390-396)", text(v.get(g, "mlt_option", 1)))
            } else {
                String::new()
            };
            Class::Honoured(format!(
                "time-dependent convection (turb_support.f90:229-340), Cox where MESA falls back: alpha_D {} alpha_R {} alpha_C {} alpha_S {} MLT correction {}{over}",
                k.alpha_d, k.alpha_r, k.alpha_c, k.alpha_s, k.include_mlt_corr
            ))
        }
        _ => refused(
            "mlt_option",
            "only Henyey, Cox, ML1, ML2, Mihalas, none and TDC",
        ),
    })
}

/// The class of a TDC control: read into the kernel under `'TDC'`
/// ([`mlt_option`]), refused where it asks for what the kernel does not
/// do, inert under another option.
fn tdc_control(n: &str, v: &dyn Values) -> Option<Class> {
    let g = "controls";
    let tdc = mlt_choice(v) == "TDC";
    let at_default = v.at_default(g, n, 1);
    let x = || real(v.get(g, n, 1));
    Some(match n {
        _ if !tdc => {
            if at_default {
                return None;
            }
            Class::Inert("read only with MLT_option = 'TDC'")
        }
        "tdc_alpha_d"
        | "tdc_alpha_r"
        | "tdc_alpha_c"
        | "tdc_alpha_s"
        | "include_mlt_corr_to_tdc" => {
            Class::Honoured("read with MLT_option".to_owned())
        }
        "tdc_alpha_pt" | "tdc_alpha_m" => {
            if x()? == 0.0 {
                Class::Honoured("off (0)".to_owned())
            } else {
                refused(n, "needs the change of specific volume or the eddy viscosity at the face, not implemented")
            }
        }
        "tdc_num_innermost_cells_forced_nonturbulent"
        | "tdc_num_outermost_cells_forced_nonturbulent" => {
            if x()? == 0.0 {
                Class::Honoured("no cells forced non-turbulent".to_owned())
            } else {
                refused(n, "forced non-turbulent cells are not implemented")
            }
        }
        _ => {
            if flag(v.get(g, n, 1))? {
                refused(n, "not implemented with TDC")
            } else {
                Class::Honoured("off".to_owned())
            }
        }
    })
}

/// MESA's `&star_job` `save_model_when_terminate`, `save_model_number`, and
/// `save_model_filename` (`write_model.f90:34-279`); returns `None` when
/// inactive so they keep their default `Inert` class.
fn save_model_controls(name: &str, v: &dyn Values) -> Option<Class> {
    if !matches!(
        name,
        "save_model_when_terminate"
            | "save_model_number"
            | "save_model_filename"
    ) {
        return None;
    }
    let get = |n: &str| v.get("star_job", n, 1);
    let when_term = flag(get("save_model_when_terminate"));
    let save_num = match get("save_model_number") {
        Some(ControlValue::Integer(i)) => Some(i),
        None => Some(-111),
        _ => None,
    };
    let filename = text(get("save_model_filename"));
    let fname_ok =
        !filename.is_empty() && !filename.eq_ignore_ascii_case("undefined");
    let active = when_term == Some(true) || save_num.is_some_and(|n| n > 0);
    let rsp_on = is_rsp_mode(v);
    match name {
        "save_model_when_terminate" => match when_term {
            Some(true) if fname_ok && rsp_on => Some(Class::Honoured(format!(
                "writes MESA r26.4.1 RSP .mod '{filename}' (file_type 32780) \
                 on termination via spyres_next_rsp::mod_io"
            ))),
            Some(true) if fname_ok => Some(Class::Honoured(format!(
                "writes MESA r26.4.1 ASCII .mod '{filename}' on termination \
                 via spyres_next_star::write_mod (write_model.f90)"
            ))),
            Some(true) => Some(refused(
                name,
                "save_model_when_terminate = .true. requires a defined \
                 save_model_filename",
            )),
            Some(false) => None,
            None => {
                Some(refused(name, "save_model_when_terminate must be logical"))
            }
        },
        "save_model_number" => match save_num {
            Some(n) if n > 0 && fname_ok && rsp_on => {
                Some(Class::OutputMissing(format!(
                    "RSP .mod '{filename}' at model {n} is not written yet by \
                     spyres-next-rsp"
                )))
            }
            Some(n) if n > 0 && fname_ok => Some(Class::Honoured(format!(
                "writes MESA r26.4.1 ASCII .mod '{filename}' at model {n} \
                 via spyres_next_star::write_mod (write_model.f90)"
            ))),
            Some(n) if n > 0 => Some(refused(
                name,
                "save_model_number > 0 requires a defined save_model_filename",
            )),
            Some(_) => None,
            None => Some(refused(name, "save_model_number must be an integer")),
        },
        "save_model_filename" if active => {
            if fname_ok && rsp_on && when_term == Some(true) {
                Some(Class::Honoured(format!(
                    "writes MESA r26.4.1 RSP .mod '{filename}' (file_type \
                     32780) on termination via spyres_next_rsp::mod_io"
                )))
            } else if fname_ok && rsp_on {
                Some(Class::OutputMissing(format!(
                    "RSP .mod '{filename}' at intermediate model numbers is \
                     not written yet by spyres-next-rsp"
                )))
            } else if fname_ok {
                Some(Class::Honoured(format!(
                    "target path '{filename}' for spyres_next_star::write_mod \
                     (write_model.f90)"
                )))
            } else {
                Some(refused(
                    name,
                    "save_model_filename must be non-empty and not 'undefined' \
                     when saving is enabled",
                ))
            }
        }
        _ => None,
    }
}

/// MESA's check of the solver's partials (`solver_test_partials_*` and
/// `solver_test_{eos,kap,net,atm}_partials`). Every test that acts on
/// them also asks `solver_call_number == solver_test_partials_call_number`
/// (`star_solver.f90:635-639`, `solver_support.f90:865-868`,
/// `micro.f90:353`, `:384`, `kap_support.f90:387`, `:477`, `net.f90:214`),
/// and the call number is at least 1 when a solve runs
/// (`struct_burn_mix.f90:390`, from 0 at `init.f90:365`). The one test
/// without it only writes to the terminal (`hydro_eqns.f90:419-423`,
/// `:505-519`). So with a call number below 1 MESA does nothing with
/// them; with another, it runs a check the engine does not.
fn partials_test_controls(name: &str, v: &dyn Values) -> Option<Class> {
    let member = name.starts_with("solver_test_partials_")
        || matches!(
            name,
            "solver_test_eos_partials"
                | "solver_test_kap_partials"
                | "solver_test_net_partials"
                | "solver_test_atm_partials"
        );
    // At its default each is off, as the table of reasons says.
    if !member || v.at_default("controls", name, 1) {
        return None;
    }
    let Some(ControlValue::Integer(call)) =
        v.get("controls", "solver_test_partials_call_number", 1)
    else {
        return Some(refused(name, "solver_test_partials_call_number unread"));
    };
    Some(if call < 1 {
        Class::Inert(
            "the partials check runs only at solver_call_number == \
             solver_test_partials_call_number, and that is below 1, which \
             the call number never is (star_solver.f90:635-639, \
             struct_burn_mix.f90:390)",
        )
    } else {
        refused(
            name,
            &format!(
                "MESA checks the solver's partials at solver call {call} \
                 (star_solver.f90:635-639); the engine has no such check"
            ),
        )
    })
}

/// The controls that set the composition of accreted material
/// (`adjust_xyz.f90:910-947`, `:1020-1040`).
fn accretion_composition(name: &str) -> bool {
    name.starts_with("accretion_")
        || name.starts_with("z_fraction_")
        || name == "accrete_same_as_surface"
        || name == "accrete_given_mass_fractions"
        || name == "num_accretion_species"
}

/// A control value as an inlist writes it, for
/// [`AccretionComposition::from_controls`]: `name` is a scalar member or an
/// array element `member(k)`.
fn written(v: &dyn Values, name: &str) -> Option<String> {
    let (member, k) = match name.split_once('(') {
        Some((m, rest)) => (m, rest.trim_end_matches(')').parse().ok()?),
        None => (name, 1),
    };
    Some(match v.get("controls", member, k)? {
        ControlValue::Float(x) => format!("{x:?}"),
        ControlValue::Integer(i) => i.to_string(),
        ControlValue::Logical(b) => {
            (if b { ".true." } else { ".false." }).to_owned()
        }
        ControlValue::String(t) => t,
    })
}

/// The class of an accreted-composition control. MESA reads them only when
/// mass is added (`adjust_mass.f90:378-394`). With
/// `accrete_same_as_surface` the added material is the surface's; without
/// it, `get_xa_for_accretion` builds it from these controls
/// (`adjust_xyz.f90:910-947`), kept in [`StarConfig::accretion`].
fn accretion_class(name: &str, v: &dyn Values, cfg: &mut StarConfig) -> Class {
    let same = flag(v.get("controls", "accrete_same_as_surface", 1));
    let xaccrete =
        flag(v.get("star_job", "relax_initial_to_xaccrete", 1)) == Some(true);
    if xaccrete && same == Some(true) && name != "accrete_same_as_surface" {
        // `relax_to_xaccrete` calls `get_xa_for_accretion` whatever
        // `accrete_same_as_surface` is (`relax.f90:590`); the start reads
        // these controls for it.
        return match AccretionComposition::from_controls(&|n| written(v, n)) {
            Ok(_) => Class::Honoured(
                "read by relax_initial_to_xaccrete through                  get_xa_for_accretion (relax.f90:590, adjust_xyz.f90:910-947);                  matter added later takes the surface composition"
                    .to_owned(),
            ),
            Err(e) => refused(name, &format!("accreted composition: {e}")),
        };
    }
    match (name, same) {
        ("accrete_same_as_surface", Some(true)) => Class::Honoured(
            "accreted material takes the surface composition, as the \
             engine adds it (adjust_mass.f90:382-385)"
                .to_owned(),
        ),
        (_, Some(true)) => Class::Inert(
            "not read with accrete_same_as_surface = .true. \
             (adjust_mass.f90:382-388)",
        ),
        _ => match AccretionComposition::from_controls(&|n| written(v, n)) {
            Ok(acc) => {
                cfg.accretion = Some(acc);
                Class::Honoured(
                    "accreted material from get_xa_for_accretion \
                     (adjust_mass.f90:386-394, adjust_xyz.f90:910-947)"
                        .to_owned(),
                )
            }
            Err(e) => refused(name, &format!("accreted composition: {e}")),
        },
    }
}

/// Every name the rules below look up, so that a test can check each is a
/// member of its group (a misspelt name would never match).
pub const NAMED: &[(&str, &str)] = &[
    ("controls", "do_phase_separation"),
    ("controls", "phase_separation_option"),
    ("controls", "do_phase_separation_heating"),
    ("controls", "phase_separation_mixing_use_brunt"),
    ("controls", "phase_separation_no_diffusion"),
    ("controls", "calculate_brunt_b"),
    ("controls", "accrete_same_as_surface"),
    ("controls", "accrete_given_mass_fractions"),
    ("controls", "gradt_excess_f1"),
    ("controls", "okay_to_reduce_gradt_excess"),
    ("controls", "gradt_excess_f2"),
    ("controls", "gradt_excess_age_fraction"),
    ("controls", "gradt_excess_max_change"),
    ("controls", "gradt_excess_lambda1"),
    ("controls", "gradt_excess_beta1"),
    ("controls", "gradt_excess_lambda2"),
    ("controls", "gradt_excess_beta2"),
    ("controls", "gradt_excess_dlambda"),
    ("controls", "gradt_excess_dbeta"),
    ("controls", "gradt_excess_max_center_h1"),
    ("controls", "gradt_excess_min_center_he4"),
    ("controls", "gradt_excess_max_logt"),
    ("controls", "gradt_excess_min_log_tau_full_on"),
    ("controls", "gradt_excess_max_log_tau_full_off"),
    ("controls", "d_dsi_factor"),
    ("controls", "d_omega_mixing_rate"),
    ("controls", "d_omega_mixing_across_convection_boundary"),
    ("controls", "use_superad_reduction"),
    ("controls", "sig_min_factor_for_high_tcenter"),
    ("controls", "tcenter_min_for_sig_min_factor_full_on"),
    ("controls", "tcenter_max_for_sig_min_factor_full_off"),
    ("controls", "max_delta_m_to_bdy_for_sig_min_factor"),
    ("controls", "delta_m_upper_for_sig_min_factor"),
    ("controls", "delta_m_lower_for_sig_min_factor"),
    ("controls", "xa_scale"),
    ("controls", "num_cells_for_smooth_brunt_b"),
    ("controls", "threshold_for_smooth_brunt_b"),
    ("controls", "energy_eqn_option"),
    ("controls", "steps_before_use_velocity_time_centering"),
    ("controls", "include_p_in_velocity_time_centering"),
    ("controls", "include_l_in_velocity_time_centering"),
    ("controls", "include_mlt_in_velocity_time_centering"),
    ("controls", "p_theta_for_velocity_time_centering"),
    ("controls", "l_theta_for_velocity_time_centering"),
    (
        "controls",
        "max_logt_for_include_p_and_l_in_velocity_time_centering",
    ),
    (
        "controls",
        "use_p_d_1_div_rho_form_of_work_when_time_centering_velocity",
    ),
    ("controls", "use_time_centered_eps_grav"),
    ("controls", "include_composition_in_eps_grav"),
    ("controls", "eps_grav_factor"),
    ("controls", "no_dedt_form_during_relax"),
    ("controls", "use_pvsc_art_visc"),
    ("controls", "hydro_mtx_max_allowed_logt"),
    ("controls", "hydro_mtx_max_allowed_logrho"),
    ("controls", "hydro_mtx_min_allowed_logt"),
    ("controls", "hydro_mtx_min_allowed_logrho"),
    ("controls", "min_logt_for_hydro_mtx_max_allowed"),
    ("controls", "hydro_mtx_max_allowed_abs_dlogt"),
    ("controls", "hydro_mtx_max_allowed_abs_dlogrho"),
    ("controls", "mlt_pturb_factor"),
    ("controls", "alt_scale_height_flag"),
    ("controls", "use_dprad_dm_form_of_t_gradient_eqn"),
    (
        "controls",
        "use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn",
    ),
    ("controls", "screening_mode"),
    ("controls", "max_num_merge_cells"),
    ("controls", "max_num_merge_surface_cells"),
    ("controls", "mesh_adjust_get_t_from_e"),
    ("controls", "max_rel_delta_ie_for_mesh_total_energy_balance"),
    ("controls", "set_rho_to_dm_div_dv"),
    ("controls", "op_split_burn"),
    ("controls", "op_split_burn_eps"),
    ("controls", "op_split_burn_odescal"),
    ("controls", "op_split_burn_min_t_for_variable_t_solver"),
    ("controls", "op_split_burn_eps_nuc_infall_limit"),
    ("controls", "fe56ec_fake_factor"),
    ("controls", "make_gradr_sticky_in_solver_iters"),
    ("controls", "min_logt_for_make_gradr_sticky_in_solver_iters"),
    ("controls", "min_t_for_fe56ec_fake_factor"),
    ("controls", "max_delta_x_for_merge"),
    ("controls", "min_dq_for_xa"),
    ("controls", "logt_max_for_standard_mesh_delta_coeff"),
    ("controls", "logt_min_for_hight_mesh_delta_coeff"),
    ("controls", "remesh_max_allowed_logt"),
    ("controls", "max_allowed_nz"),
    ("controls", "max_logt_for_net"),
    ("controls", "max_abar_for_burning"),
    ("controls", "max_safe_logt_for_rates"),
    ("controls", "warn_rates_for_high_temp"),
    ("controls", "fe_core_infall_mass"),
    ("controls", "report_max_infall_inside_fe_core"),
    ("controls", "net_logtcut_lo"),
    ("controls", "net_logtcut_lim"),
    ("controls", "mixing_length_alpha"),
    ("controls", "mlt_option"),
    ("controls", "op_mono_data_path"),
    ("controls", "op_mono_data_cache_filename"),
    ("controls", "op_mono_method"),
    ("controls", "emesh_data_for_op_mono_path"),
    ("controls", "high_logt_op_mono_full_off"),
    ("controls", "high_logt_op_mono_full_on"),
    ("controls", "low_logt_op_mono_full_off"),
    ("controls", "low_logt_op_mono_full_on"),
    ("controls", "op_mono_min_x_to_include"),
    ("controls", "use_op_mono_alt_get_kap"),
    ("controls", "steps_before_use_tdc"),
    ("controls", "tdc_alpha_d"),
    ("controls", "tdc_alpha_r"),
    ("controls", "tdc_alpha_pt"),
    ("controls", "tdc_alpha_c"),
    ("controls", "tdc_alpha_s"),
    ("controls", "tdc_alpha_m"),
    (
        "controls",
        "tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation",
    ),
    ("controls", "include_mlt_corr_to_tdc"),
    ("controls", "use_tdc_enthalpy_flux_limiter"),
    ("controls", "tdc_include_eturb_in_energy_equation"),
    ("controls", "tdc_num_innermost_cells_forced_nonturbulent"),
    ("controls", "tdc_num_outermost_cells_forced_nonturbulent"),
    ("controls", "henyey_mlt_nu_param"),
    ("controls", "henyey_mlt_y_param"),
    ("controls", "use_ledoux_criterion"),
    ("controls", "overshoot_scheme"),
    ("controls", "overshoot_zone_type"),
    ("controls", "overshoot_zone_loc"),
    ("controls", "overshoot_bdy_loc"),
    ("controls", "overshoot_f"),
    ("controls", "overshoot_f0"),
    ("controls", "overshoot_d0"),
    ("controls", "overshoot_delta0"),
    ("controls", "overshoot_d_min"),
    ("controls", "min_overshoot_q"),
    (
        "controls",
        "limit_overshoot_hp_using_size_of_convection_zone",
    ),
    ("controls", "overshoot_alpha"),
    ("controls", "predictive_mix"),
    ("controls", "predictive_zone_type"),
    ("controls", "predictive_zone_loc"),
    ("controls", "predictive_bdy_loc"),
    ("controls", "predictive_bdy_q_min"),
    ("controls", "predictive_bdy_q_max"),
    ("controls", "predictive_superad_thresh"),
    ("controls", "predictive_avoid_reversal"),
    ("controls", "predictive_limit_ingestion"),
    ("controls", "predictive_ingestion_factor"),
    ("controls", "num_cells_for_smooth_gradl_composition_term"),
    ("controls", "threshold_for_smooth_gradl_composition_term"),
    ("controls", "alpha_semiconvection"),
    ("controls", "semiconvection_option"),
    ("controls", "thermohaline_coeff"),
    ("controls", "thermohaline_option"),
    ("controls", "remove_small_d_limit"),
    ("controls", "remove_mixing_glitches"),
    ("controls", "okay_to_remove_mixing_singleton"),
    ("controls", "clip_d_limit"),
    ("controls", "min_convective_gap"),
    ("controls", "min_thermohaline_gap"),
    ("controls", "min_thermohaline_dropout"),
    ("controls", "max_dropout_gradl_sub_grada"),
    ("controls", "min_semiconvection_gap"),
    ("controls", "remove_embedded_semiconvection"),
    ("controls", "set_min_d_mix"),
    ("controls", "min_d_mix"),
    ("controls", "mass_lower_limit_for_min_d_mix"),
    ("controls", "mass_upper_limit_for_min_d_mix"),
    ("controls", "min_center_ye_for_min_d_mix"),
    ("controls", "t_mix_limit"),
    ("controls", "prune_bad_cz_min_hp_height"),
    ("controls", "prune_bad_cz_min_log_eps_nuc"),
    ("controls", "mlt_make_surface_no_mixing"),
    ("controls", "use_t_tau_gradr_factor"),
    ("controls", "use_momentum_outer_bc"),
    ("controls", "use_simple_es_for_kap"),
    ("controls", "relax_dlnz"),
    ("controls", "relax_dy"),
    ("controls", "okay_to_remesh"),
    ("controls", "use_split_merge_amr"),
    ("controls", "split_merge_amr_log_zoning"),
    ("controls", "split_merge_amr_logtau_zoning"),
    ("controls", "merge_amr_du_div_cs_limit_only_for_compression"),
    ("controls", "split_merge_amr_nz_baseline"),
    ("controls", "split_merge_amr_max_iters"),
    ("controls", "split_merge_amr_maxlong"),
    ("controls", "split_merge_amr_maxshort"),
    ("controls", "split_merge_amr_dq_min"),
    ("controls", "split_merge_amr_hybrid_zoning"),
    ("controls", "split_merge_amr_r_core_cm"),
    ("controls", "split_merge_amr_nz_r_core"),
    ("controls", "split_merge_amr_okay_to_split_nz"),
    ("controls", "split_merge_amr_avoid_repeated_remesh"),
    ("controls", "merge_amr_max_abs_du_div_cs"),
    ("controls", "mesh_delta_coeff"),
    ("controls", "min_dq_for_xa_convective"),
    ("controls", "min_dq"),
    ("controls", "max_dq"),
    ("controls", "mesh_max_allowed_ratio"),
    ("controls", "p_function_weight"),
    ("controls", "t_function1_weight"),
    ("controls", "mesh_min_dlnr"),
    ("controls", "restore_mesh_on_retry"),
    ("controls", "num_steps_to_hold_mesh_after_retry"),
    ("controls", "surface_avg_abundance_dq"),
    ("controls", "center_avg_value_dq"),
    ("controls", "include_l_in_correction_limits"),
    ("controls", "xa_function_species"),
    ("controls", "xa_function_weight"),
    ("controls", "xa_function_param"),
    ("controls", "mesh_ok_to_merge"),
    ("controls", "max_center_cell_dq"),
    ("controls", "max_surface_cell_dq"),
    ("controls", "mesh_delta_coeff_for_hight"),
    ("controls", "convective_bdy_weight"),
    ("controls", "convective_bdy_dq_limit"),
    ("controls", "convective_bdy_min_dt_yrs"),
    ("controls", "mesh_delta_coeff_factor_smooth_iters"),
    ("controls", "sig_term_limit"),
    ("controls", "conv_core_gap_dq_limit"),
    ("controls", "max_model_number"),
    ("controls", "log_l_upper_limit"),
    ("controls", "min_timestep_limit"),
    ("controls", "inject_until_reach_model_with_total_energy"),
    ("controls", "base_of_inject_extra_ergs_sec"),
    ("controls", "total_mass_for_inject_extra_ergs_sec"),
    ("controls", "start_time_for_inject_extra_ergs_sec"),
    ("controls", "duration_for_inject_extra_ergs_sec"),
    ("controls", "inject_extra_ergs_sec"),
    ("controls", "xa_central_lower_limit_species"),
    ("controls", "xa_central_lower_limit"),
    ("controls", "xa_central_upper_limit_species"),
    ("controls", "xa_central_upper_limit"),
    ("controls", "when_to_stop_rtol"),
    ("controls", "when_to_stop_atol"),
    ("controls", "stop_near_zams"),
    ("controls", "stop_at_phase_tp_agb"),
    ("controls", "stop_at_phase_c_burn"),
    ("controls", "stop_at_phase_ne_burn"),
    ("controls", "stop_at_phase_o_burn"),
    ("controls", "lnuc_div_l_zams_limit"),
    ("controls", "max_abs_rel_run_e_err"),
    ("controls", "cool_wind_rgb_scheme"),
    ("controls", "cool_wind_agb_scheme"),
    ("controls", "rgb_to_agb_wind_switch"),
    ("controls", "reimers_scaling_factor"),
    ("controls", "blocker_scaling_factor"),
    ("controls", "hot_wind_scheme"),
    ("controls", "vink_scaling_factor"),
    ("controls", "de_jager_scaling_factor"),
    ("controls", "van_loon_scaling_factor"),
    ("controls", "nieuwenhuijzen_scaling_factor"),
    ("controls", "bjorklund_scaling_factor"),
    ("controls", "dutch_scaling_factor"),
    ("controls", "dutch_wind_lowt_scheme"),
    ("controls", "max_t_center_for_any_mass_loss"),
    ("controls", "max_t_center_for_full_mass_loss"),
    ("controls", "max_wind"),
    ("controls", "use_other_wind"),
    ("controls", "cool_wind_full_on_t"),
    ("controls", "hot_wind_full_on_t"),
    ("controls", "eps_mdot_factor"),
    ("controls", "eps_mdot_leak_frac_factor"),
    ("controls", "atm_option"),
    ("controls", "atm_irradiated_opacity"),
    ("controls", "atm_irradiated_t_eq"),
    ("controls", "atm_irradiated_kap_v"),
    ("controls", "atm_irradiated_kap_v_div_kap_th"),
    ("controls", "atm_irradiated_p_surf"),
    ("controls", "atm_irradiated_errtol"),
    ("controls", "atm_irradiated_max_iters"),
    ("controls", "atm_table"),
    ("controls", "atm_off_table_option"),
    ("controls", "atm_t_tau_relation"),
    ("controls", "atm_t_tau_opacity"),
    ("controls", "pextra_factor"),
    ("controls", "use_gold_tolerances"),
    ("controls", "use_gold2_tolerances"),
    ("controls", "initial_mass"),
    ("controls", "initial_z"),
    ("controls", "initial_y"),
    ("controls", "initial_he3"),
    ("controls", "teff_lower_limit"),
    ("controls", "teff_upper_limit"),
    ("controls", "log_teff_lower_limit"),
    ("controls", "log_teff_upper_limit"),
    ("controls", "log_rsurf_upper_limit"),
    ("controls", "log_l_lower_limit"),
    ("controls", "max_age"),
    ("controls", "star_mass_min_limit"),
    ("controls", "star_mass_max_limit"),
    ("controls", "remnant_mass_min_limit"),
    ("controls", "star_species_mass_min_limit"),
    ("controls", "star_species_mass_min_limit_iso"),
    ("controls", "star_species_mass_max_limit"),
    ("controls", "star_species_mass_max_limit_iso"),
    ("controls", "do_element_diffusion"),
    ("controls", "do_starspots"),
    ("controls", "fspot"),
    ("controls", "xspot"),
    ("controls", "do_diffusion_heating"),
    ("controls", "do_wd_sedimentation_heating"),
    ("star_job", "change_net"),
    ("star_job", "use_3a_fl87"),
    ("star_job", "rate_tables_dir"),
    ("star_job", "rate_cache_suffix"),
    ("eos", "mass_fraction_limit_for_pc"),
    ("star_job", "use_special_weak_rates"),
    ("star_job", "special_weak_states_file"),
    ("star_job", "special_weak_transitions_file"),
    ("star_job", "ion_coulomb_corrections"),
    ("star_job", "electron_coulomb_corrections"),
    ("star_job", "change_initial_net"),
    ("star_job", "new_net_name"),
    ("star_job", "auto_extend_net"),
    ("star_job", "adjust_abundances_for_new_isos"),
    ("star_job", "steps_to_take_before_terminate"),
    ("star_job", "create_initial_model"),
    ("star_job", "set_uniform_initial_composition"),
    ("star_job", "initial_h1"),
    ("star_job", "initial_h2"),
    ("star_job", "initial_he3"),
    ("star_job", "initial_he4"),
    ("star_job", "dump_missing_metals_into_heaviest"),
    ("star_job", "save_model_when_terminate"),
    ("star_job", "save_model_number"),
    ("star_job", "save_model_filename"),
    ("star_job", "mass_in_gm_for_create_initial_model"),
    ("star_job", "initial_model_relax_num_steps"),
    ("star_job", "radius_in_cm_for_create_initial_model"),
    ("star_job", "remove_initial_center_by_temperature"),
    ("star_job", "remove_initial_center_by_entropy"),
    ("star_job", "change_rti_flag"),
    ("star_job", "change_initial_rti_flag"),
    ("star_job", "new_rti_flag"),
    ("star_job", "remove_fallback_at_each_step"),
    ("star_job", "fallback_check_total_energy"),
    ("star_job", "remove_fallback_speed_limit"),
    ("controls", "rti_a"),
    ("controls", "rti_b"),
    ("controls", "rti_c"),
    ("controls", "rti_d"),
    ("controls", "rti_c_x0_frac"),
    ("controls", "rti_c_x_factor"),
    ("controls", "rti_max_alpha"),
    ("controls", "rti_min_dm_behind_shock_for_full_on"),
    ("controls", "rti_dm_for_center_eta_nondecreasing"),
    ("controls", "rti_energy_floor"),
    ("controls", "rti_d_mix_floor"),
    ("controls", "rti_min_m_for_d_mix_floor"),
    ("controls", "rti_log_max_boost"),
    ("controls", "rti_m_full_boost"),
    ("controls", "rti_m_no_boost"),
    ("controls", "rti_smooth_mass"),
    ("controls", "rti_smooth_iterations"),
    ("controls", "rti_smooth_fraction"),
    ("controls", "alpha_rti_diffusion_factor"),
    ("controls", "dudt_rti_diffusion_factor"),
    ("controls", "dedt_rti_diffusion_factor"),
    ("controls", "dlnddt_rti_diffusion_factor"),
    ("controls", "composition_rti_diffusion_factor"),
    ("controls", "alpha_rti_src_max_q"),
    ("controls", "alpha_rti_src_min_q"),
    ("controls", "alpha_rti_src_min_v_div_cs"),
    ("star_job", "remove_center_adjust_l_center"),
    ("star_job", "remove_center_set_zero_v_center"),
    ("star_job", "replace_initial_element"),
    ("star_job", "chem_name1"),
    ("star_job", "chem_name2"),
    ("star_job", "replace_element_nzlo"),
    ("star_job", "replace_element_nzhi"),
    ("controls", "lgt_lo_for_set_new_abundances"),
    ("controls", "lgt_hi_for_set_new_abundances"),
    ("kap", "zbase"),
];

/// The network the case asks for with `change_net` or
/// `change_initial_net` (`new_net_name`), if either is set. Both act at the
/// start in MESA (`star/job/run_star_support.f90`), before the state the
/// capture records, so the capture is already in that network.
fn case_net(values: &dyn Values) -> Option<String> {
    let set = |n: &str| flag(values.get("star_job", n, 1)) == Some(true);
    (set("change_net") || set("change_initial_net"))
        .then(|| text(values.get("star_job", "new_net_name", 1)))
}

/// The convection criterion and the mixing of stable faces
/// (`use_Ledoux_criterion` and the controls that act with it), set in
/// `cfg` from all of them at once, with the class of `name`.
fn ledoux(name: &str, v: &dyn Values, cfg: &mut StarConfig) -> Option<Class> {
    use spyres_next_star::mlt::{Criterion, LedouxMlt, Semiconvection};
    let g = "controls";
    let get = |n: &str| v.get(g, n, 1);
    let on = flag(get("use_ledoux_criterion"))?;
    let alpha_sc = real(get("alpha_semiconvection"))?;
    let th_coeff = real(get("thermohaline_coeff"))?;
    let semi = match text(get("semiconvection_option")).as_str() {
        "Langer_85 mixing; gradT = gradr" => Some(Semiconvection::GradTIsGradr),
        "Langer_85" => Some(Semiconvection::Langer85),
        _ => None,
    };
    // Compared as MESA compares it, case-sensitive with trailing blanks
    // ignored (`turb/private/thermohaline.f90:64-90`).
    let th_option = text(get("thermohaline_option"))
        .parse::<spyres_next_star::mlt::ThermohalineOption>()
        .ok();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let cells = real(get("num_cells_for_smooth_gradl_composition_term"))?
        .max(0.0) as usize;
    let threshold = real(get("threshold_for_smooth_gradl_composition_term"))?;
    let small_d = real(get("remove_small_d_limit"))?;
    if on {
        cfg.ledoux_smoothing = spyres_next_star::ledoux::Smoothing {
            num_cells: cells,
            threshold,
        };
        cfg.conv.criterion = Criterion::Ledoux(LedouxMlt {
            alpha_semiconvection: alpha_sc,
            semiconvection: semi.unwrap_or_default(),
            thermohaline_coeff: th_coeff,
            thermohaline: th_option.unwrap_or(
                spyres_next_star::mlt::ThermohalineOption::Kippenhahn,
            ),
            remove_small_d_limit: small_d,
        });
        cfg.conv.schwarzschild_small_d_limit = None;
    } else {
        cfg.conv.criterion = Criterion::Schwarzschild;
        cfg.conv.schwarzschild_small_d_limit = Some(small_d);
    }
    Some(match name {
        "use_ledoux_criterion" => Class::Honoured(
            if on {
                "Ledoux criterion with MESA's composition term"
            } else {
                "Schwarzschild criterion"
            }
            .to_owned(),
        ),
        "num_cells_for_smooth_gradl_composition_term"
        | "threshold_for_smooth_gradl_composition_term" => {
            Class::Honoured(if on {
                format!("composition term smoothed over {cells} cells where |B| >= {threshold}")
            } else {
                "read with use_Ledoux_criterion only".to_owned()
            })
        }
        // Without the Ledoux criterion gradL = grada (turb_support.f90:264-
        // 268), and semiconvection is tried only where gradr > grada
        // (:408). Its coefficient then carries (gradr - grada)/(grada -
        // gradr), exactly -1, so D < 0 and it returns at once
        // (turb/private/semiconvection.f90:79-82); D < remove_small_D_limit
        // then gives no mixing with gradT = gradr (turb_support.f90:422-
        // 430), as with alpha_semiconvection = 0.
        "alpha_semiconvection" | "semiconvection_option" if !on => {
            Class::Inert(
                "no semiconvection under the Schwarzschild criterion: with \
                 gradL = grada its D is negative and falls back to no \
                 mixing (semiconvection.f90:79-82, turb_support.f90:422-430)",
            )
        }
        "semiconvection_option" if semi.is_none() => refused(
            name,
            "only 'Langer_85 mixing; gradT = gradr' and 'Langer_85'",
        ),
        // Without the Ledoux criterion MESA sets the composition term to 0
        // (`hydro_vars.f90:1087-1094`), and thermohaline mixing starts only
        // where it is negative (`turb_support.f90:399`).
        "thermohaline_coeff" | "thermohaline_option" if !on => Class::Inert(
            "no thermohaline mixing under the Schwarzschild criterion: \
             gradL_composition_term = 0 (hydro_vars.f90:1087-1094) and \
             thermohaline needs it < 0 (turb_support.f90:399)",
        ),
        "thermohaline_option" if th_option.is_none() => refused(
            name,
            "only 'Kippenhahn', 'Traxler_Garaud_Stellmach_11' and \
             'Brown_Garaud_Stellmach_13'",
        ),
        "remove_small_d_limit" => Class::Honoured(format!(
            "faces with D < {small_d:e} unmixed (turb_support.f90:421-429)"
        )),
        _ => Class::Honoured(if on {
            "with the Ledoux criterion".to_owned()
        } else {
            "inactive under the Schwarzschild criterion".to_owned()
        }),
    })
}

/// MESA's removal of mixing glitches (`remove_mixing_glitches` and the
/// controls of its stages, `star/private/mix_info.f90:157-173`), set in
/// `cfg` from all of them at once, with the class of `name`.
fn glitches(name: &str, v: &dyn Values, cfg: &mut StarConfig) -> Option<Class> {
    let get = |n: &str| v.get("controls", n, 1);
    let on = flag(get("remove_mixing_glitches"))?;
    let g = spyres_next_star::glitches::Glitches {
        clip_d_limit: real(get("clip_d_limit"))?,
        remove_singleton: flag(get("okay_to_remove_mixing_singleton"))?,
        min_convective_gap: real(get("min_convective_gap"))?,
        min_thermohaline_gap: real(get("min_thermohaline_gap"))?,
        min_thermohaline_dropout: real(get("min_thermohaline_dropout"))?,
        max_dropout_gradl_sub_grada: real(get("max_dropout_gradl_sub_grada"))?,
        min_semiconvection_gap: real(get("min_semiconvection_gap"))?,
        remove_embedded_semiconvection: flag(get(
            "remove_embedded_semiconvection",
        ))?,
    };
    // MESA's glitch removal replaces the lab's singleton probe.
    cfg.remove_singletons = false;
    cfg.glitches = on.then_some(g);
    Some(Class::Honoured(if on {
        format!("MESA's remove_mixing_glitches, {name} as set")
    } else if name == "remove_mixing_glitches" {
        "no glitch removal".to_owned()
    } else {
        "inactive: remove_mixing_glitches is off".to_owned()
    }))
}

/// MESA's mesh coefficient at high central temperature
/// (`star/private/adjust_mesh.f90:143-152`), set in `cfg` from all three
/// controls at once: `mesh_delta_coeff` up to
/// `logT_max_for_standard_mesh_delta_coeff`, blended linearly to
/// `mesh_delta_coeff_for_highT` at `logT_min_for_highT_mesh_delta_coeff`
/// and above. MESA blends even when the two coefficients are equal, so the
/// remesher does too.
fn high_t_mesh(v: &dyn Values, cfg: &mut StarConfig) -> Option<Class> {
    let get = |n: &str| v.get("controls", n, 1);
    let (std_c, high_c) = (
        real(get("mesh_delta_coeff"))?,
        real(get("mesh_delta_coeff_for_hight"))?,
    );
    let (lo, hi) = (
        real(get("logt_max_for_standard_mesh_delta_coeff"))?,
        real(get("logt_min_for_hight_mesh_delta_coeff"))?,
    );
    cfg.mesh_high_t = Some(spyres_next_star::remesh::HighTCoeff {
        coeff: high_c,
        log_t_max_standard: lo,
        log_t_min_high: hi,
    });
    Some(Class::Honoured(format!(
        "mesh coefficient {std_c} up to central log T {lo}, blended linearly to {high_c} at {hi} and above; it scales the mesh functions' steps only, the cell-size caps keep mesh_delta_coeff (adjust_mesh.f90:143-152, 274, 280-284)"
    )))
}

/// MESA's `convective_bdy` mesh function (`mesh_functions.f90:71, 171,
/// 277-305`), set in `cfg` from all three controls at once when
/// `convective_bdy_weight > 0` and the case remeshes, with the class of
/// `name`; `None` at weight 0 with `name` at its default (the reason
/// table's class).
fn conv_bdy_mesh(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
    remesh: bool,
) -> Option<Class> {
    let get = |n: &str| real(v.get("controls", n, 1));
    let weight = get("convective_bdy_weight")?;
    if weight <= 0.0 {
        return (!v.at_default("controls", name, 1)).then_some(Class::Inert(
            "parameter of the convective_bdy mesh function, off at convective_bdy_weight <= 0 (mesh_functions.f90:71)",
        ));
    }
    if !remesh {
        return Some(Class::Inert(
            "convective_bdy mesh function of a case that does not remesh (okay_to_remesh = .false.)",
        ));
    }
    let f = spyres_next_star::remesh::ConvBdyFunction {
        weight,
        dq_limit: get("convective_bdy_dq_limit")?,
        min_dt_yrs: get("convective_bdy_min_dt_yrs")?,
    };
    cfg.mesh_conv_bdy = Some(f);
    Some(Class::Shortcut(format!(
        "convective_bdy mesh function of weight {} at each convective boundary of the last step's mixing in a cell of dq >= {:e}, after steps of {:e} yr or more (mesh_functions.f90:277-305), entering the remesher's targets as its other mesh functions do; departure (#241): the neighbour cell takes the weight by the boundary's own top or bottom flag, where MESA 26.4.1 reads the flag at the mesh function's place in its list (mesh_functions.f90:294)",
        f.weight, f.dq_limit, f.min_dt_yrs
    )))
}

/// MESA's `min_D_mix` floor (`set_min_D_mix` and its limits,
/// `star/private/mix_info.f90:238-246`), set in `cfg` from all of them at
/// once, with the class of `name`.
fn min_d_mix(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    let get = |n: &str| v.get("controls", n, 1);
    let on = flag(get("set_min_d_mix"))?;
    let f = spyres_next_star::glitches::MinDMix {
        min_d_mix: real(get("min_d_mix"))?,
        mass_lower_msun: real(get("mass_lower_limit_for_min_d_mix"))?,
        mass_upper_msun: real(get("mass_upper_limit_for_min_d_mix"))?,
        min_center_ye: real(get("min_center_ye_for_min_d_mix"))?,
    };
    cfg.min_d_mix = on.then_some(f);
    Some(Class::Honoured(if on {
        format!("D >= {:e} where the limits allow", f.min_d_mix)
    } else if name == "set_min_d_mix" {
        "no D floor".to_owned()
    } else {
        "inactive: set_min_D_mix is off".to_owned()
    }))
}

/// MESA's solver controls of element diffusion, which the engine's own
/// operator replaces (`#2225`).
const DIFFUSION_SOLVER: &[&str] = &[
    "diffusion_use_isolve",
    "diffusion_rtol_for_isolve",
    "diffusion_atol_for_isolve",
    "diffusion_maxsteps_for_isolve",
    "diffusion_isolve_solver",
    "diffusion_dt_div_timescale",
    "diffusion_min_num_substeps",
    "diffusion_max_iters_per_substep",
    "diffusion_max_retries_per_substep",
    "diffusion_tol_correction_max",
    "diffusion_tol_correction_norm",
    "diffusion_min_x_hard_limit",
    "diffusion_x_total_atol",
    "diffusion_x_total_rtol",
    "diffusion_steps_limit",
    "diffusion_iters_limit",
    "diffusion_iters_hard_limit",
];

/// Element diffusion (`do_element_diffusion` and the controls that act
/// with it, `star/private/element_diffusion.f90`), set in `cfg` from all
/// of them at once, with the class of `name` (`#2225`).
#[allow(clippy::too_many_lines)]
fn diffusion(
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
) -> Option<Class> {
    use spyres_next_star::element_diffusion::operator::StepControls;
    use spyres_next_star::element_diffusion::star_step::{
        DiffusionSetup, RadAccel, Sedimentation,
    };
    use spyres_next_star::element_diffusion::FaceControls;
    let g = "controls";
    let get = |n: &str| v.get(g, n, 1);
    let at_default = |n: &str| v.at_default(g, n, 1);
    let on = flag(get("do_element_diffusion"))?;
    if !on {
        cfg.diffusion = None;
        return Some(match name {
            "do_element_diffusion" => Class::Honoured(
                "no element diffusion (evolve.f90:634)".to_owned(),
            ),
            _ => Class::Inert(
                "acts only with do_element_diffusion, which is off",
            ),
        });
    }
    let full_net = flag(get("diffusion_use_full_net"))?;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let nc = real(get("diffusion_num_classes"))?.max(0.0) as usize;
    let reps: Vec<String> = (1..=nc)
        .map(|k| text(v.get(g, "diffusion_class_representative", k)))
        .collect();
    let a_max: Vec<f64> = (1..=nc)
        .map(|k| real(v.get(g, "diffusion_class_a_max", k)))
        .collect::<Option<_>>()?;
    // With the full net the classes are the species, known with the
    // network: every class factor MESA has room for is read
    // (`max_num_diffusion_classes`, 100), and the run keeps one per
    // species.
    let mut face = FaceControls::mesa_default(if full_net { 100 } else { nc });
    face.eta_full_on = real(get("cgs_thermal_diffusion_eta_full_on"))?;
    face.eta_full_off = real(get("cgs_thermal_diffusion_eta_full_off"))?;
    face.v_max = real(get("diffusion_v_max"))?;
    face.vlimit = real(get("diffusion_vlimit"))?;
    face.vlimit_dm_full_on = real(get("diffusion_vlimit_dm_full_on"))?;
    face.vlimit_dm_full_off = real(get("diffusion_vlimit_dm_full_off"))?;
    face.use_caplan = flag(get("diffusion_use_caplan"))?;
    for (i, f) in face.class_factor.iter_mut().enumerate() {
        *f = real(v.get(g, "diffusion_class_factor", i + 1)).unwrap_or(1.0);
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let nsmooth =
        real(get("diffusion_nsmooth_typical_charge"))?.max(0.0) as usize;
    let heating = flag(get("do_diffusion_heating"))?;
    let sedimentation = flag(get("do_wd_sedimentation_heating"))?;
    let ad_dm_full_on = real(get("diffusion_ad_dm_full_on"))?;
    let ad_dm_full_off = real(get("diffusion_ad_dm_full_off"))?;
    let ad_boost_factor = real(get("diffusion_ad_boost_factor"))?;
    let upwind_abs_v_limit = real(get("diffusion_upwind_abs_v_limit"))?;
    let min_t_rad = real(get("diffusion_min_t_for_radaccel"))?;
    let max_t_rad = real(get("diffusion_max_t_for_radaccel"))?;
    #[allow(clippy::cast_possible_truncation)]
    let min_z_rad = real(get("diffusion_min_z_for_radaccel"))?.round() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let max_z_rad = real(get("diffusion_max_z_for_radaccel"))?.round() as i32;
    let screening_rad = flag(get("diffusion_screening_for_radaccel"))?;
    let radaccel = (max_t_rad > 0.0).then_some(RadAccel {
        min_t: min_t_rad,
        max_t: max_t_rad,
        min_z: min_z_rad,
        max_z: max_z_rad,
        screening: screening_rad,
    });
    let steps_hard_limit_raw = real(get("diffusion_steps_hard_limit"))?;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let max_sub_calls =
        if steps_hard_limit_raw.is_finite() && steps_hard_limit_raw >= 1.0 {
            steps_hard_limit_raw.round() as usize
        } else {
            StepControls::default_controls().max_sub_calls
        };
    let step = StepControls {
        max_sub_calls,
        ..StepControls::default_controls()
    };
    cfg.diffusion = Some(DiffusionSetup {
        class_rep: reps.clone(),
        full_net,
        class_a_max: a_max,
        d_mix_ignore: real(get("d_mix_ignore_diffusion"))?,
        dt_limit: real(get("diffusion_dt_limit"))?,
        t_full: (
            real(get("diffusion_t_full_on"))?,
            real(get("diffusion_t_full_off"))?,
        ),
        gamma_full: (
            real(get("diffusion_gamma_full_on"))?,
            real(get("diffusion_gamma_full_off"))?,
        ),
        min_t_at_surface: real(get("diffusion_min_t_at_surface"))?,
        min_dq_ratio_at_surface: real(get(
            "diffusion_min_dq_ratio_at_surface",
        ))?,
        min_dq_at_surface: real(get("diffusion_min_dq_at_surface"))?,
        nsmooth_charge: nsmooth,
        face,
        step,
        heating,
        sedimentation: if sedimentation {
            Some(Sedimentation {
                min_xa: real(get("min_xa_for_wd_sedimentation_heating"))?,
                factor: real(get("eps_wd_sedimentation_factor"))?,
            })
        } else {
            None
        },
        ad_dm_full_on,
        ad_dm_full_off,
        ad_boost_factor,
        upwind_abs_v_limit,
        radaccel,
    });
    let at_or = |n: &str, why: &str| {
        if at_default(n) {
            Class::Honoured(format!("MESA's default ({why})"))
        } else {
            refused(n, &format!("only MESA's default: {why}"))
        }
    };
    Some(match name {
        "do_element_diffusion" if full_net => Class::Honoured(
            "element diffusion of every species of the network as its own class (diffusion_use_full_net) by the engine's operator, after the split mixing (#2225)".to_owned(),
        ),
        "do_element_diffusion" => Class::Honoured(format!(
            "element diffusion of {nc} classes ({}) by the engine's operator, after the split mixing (#2225)",
            reps.join(", ")
        )),
        "do_diffusion_heating" if heating && sedimentation => refused(
            name,
            "MESA stops: do_diffusion_heating and do_WD_sedimentation_heating together (element_diffusion.f90:375-379)",
        ),
        "do_diffusion_heating" if heating => Class::Honoured(
            "diffusion heating: the energy of the composition change by diffusion at fixed rho and T is heat (eps_diffusion, element_diffusion.f90:577, hydro_energy.f90:252-256); with the held start energy it stays in e - e_start, otherwise it is added"
                .to_owned(),
        ),
        // With sedimentation heating, MESA's only setting (`:375-379`),
        // whose heat replaces eps_diffusion's (`hydro_energy.f90:252-256`).
        "do_diffusion_heating" if sedimentation => Class::Honoured(
            "no diffusion heating, with white-dwarf sedimentation heating in its place: the energy of the composition change by diffusion at fixed rho and T is not heat (MESA resets energy_start after diffusion, struct_burn_mix.f90:302, and adds eps_WD_sedimentation instead of eps_diffusion, hydro_energy.f90:252-256); with the held start energy it is taken out of e - e_start (eps_diffusion times -1)"
                .to_owned(),
        ),
        "do_diffusion_heating" => refused(
            name,
            "without diffusion heating the composition change's energy is taken out of e - e_start (struct_burn_mix.f90:302); its effect on a whole run is not confirmed against MESA yet",
        ),
        "do_wd_sedimentation_heating" if sedimentation => Class::Honoured(
            "white-dwarf sedimentation heating (eps_WD_sedimentation, element_diffusion.f90:381-397) in the sources (hydro_energy.f90:252-254), from the face velocities and electric field evaluated once more after the diffusion call"
                .to_owned(),
        ),
        "do_wd_sedimentation_heating" => Class::Honoured(
            "MESA's default (no white-dwarf sedimentation heating)".to_owned(),
        ),
        "min_xa_for_wd_sedimentation_heating" | "eps_wd_sedimentation_factor"
            if sedimentation =>
        {
            Class::Honoured(format!("{name} as the case sets it"))
        }
        "min_xa_for_wd_sedimentation_heating" | "eps_wd_sedimentation_factor" => {
            Class::Inert("acts only with do_WD_sedimentation_heating, which is off")
        }
        "use_other_diffusion" | "use_other_diffusion_factor" | "use_other_diffusion_coefficients" => {
            at_or(name, "no user diffusion hooks")
        }
        "diffusion_use_paquette" => at_or(name, "Stanton & Murillo ion coefficients"),
        "diffusion_use_iben_macdonald" => at_or(name, "screened, not pure Coulomb, coefficients"),
        "diffusion_use_cgs_solver" => at_or(name, "the CGS Burgers solve"),
        "diffusion_use_full_net" => Class::Honoured(if full_net {
            "one class per species of the network (element_diffusion.f90:117-123, 221-224)".to_owned()
        } else {
            "the diffusion classes".to_owned()
        }),
        "diffusion_num_classes" | "diffusion_class_representative" | "diffusion_class_a_max"
            if full_net =>
        {
            Class::Inert("not read with diffusion_use_full_net (element_diffusion.f90:117-123, 221-224)")
        }
        "diffusion_calculates_ionization" | "diffusion_class_typical_charge" if full_net => {
            Class::Inert("diffusion_use_full_net turns on diffusion_calculates_ionization (element_diffusion.f90:244-246)")
        }
        "diffusion_calculates_ionization" => at_or(name, "typical charges from each cell's state"),
        "diffusion_class_typical_charge" => {
            Class::Inert("read only without diffusion_calculates_ionization, which is on")
        }
        "diffusion_use_caplan" => match flag(get(name)) {
            Some(true) => Class::Honoured(
                "Caplan, Bauer & Freeman's ion coefficients at plasma coupling above 10, blended with Stanton & Murillo's from 3".to_owned(),
            ),
            Some(false) => Class::Honoured("Stanton & Murillo's ion coefficients at every coupling".to_owned()),
            None => refused(name, "a logical"),
        },
        "diffusion_max_t_for_radaccel" => {
            if !max_t_rad.is_finite() || max_t_rad < 0.0 {
                refused(name, "must be finite and non-negative")
            } else if max_t_rad > 0.0 {
                Class::Honoured(format!(
                    "radiative levitation enabled below T = {max_t_rad:e} K via OP mono ('hu') op_mono_get_radacc"
                ))
            } else {
                Class::Honoured("radiative levitation off (0)".to_owned())
            }
        }
        "diffusion_min_t_for_radaccel"
        | "diffusion_min_z_for_radaccel"
        | "diffusion_max_z_for_radaccel"
        | "diffusion_screening_for_radaccel" => {
            if max_t_rad <= 0.0 {
                Class::Inert("acts only with radiative levitation, off at diffusion_max_T_for_radaccel 0")
            } else if name == "diffusion_min_t_for_radaccel"
                && (!min_t_rad.is_finite() || min_t_rad < 0.0)
            {
                refused(name, "must be finite and non-negative")
            } else if (name == "diffusion_min_z_for_radaccel"
                || name == "diffusion_max_z_for_radaccel")
                && min_z_rad > max_z_rad
            {
                refused(name, "diffusion_min_Z_for_radaccel exceeds diffusion_max_Z_for_radaccel")
            } else {
                Class::Honoured(format!("{name} as the case sets it (radiative levitation)"))
            }
        }
        "diffusion_sig_factor" | "diffusion_gt_factor" => at_or(name, "factor 1"),
        "diffusion_ad_dm_full_on" | "diffusion_ad_dm_full_off" | "diffusion_ad_boost_factor" => {
            if !ad_dm_full_on.is_finite()
                || !ad_dm_full_off.is_finite()
                || !ad_boost_factor.is_finite()
                || ad_boost_factor < 0.0
            {
                refused(name, "must be finite with non-negative boost factor")
            } else if ad_boost_factor > 0.0 && ad_dm_full_off > 0.0 {
                Class::Honoured(format!(
                    "{name} artificial diffusion ramp (diffusion_support.f90:207-225)"
                ))
            } else {
                Class::Honoured("no artificial diffusion".to_owned())
            }
        }
        "diffusion_upwind_abs_v_limit" => {
            if !upwind_abs_v_limit.is_finite() || upwind_abs_v_limit < 0.0 {
                refused(name, "must be finite and non-negative")
            } else {
                Class::Honoured(format!(
                    "upwind advection when |v_adv| >= {upwind_abs_v_limit:e} cm/s (diffusion.f90:1601-1613)"
                ))
            }
        }
        "diffusion_steps_hard_limit" => {
            if !steps_hard_limit_raw.is_finite() || steps_hard_limit_raw < 1.0 {
                refused(name, "must be finite and >= 1")
            } else {
                Class::Honoured(format!(
                    "max accepted TR-BDF2 sub-calls per diffusion step = {max_sub_calls} (separate rejected guard = {}; declared scheme constants: tol=1e-2, substeps=8, floor=0.1, scale=0.1, est_floor=1e-14, safety=0.9, growth=[0.2, 4.0]; #2225)",
                    max_sub_calls.saturating_mul(2).max(64)
                ))
            }
        }
        "show_diffusion_info" | "show_diffusion_substep_info" | "show_diffusion_timing"
        | "diffusion_dump_call_number" => Class::Inert("output control"),
        n if DIFFUSION_SOLVER.contains(&n) => Class::Shortcut(
            "the engine's TR-BDF2 operator (declared constants: tol=1e-2, substeps=8, floor=0.1, scale=0.1, est_floor=1e-14, safety=0.9, growth=[0.2, 4.0]; #2225) in place of MESA's solver and its remaining controls".to_owned(),
        ),
        "diffusion_num_classes"
        | "diffusion_class_representative"
        | "diffusion_class_a_max"
        | "diffusion_class_factor"
        | "d_mix_ignore_diffusion"
        | "diffusion_dt_limit"
        | "diffusion_t_full_on"
        | "diffusion_t_full_off"
        | "diffusion_gamma_full_on"
        | "diffusion_gamma_full_off"
        | "diffusion_min_t_at_surface"
        | "diffusion_min_dq_ratio_at_surface"
        | "diffusion_min_dq_at_surface"
        | "diffusion_nsmooth_typical_charge"
        | "diffusion_v_max"
        | "diffusion_vlimit"
        | "diffusion_vlimit_dm_full_on"
        | "diffusion_vlimit_dm_full_off"
        | "cgs_thermal_diffusion_eta_full_on"
        | "cgs_thermal_diffusion_eta_full_off" => {
            Class::Honoured(format!("{name} as the case sets it"))
        }
        _ => return None,
    })
}

/// MESA's `NUM_OVERSHOOT_PARAM_SETS` (`star_data/public/
/// star_data_def.inc:378`).
const NUM_OVERSHOOT_SETS: usize = 16;

/// The overshoot controls the engine reads (`overshoot.rs`); the mass
/// ramp and `overshoot_brunt_B_max` are judged by the generic rule
/// (refused away from MESA's defaults).
const OVERSHOOT: &[&str] = &[
    "overshoot_scheme",
    "overshoot_zone_type",
    "overshoot_zone_loc",
    "overshoot_bdy_loc",
    "overshoot_f",
    "overshoot_f0",
    "overshoot_d0",
    "overshoot_delta0",
    "overshoot_d_min",
    "min_overshoot_q",
    "limit_overshoot_hp_using_size_of_convection_zone",
    "overshoot_alpha",
];

/// The overshoot settings from all their controls at once, with the class
/// of `name`. Sets follow MESA's order; a set with `overshoot_scheme(j) =
/// ''` is skipped, as MESA skips it (`star/private/overshoot.f90:97`). A
/// control without a value of its type is refused, not read as NaN.
fn overshoot(name: &str, values: &dyn Values, cfg: &mut StarConfig) -> Class {
    let _ = name;
    match read_overshoot(values, false).and_then(|o| o.check().map(|()| o)) {
        Ok(settings) => {
            let n = settings.sets.len();
            cfg.overshoot = settings;
            Class::Honoured(if n == 0 {
                "no overshooting (no parameter set)".to_owned()
            } else {
                format!("MESA's overshooting, {n} parameter set(s)")
            })
        }
        Err(why) => refused(
            "overshoot_scheme",
            &format!(
                "{why}: only the exponential, step and none schemes with \
                 MESA's zone and boundary words, f and f0 > 0"
            ),
        ),
    }
}

/// Re-parses the case's overshoot sets allowing `overshoot_scheme = 'other'`
/// when the case's hook supplies `other_overshooting_scheme`.
///
/// # Errors
/// Returns an error if any overshoot control is invalid.
pub(crate) fn parse_overshoot_with_other(
    values: &dyn Values,
) -> Result<spyres_next_star::overshoot::Overshoot, String> {
    let o = read_overshoot(values, true)?;
    o.check()?;
    Ok(o)
}

/// [`Overshoot`](spyres_next_star::overshoot::Overshoot) from the case's
/// overshoot controls; an unknown word or a missing value is an error.
fn read_overshoot(
    values: &dyn Values,
    allow_other: bool,
) -> Result<spyres_next_star::overshoot::Overshoot, String> {
    use spyres_next_star::overshoot::{
        BdyLoc, Overshoot, OvershootSet, Scheme, ZoneLoc, ZoneType,
    };
    let get = |n: &str, j: usize| values.get("controls", n, j);
    let num = |n: &str, j: usize| {
        real(get(n, j)).ok_or_else(|| format!("{n}({j}) has no real value"))
    };
    let unknown = |n: &str, j: usize, w: &str| format!("{n}({j}) = '{w}'");
    let mut settings = Overshoot {
        d_min: num("overshoot_d_min", 1)?,
        min_q: num("min_overshoot_q", 1)?,
        limit_hp_by_zone: flag(get(
            "limit_overshoot_hp_using_size_of_convection_zone",
            1,
        ))
        .ok_or(
            "limit_overshoot_hp_using_size_of_convection_zone has no \
                logical value",
        )?,
        overshoot_alpha: num("overshoot_alpha", 1)?,
        ..Overshoot::default()
    };
    for j in 1..=NUM_OVERSHOOT_SETS {
        let word = |n: &str| text(get(n, j));
        let scheme = match word("overshoot_scheme").as_str() {
            "" => continue,
            "exponential" => Scheme::Exponential,
            "step" => Scheme::Step,
            "none" => Scheme::None,
            "other" if allow_other => Scheme::Other,
            w => return Err(unknown("overshoot_scheme", j, w)),
        };
        let zone_type = match word("overshoot_zone_type").as_str() {
            "burn_H" => ZoneType::BurnH,
            "burn_He" => ZoneType::BurnHe,
            "burn_Z" => ZoneType::BurnZ,
            "nonburn" => ZoneType::Nonburn,
            "any" => ZoneType::Any,
            w => return Err(unknown("overshoot_zone_type", j, w)),
        };
        let zone_loc = match word("overshoot_zone_loc").as_str() {
            "core" => ZoneLoc::Core,
            "shell" => ZoneLoc::Shell,
            "any" => ZoneLoc::Any,
            w => return Err(unknown("overshoot_zone_loc", j, w)),
        };
        let bdy_loc = match word("overshoot_bdy_loc").as_str() {
            "bottom" => BdyLoc::Bottom,
            "top" => BdyLoc::Top,
            "any" => BdyLoc::Any,
            w => return Err(unknown("overshoot_bdy_loc", j, w)),
        };
        settings.sets.push(OvershootSet {
            scheme,
            zone_type,
            zone_loc,
            bdy_loc,
            f: num("overshoot_f", j)?,
            f0: num("overshoot_f0", j)?,
            d0: num("overshoot_d0", j)?,
            delta0: num("overshoot_delta0", j)?,
        });
    }
    Ok(settings)
}

/// MESA's mesh functions of composition from all nine slots of
/// `xa_function_species`, `xa_function_weight` and `xa_function_param`
/// (defaults included: slot 1 is `he4`, 30, `1e-2`), for the remesher
/// ([`spyres_next_star::remesh::xa_functions`] says which slots make a
/// function). A slot whose species is not in the case's network makes no
/// function, as in MESA (`star/private/mesh_functions.f90:37-62`).
fn xa_functions(
    values: &dyn Values,
    remesh: bool,
    cfg: &mut StarConfig,
) -> Class {
    use spyres_next_star::remesh::{XaFunction, NUM_XA_FUNCTION};
    let get = |n: &str, j: usize| values.get("controls", n, j);
    let mut xa = Vec::with_capacity(NUM_XA_FUNCTION);
    for j in 1..=NUM_XA_FUNCTION {
        let (Some(weight), Some(param)) = (
            real(get("xa_function_weight", j)),
            real(get("xa_function_param", j)),
        ) else {
            return refused(
                "xa_function_weight",
                &format!("xa_function_weight({j}) or xa_function_param({j}) has no real value"),
            );
        };
        xa.push(XaFunction {
            species: text(get("xa_function_species", j)),
            weight,
            param,
        });
    }
    if !remesh {
        return Class::Inert("okay_to_remesh = .false.: no remeshing reads it");
    }
    let names = [
        "xa_function_species",
        "xa_function_weight",
        "xa_function_param",
    ];
    if names
        .iter()
        .all(|n| values.set_elements("controls", n).is_empty())
    {
        // MESA's default slots: the remesher's default, so that the run
        // record of such a run does not change.
        return Class::Honoured(
            "MESA's default mesh function of composition, 30*log10(X(he4) + 1e-2)".to_owned(),
        );
    }
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let made: Vec<String> = xa
        .iter()
        .filter(|f| f.weight > 0.0 && !f.species.is_empty())
        .map(|f| {
            if catalog.get_nuclide_index(&f.species).is_some() {
                format!("{} {:e} {:e}", f.species, f.weight, f.param)
            } else {
                // MESA warns and makes no function (mesh_functions.f90:44-49).
                format!(
                    "'{}' is not a nuclide name: MESA prints 'unknown species name for \
                     mesh function' and makes no function",
                    f.species
                )
            }
        })
        .collect();
    cfg.mesh_xa = xa;
    Class::Honoured(format!(
        "MESA's mesh functions of composition weight*log10(X + param): {}; a species \
         outside the network makes none (mesh_functions.f90:37-62)",
        if made.is_empty() { "none".to_owned() } else { made.join(", ") }
    ))
}

/// MESA's `NUM_PREDICTIVE_PARAM_SETS` (`star_data/public/
/// star_data_def.inc:379`).
const NUM_PREDICTIVE_SETS: usize = spyres_next_star::predictive::MAX_SETS;

/// The predictive mixing controls (`predictive.rs`).
const PREDICTIVE: &[&str] = &[
    "predictive_mix",
    "predictive_zone_type",
    "predictive_zone_loc",
    "predictive_bdy_loc",
    "predictive_bdy_q_min",
    "predictive_bdy_q_max",
    "predictive_superad_thresh",
    "predictive_avoid_reversal",
    "predictive_limit_ingestion",
    "predictive_ingestion_factor",
];

/// The predictive mixing settings from all their controls at once. Sets
/// with `predictive_mix(j) = .false.` are skipped, as MESA skips them
/// (`star/private/predictive_mix.f90:83`). An unknown word, or a control
/// without a value of its type, is refused; a species outside the run's
/// network stops the run when it is looked up.
fn predictive(values: &dyn Values, cfg: &mut StarConfig) -> Class {
    // Species are kept by name and looked up when the run's network is
    // known (`#2225`), never in a network assumed while the case is read.
    match read_predictive(values).and_then(|p| p.check().map(|()| p)) {
        Ok(settings) => {
            let n = settings.sets.len();
            cfg.predictive = settings;
            // A converted MESA setup keeps MESA's rule: the case's where
            // it sets any predictive control, else MESA's default, written
            // out (`#2225`).
            let named = PREDICTIVE
                .iter()
                .any(|n| !values.set_elements("controls", n).is_empty());
            cfg.boundary_origin = if named {
                spyres_next_star::recipe::BoundaryOrigin::CaseRule
            } else {
                spyres_next_star::recipe::BoundaryOrigin::CaseDefault
            };
            Class::Honoured(if n == 0 {
                "no predictive mixing (no set on)".to_owned()
            } else {
                format!("MESA's predictive mixing, {n} parameter set(s)")
            })
        }
        Err(why) => refused(
            "predictive_mix",
            &format!("{why}: MESA's zone and boundary words"),
        ),
    }
}

/// [`Predictive`](spyres_next_star::predictive::Predictive) from the
/// case's predictive controls.
fn read_predictive(
    values: &dyn Values,
) -> Result<spyres_next_star::predictive::Predictive, String> {
    use spyres_next_star::predictive::{
        NamedSpecies, Predictive, PredictiveSet, SpeciesRole,
    };
    let get = |n: &str, j: usize| values.get("controls", n, j);
    let num = |n: &str, j: usize| {
        real(get(n, j)).ok_or_else(|| format!("{n}({j}) has no real value"))
    };
    let species = |n: &str, j: usize| {
        let w = text(get(n, j));
        (!w.is_empty()).then_some(w)
    };
    let mut settings = Predictive::default();
    for j in 1..=NUM_PREDICTIVE_SETS {
        match flag(get("predictive_mix", j)) {
            Some(true) => {}
            Some(false) => continue,
            None => {
                return Err(format!("predictive_mix({j}) has no logical value"))
            }
        }
        let word = |n: &str| text(get(n, j));
        let mut set = PredictiveSet::from_words(
            &word("predictive_zone_type"),
            &word("predictive_zone_loc"),
            &word("predictive_bdy_loc"),
        )
        .map_err(|e| format!("set {j}: {e}"))?;
        set.bdy_q_min = num("predictive_bdy_q_min", j)?;
        set.bdy_q_max = num("predictive_bdy_q_max", j)?;
        set.superad_thresh = num("predictive_superad_thresh", j)?;
        let at = settings.sets.len();
        if let Some(name) = species("predictive_avoid_reversal", j) {
            settings.by_name.push(NamedSpecies {
                set: at,
                name,
                role: SpeciesRole::AvoidReversal,
            });
        }
        if let Some(name) = species("predictive_limit_ingestion", j) {
            let f = num("predictive_ingestion_factor", j)?;
            settings.by_name.push(NamedSpecies {
                set: at,
                name,
                role: SpeciesRole::LimitIngestion(f),
            });
        }
        settings.sets.push(set);
    }
    Ok(settings)
}

/// Honoured `RSP_*` controls of `&controls` forwarded to
/// `spyres_next_rsp::params::RspParams` (`#2407`, M3).
const RSP_HONOURED: &[&str] = &[
    "rsp_mass",
    "rsp_teff",
    "rsp_l",
    "rsp_x",
    "rsp_z",
    "rsp_nz",
    "rsp_nz_outer",
    "rsp_t_anchor",
    "rsp_t_inner",
    "rsp_dq_1_factor",
    "rsp_max_outer_dm_tries",
    "rsp_max_inner_scale_tries",
    "rsp_t_anchor_tolerance",
    "rsp_t_inner_tolerance",
    "rsp_relax_initial_model",
    "rsp_relax_alfap_before_alfat",
    "rsp_relax_max_tries",
    "rsp_relax_dm_tolerance",
    "rsp_relax_adjust_inner_mass_distribution",
    "rsp_alfa",
    "rsp_alfac",
    "rsp_alfas",
    "rsp_alfad",
    "rsp_alfap",
    "rsp_alfat",
    "rsp_alfam",
    "rsp_gammar",
    "rsp_cq",
    "rsp_zsh",
    "rsp_efl0",
    "rsp_theta",
    "rsp_thetat",
    "rsp_thetae",
    "rsp_thetaq",
    "rsp_thetau",
    "rsp_wtr",
    "rsp_wtc",
    "rsp_wtt",
    "rsp_gam",
    "rsp_nz_div_ibotom",
    "rsp_min_tau_for_turbulent_flux",
    "rsp_kick_vsurf_km_per_sec",
    "rsp_fraction_1st_overtone",
    "rsp_fraction_2nd_overtone",
    "rsp_nmodes",
    "rsp_mode_for_setting_periodlin",
    "rsp_target_steps_per_cycle",
    "rsp_initial_dt_factor",
    "rsp_v_div_cs_threshold_for_dt_limit",
    "rsp_max_dt_times_min_dr_div_cs",
    "rsp_max_dt",
    "rsp_use_prad_for_psurf",
    "rsp_tau_surf_for_atm_grey_with_kap",
    "rsp_fixed_psurf",
    "rsp_psurf",
    "rsp_set_psurf_to_multiple_of_initial_p1",
    "rsp_surface_tau",
    "rsp_tol_max_corr",
    "rsp_max_iters_per_try",
    "rsp_max_retries_per_step",
    "rsp_do_check_omega",
    "rsp_kap_density_factor",
    "rsp_opacity_factor",
    "rsp_min_logt_for_opacity_factor_off",
    "rsp_min_logt_for_opacity_factor_on",
    "rsp_max_logt_for_opacity_factor_on",
    "rsp_max_logt_for_opacity_factor_off",
    "rsp_grekm_avg_abs_frac_new",
    "rsp_min_deltar_for_periods",
    "rsp_max_num_periods",
];

/// Output-only `RSP_*` controls not written by `spyres-next-rsp`.
const RSP_OUTPUT_ONLY: &[&str] = &[
    "rsp_work_period",
    "rsp_work_filename",
    "rsp_write_map",
    "rsp_map_columns_filename",
    "rsp_map_filename",
    "rsp_map_first_period",
    "rsp_map_last_period",
    "rsp_map_zone_interval",
    "rsp_map_history_filename",
];

/// Returns `true` when the case configures a clean-slate or loaded RSP run.
fn is_rsp_mode(v: &dyn Values) -> bool {
    flag(v.get("star_job", "create_rsp_model", 1)) == Some(true)
        || (flag(v.get("star_job", "load_saved_model", 1)) == Some(true)
            && real(v.get("controls", "rsp_mass", 1)).is_some_and(|m| m > 0.0))
}

/// Classifies `create_rsp_model`, RSP `load_saved_model`, and `RSP_*`
/// controls (`#2407`); keeps unhonoured controls explicitly refused by name.
fn classify_rsp(group: &str, name: &str, v: &dyn Values) -> Option<Class> {
    let rsp_on = is_rsp_mode(v);
    let get = |n: &str| v.get(group, n, 1);
    match (group, name) {
        ("star_job", "create_rsp_model")
            if flag(get(name)) == Some(true) =>
        {
            Some(Class::Honoured(
                "runs clean-slate nonlinear RSP1 via spyres-next-rsp (#2407)"
                    .to_owned(),
            ))
        }
        ("star_job", "load_saved_model" | "load_model_filename") if rsp_on => {
            Some(Class::Honoured(
                "loads RSP .mod (file_type bit 15) via \
                 spyres_next_rsp::mod_io"
                    .to_owned(),
            ))
        }
        ("star_job", "set_initial_age" | "initial_age") if rsp_on => {
            Some(Class::Honoured(
                "applied to RSP state via RspSpec::reset_age_yr".to_owned(),
            ))
        }
        ("star_job", "set_initial_model_number" | "initial_model_number")
            if rsp_on =>
        {
            Some(Class::Honoured(
                "applied to RSP state via RspSpec::reset_model_number"
                    .to_owned(),
            ))
        }
        (
            "star_job",
            "set_initial_cumulative_energy_error"
            | "new_cumulative_energy_error",
        ) if rsp_on => Some(Class::Honoured(
            "applied to RSP state via RspSpec::reset_cum_e_err".to_owned(),
        )),
        ("controls", "set_rho_to_dm_div_dv") if rsp_on => Some(Class::Inert(
            "unused by spyres-next-rsp (hydrodynamic volume integration)",
        )),
        ("star_job", "create_rsp2_model") if flag(get(name)) == Some(true) => {
            Some(refused(name, "create_rsp2_model is not implemented"))
        }
        ("eos", "use_pc") if rsp_on => match flag(get(name)) {
            Some(b) => Some(Class::Honoured(format!(
                "forwarded to EosConfig.use_pc = {b} in spyres-next-rsp"
            ))),
            None => Some(refused(name, "must be logical")),
        },
        ("eos", "use_skye") if rsp_on => match flag(get(name)) {
            Some(b) => Some(Class::Honoured(format!(
                "forwarded to EosConfig.use_skye = {b} in spyres-next-rsp"
            ))),
            None => Some(refused(name, "must be logical")),
        },
        ("controls", "use_other_rsp_build_model")
            if flag(get(name)) == Some(true) =>
        {
            Some(refused(
                name,
                "use_other_rsp_build_model is not implemented in spyres-next-rsp",
            ))
        }
        ("controls", "use_other_rsp_linear_analysis")
            if flag(get(name)) == Some(true) =>
        {
            Some(refused(
                name,
                "use_other_rsp_linear_analysis (GYRE) is not implemented in spyres-next-rsp",
            ))
        }
        ("controls", "calculate_brunt_n2")
            if rsp_on && flag(get(name)) == Some(true) =>
        {
            Some(Class::Honoured(
                "computes homogeneous brunt_N2 for GYRE pulsation export \
                 (spyres_next_rsp::pulse_gyre)"
                    .to_owned(),
            ))
        }
        ("controls", "rsp_use_atm_grey_with_kap_for_psurf") if rsp_on => {
            match flag(get(name)) {
                Some(true) => Some(refused(
                    name,
                    "grey-atmosphere P_surf is not implemented in spyres-next-rsp",
                )),
                Some(false) => Some(Class::Honoured(
                    "default .false. (grey-atmosphere P_surf off)".to_owned(),
                )),
                None => Some(refused(name, "must be logical")),
            }
        }
        ("controls", "rsp_avel") | ("controls", "rsp_arnd") if rsp_on => {
            match real(get(name)) {
                Some(0.0) => Some(Class::Inert(if name == "rsp_avel" {
                    "at MESA default 0.0 (rsp_avel not yet wired in spyres-next-rsp)"
                } else {
                    "at MESA default 0.0 (rsp_arnd not yet wired in spyres-next-rsp)"
                })),
                Some(v) => Some(refused(
                    name,
                    &format!(
                        "{name} = {v} is not yet wired in spyres-next-rsp (only default 0.0 supported)"
                    ),
                )),
                None => Some(refused(name, "must be a number")),
            }
        }
        ("controls", "rsp_default_periodlin") if rsp_on => {
            match real(get(name)) {
                Some(34_560.0) => Some(Class::Inert(
                    "at MESA default 34560.0 (rsp_default_periodlin not yet wired in spyres-next-rsp)",
                )),
                Some(v) => Some(refused(
                    name,
                    &format!(
                        "rsp_default_periodlin = {v} is not yet wired in spyres-next-rsp (only default 34560.0 supported)"
                    ),
                )),
                None => Some(refused(name, "must be a number")),
            }
        }
        ("controls", "rsp_max_dt_times_min_rad_diff_time") if rsp_on => {
            match real(get(name)) {
                Some(v) if v <= 0.0 => Some(Class::Inert(
                    "disabled (<= 0.0; rsp_max_dt_times_min_rad_diff_time not yet wired in spyres-next-rsp)",
                )),
                Some(v) => Some(refused(
                    name,
                    &format!(
                        "rsp_max_dt_times_min_rad_diff_time = {v} is not yet wired in spyres-next-rsp (only disabled <= 0.0 supported)"
                    ),
                )),
                None => Some(refused(name, "must be a number")),
            }
        }
        ("controls", n) if rsp_on && RSP_OUTPUT_ONLY.contains(&n) => {
            Some(Class::OutputMissing(format!(
                "RSP output control {n} is not written by spyres-next-rsp"
            )))
        }
        ("controls", n) if rsp_on && RSP_HONOURED.contains(&n) => {
            Some(Class::Honoured(format!(
                "forwarded to spyres_next_rsp::params::RspParams ({n})"
            )))
        }
        _ => None,
    }
}

/// The class of `group`/`name` when a rule names it, setting what it
/// sets in `cfg` and `stops`; `None` leaves it to the generic rule.
#[allow(clippy::too_many_lines)]
pub fn classify(
    group: &str,
    name: &str,
    v: &dyn Values,
    cfg: &mut StarConfig,
    stops: &mut CaseStops,
    tdc: bool,
) -> Option<Class> {
    let get = |n: &str| v.get(group, n, 1);
    let at_default = |n: &str| v.at_default(group, n, 1);
    if let Some(c) = super::infall::classify(group, name, v, cfg) {
        return Some(c);
    }
    if let Some(c) = super::irradiation::classify(group, name, v, cfg) {
        return Some(c);
    }
    if let Some(c) = super::core::classify(group, name, v) {
        return Some(c);
    }
    if group == "star_job" {
        if let Some(c) = save_model_controls(name, v) {
            return Some(c);
        }
        if name == "required_termination_code_string" {
            return Some(Class::Honoured(
                "checked against termination code -> stop_ok/stop_wrong"
                    .to_owned(),
            ));
        }
    }
    if let Some(c) = classify_rsp(group, name, v) {
        return Some(c);
    }
    if INERT_PREFIXES.iter().any(|p| name.starts_with(p))
        && group != "kap"
        && group != "eos"
    {
        return Some(Class::Inert("output, terminal or include control"));
    }
    if group == "controls" {
        if let Some(c) = partials_test_controls(name, v) {
            return Some(c);
        }
        if let Some(c) = op_split_controls(name, v, cfg) {
            return Some(c);
        }
        if let Some(c) = premix_controls(name, v, cfg) {
            return Some(c);
        }
        if let Some(c) = phase_separation_controls(name, v, cfg) {
            return Some(c);
        }
        if let Some(c) = gradr_sticky_controls(name, v, cfg) {
            return Some(c);
        }
        if let Some(c) = gradt_excess_controls(name, v, cfg) {
            return Some(c);
        }
        if name == "accrete_same_as_surface"
            && flag(get("accrete_same_as_surface")) == Some(false)
            && (flag(v.get("star_job", "relax_initial_mass", 1)) == Some(true)
                || flag(v.get("star_job", "relax_mass", 1)) == Some(true))
        {
            return Some(refused(
                name,
                "mass-adding relax_mass/relax_initial_mass requires \
                 accrete_same_as_surface = .true.; custom accretion \
                 composition is not supported",
            ));
        }
        if accretion_composition(name) {
            return Some(accretion_class(name, v, cfg));
        }
        if matches!(
            name,
            "lgt_lo_for_set_new_abundances" | "lgt_hi_for_set_new_abundances"
        ) {
            let lo =
                real(v.get("controls", "lgt_lo_for_set_new_abundances", 1));
            let hi =
                real(v.get("controls", "lgt_hi_for_set_new_abundances", 1));
            return Some(match (lo, hi) {
                (Some(a), Some(b)) if a.is_finite() && b.is_finite() && a < b => {
                    Class::Honoured(format!(
                        "set_new_abundances lgT ramp [{a}, {b}] (adjust_xyz.f90)"
                    ))
                }
                _ => refused(
                    name,
                    "requires finite lgT_lo_for_set_new_abundances < lgT_hi_for_set_new_abundances",
                ),
            });
        }
    }
    if group == "controls" {
        if matches!(name, "surf_avg_tau_min" | "surf_avg_tau") {
            let tau_min =
                real(v.get("controls", "surf_avg_tau_min", 1)).unwrap_or(1.0);
            let tau_max =
                real(v.get("controls", "surf_avg_tau", 1)).unwrap_or(100.0);
            if !(tau_min.is_finite()
                && tau_max.is_finite()
                && tau_min >= 0.0
                && tau_max >= 0.0
                && tau_min <= tau_max)
            {
                return Some(refused(
                    name,
                    "requires finite 0 <= surf_avg_tau_min <= surf_avg_tau",
                ));
            }
            cfg.surf_avg_tau_min = tau_min;
            cfg.surf_avg_tau = tau_max;
            let val = if name == "surf_avg_tau_min" {
                tau_min
            } else {
                tau_max
            };
            return Some(Class::Honoured(format!(
                "surface-average optical depth bound {val:e} \
                 (controls.defaults:4890, 4900)"
            )));
        }
        if let Some(c) = implicit_mdot_controls(name, v, cfg) {
            return Some(c);
        }
    }
    if let Some(c) = super::rotation::classify(group, name, v, cfg) {
        return Some(c);
    }
    if let Some(c) = super::output_only::classify(group, name, v) {
        return Some(c);
    }
    if group == "controls" && name == "calculate_brunt_b" {
        if let Some(want) = flag(v.get(group, name, 1)) {
            cfg.calculate_brunt_b = want;
            let ledoux = flag(v.get("controls", "use_ledoux_criterion", 1))
                .unwrap_or(false);
            if !want && ledoux {
                return Some(Class::Honoured(
                    "calculate_Brunt_B = .false.: sets gradL_composition_term = 0 (hydro_vars.f90:1087)"
                        .to_owned(),
                ));
            }
        }
    }
    if let Some(c) = super::silent::classify(group, name, v) {
        return Some(c);
    }
    if group == "kap" || group == "eos" {
        if group == "kap" {
            if let Some(c) = classify_kap(name, v, cfg) {
                return Some(c);
            }
        }
        if EOS_KAP_INCLUDE_KEYS.contains(&(group, name)) {
            return Some(Class::Inert("include control"));
        }
        if group == "eos"
            && matches!(name, "use_skye" | "use_freeeos" | "use_opal_scvh")
        {
            return Some(eos_component(name, flag(get(name)), cfg));
        }
        if group == "eos" && name == "skye_solid_mixing_rule" {
            return Some(skye_solid_mixing_rule(&text(get(name)), cfg));
        }
        if group == "eos"
            && matches!(
                name,
                "logrho1_pc_limit"
                    | "logrho2_pc_limit"
                    | "use_simple_skye_blends"
                    | "logrho_min_for_any_skye"
                    | "logrho_min_for_all_skye"
                    | "mass_fraction_limit_for_skye"
            )
            && !at_default(name)
        {
            // MESA's default is a single-precision literal, which the
            // engine's own default holds: passing the decimal value on would
            // differ from it in the eighth digit and turn the fast tables
            // off.
            if at_default(name) {
                return Some(Class::Honoured(format!(
                    "{name}: MESA's default, held by EosConfig::default()"
                )));
            }
            return Some(eos_blend_control(name, get(name), cfg));
        }
        if group == "eos"
            && name == "mass_fraction_limit_for_pc"
            && flag(get("use_pc")) != Some(true)
        {
            return Some(Class::Inert(
                "read only with use_PC = .true. (eos/defaults/eos.defaults:17,20-25, pc/mod.rs:291); use_PC is off",
            ));
        }
        if group == "eos"
            && matches!(
                name,
                "logt_lo"
                    | "logt_hi"
                    | "logrho_lo"
                    | "logrho_hi"
                    | "x_lo"
                    | "x_hi"
                    | "z_lo"
                    | "z_hi"
            )
            && flag(get("dbg")) == Some(false)
        {
            return Some(Class::Inert(
                "the window of the EOS debug output, read only with dbg = .true. (eosdt_eval.f90:239-244); dbg is off",
            ));
        }
        return at_default(name).then(|| {
            Class::Borrowed(format!(
                "frozen {} at MESA's default",
                if group == "kap" { "opacities" } else { "EOS" }
            ))
        });
    }
    if let Some(c) = velocity::classify(group, name, v, cfg) {
        return Some(c);
    }
    if group == "star_job" {
        return match name {
            "change_net" | "change_initial_net" | "new_net_name" => {
                if let Some(net) = case_net(v) {
                    // The species count and names are checked against the
                    // composition solve's sizes and the capture when the
                    // run builds its microphysics (`#2228`).
                    cfg.set_network(&net);
                    Some(Class::Honoured(format!("network {net}")))
                } else {
                    Some(Class::Borrowed(
                        "the start model's network (basic.net, checked on the start state)"
                            .to_owned(),
                    ))
                }
            }
            // `.false.`: MESA never calls `extend_net` (`run_star_support.
            // f90:579-582`), and neither does the run.
            "auto_extend_net"
                if flag(v.get("star_job", "auto_extend_net", 1))
                    == Some(false) =>
            {
                Some(Class::Honoured(
                    "off: the network is never extended during the run (extend_net not called, run_star_support.f90:579-582)"
                        .to_owned(),
                ))
            }
            "replace_initial_element" => {
                if flag(v.get("star_job", name, 1)) == Some(true) {
                    let c1 = text(v.get("star_job", "chem_name1", 1));
                    let c2 = text(v.get("star_job", "chem_name2", 1));
                    if c1.is_empty() || c2.is_empty() {
                        Some(refused(
                            name,
                            "requires non-empty chem_name1 and chem_name2",
                        ))
                    } else {
                        Some(Class::Honoured(format!(
                            "replaces {c1} by {c2} on start model load (adjust_xyz.f90:1356-1378)"
                        )))
                    }
                } else {
                    Some(Class::AtDefault("replace_initial_element is off"))
                }
            }
            "chem_name1" | "chem_name2" | "replace_element_nzlo"
            | "replace_element_nzhi" => {
                if flag(v.get("star_job", "replace_initial_element", 1))
                    == Some(true)
                {
                    Some(Class::Honoured(
                        "read with replace_initial_element (adjust_xyz.f90:1356-1378)"
                            .to_owned(),
                    ))
                } else {
                    Some(Class::AtDefault("replace_initial_element is off"))
                }
            }
            // MESA's default `.true.`: `extend_net` acts only on a run
            // whose network is `h_he_net` or `co_net` (`run_star_support.
            // f90:1819-1846`); the run does the same
            // (`spyres_next_star::extend_net`).
            "adv_net" => {
                let auto_on = flag(v.get("star_job", "auto_extend_net", 1))
                    .unwrap_or(true);
                let extendable = auto_on
                    && case_net(v).is_none_or(|net| {
                        net == text(v.get("star_job", "h_he_net", 1))
                            || net == text(v.get("star_job", "co_net", 1))
                    });
                Some(if extendable {
                    Class::Honoured(format!(
                        "read by auto_extend_net (target {})",
                        text(v.get("star_job", "adv_net", 1))
                    ))
                } else {
                    Class::Inert(
                        "read only when auto_extend_net acts on h_he_net or co_net (run_star_support.f90:1819-1846)",
                    )
                })
            }
            "auto_extend_net" => {
                let job = |n: &str| text(v.get("star_job", n, 1));
                let extendable = case_net(v).is_none_or(|net| {
                    net == job("h_he_net") || net == job("co_net")
                });
                Some(Class::Honoured(if extendable {
                    format!(
                        "on: the run changes {} to {} once the centre has X(h1) <= 1e-10 and X(he4) <= 1e-2 and log T_max > 8.3 or log rho_c > 8.5, and {} to {} once log T_max > 9 or log rho_c > 9, with dt_next / 5 (run_star_support.f90:579-582, 1804-1886)",
                        job("h_he_net"),
                        job("co_net"),
                        job("co_net"),
                        job("adv_net"),
                    )
                } else {
                    "on, never acts: the run's network is neither h_he_net nor co_net (run_star_support.f90:1819-1846)"
                        .to_owned()
                }))
            }
            "enable_adaptive_network" => {
                let on = flag(v.get("star_job", "enable_adaptive_network", 1))
                    == Some(true);
                Some(Class::Honoured(if on {
                    "on: rebuilds the network before each step from active abundances and neighbor rules (adjust_net.f90:31-247, run_star_support.f90:567-577)".to_owned()
                } else {
                    "off: adaptive network disabled (adjust_net.f90)".to_owned()
                }))
            }
            "min_x_for_keep" | "min_x_for_n" | "min_x_for_add"
            | "max_z_for_add" | "max_n_for_add" | "max_a_for_add" => {
                let on = flag(v.get("star_job", "enable_adaptive_network", 1))
                    == Some(true);
                if on {
                    Some(Class::Honoured(
                        "read by enable_adaptive_network (adjust_net.f90:81-120)"
                            .to_owned(),
                    ))
                } else {
                    Some(Class::InertByCase(
                        "enable_adaptive_network is .false.".to_owned(),
                    ))
                }
            }
            "set_v_center" | "set_initial_v_center" => {
                if flag(get(name)) == Some(true) {
                    let vc = match real(v.get("star_job", "new_v_center", 1)) {
                        Some(x) if x.is_finite() => x,
                        _ => {
                            return Some(refused(
                                "new_v_center",
                                "must be a finite real",
                            ));
                        }
                    };
                    cfg.set_v_center = Some(vc);
                    Some(Class::Honoured(format!(
                        "sets v_center = {vc:e} cm/s (run_star_support.f90:2370-2374)"
                    )))
                } else {
                    Some(Class::AtDefault("set_v_center is off"))
                }
            }
            "new_v_center" => {
                if flag(v.get("star_job", "set_v_center", 1)) == Some(true)
                    || flag(v.get("star_job", "set_initial_v_center", 1))
                        == Some(true)
                {
                    Some(Class::Honoured(
                        "read with set_v_center / set_initial_v_center (run_star_support.f90:2370-2374)"
                            .to_owned(),
                    ))
                } else {
                    Some(Class::AtDefault("set_v_center is off"))
                }
            }
            "set_l_center" | "set_initial_l_center" => {
                if flag(get(name)) == Some(true) {
                    let lc = match real(v.get("star_job", "new_l_center", 1)) {
                        Some(x) if x.is_finite() => x,
                        _ => {
                            return Some(refused(
                                "new_l_center",
                                "must be a finite real",
                            ));
                        }
                    };
                    cfg.set_l_center =
                        Some(lc * spyres_next_star::consts::L_SUN);
                    Some(Class::Honoured(format!(
                        "sets L_center = {lc:e} Lsun (run_star_support.f90:2376-2380)"
                    )))
                } else {
                    Some(Class::AtDefault("set_L_center is off"))
                }
            }
            "new_l_center" => {
                if flag(v.get("star_job", "set_l_center", 1)) == Some(true)
                    || flag(v.get("star_job", "set_initial_l_center", 1))
                        == Some(true)
                {
                    Some(Class::Honoured(
                        "read with set_L_center / set_initial_L_center (run_star_support.f90:2376-2380)"
                            .to_owned(),
                    ))
                } else {
                    Some(Class::AtDefault("set_L_center is off"))
                }
            }
            "rate_cache_suffix" => Some(Class::Inert(
                "rate cache file suffix only; does not affect physics",
            )),
            "rate_tables_dir" => {
                if at_default(name) {
                    Some(Class::AtDefault("no local rate_tables_dir"))
                } else {
                    let raw = text(get(name));
                    let trimmed = raw.trim_end();
                    let p = std::path::Path::new(trimmed);
                    let resolved = if p.is_relative() {
                        match v.case_dir() {
                            Some(d) => d.join(p),
                            None => p.to_path_buf(),
                        }
                    } else {
                        p.to_path_buf()
                    };
                    if !resolved.is_dir() {
                        return Some(refused(
                            name,
                            &format!(
                                "rate_tables_dir '{}' does not exist or is not a directory",
                                resolved.display()
                            ),
                        ));
                    }
                    cfg.special_rates.rate_tables_dir = Some(resolved.clone());
                    cfg.special_rates.dir =
                        v.case_dir().map(std::path::Path::to_path_buf);
                    Some(Class::Borrowed(format!(
                        "local rate tables from '{}' (rate_list.txt / weak_rate_list.txt)",
                        resolved.display()
                    )))
                }
            }
            "use_3a_fl87" => match flag(get(name)) {
                Some(b) => {
                    cfg.use_3a_fl87 = b;
                    Some(Class::Honoured(if b {
                        "triple alpha from Fushiki and Lamb (1987) in place of the network's rate (star/private/net.f90:685, net_derivs.f90:1749, net_eval.f90:360)".to_owned()
                    } else {
                        "off: the network's triple-alpha rate".to_owned()
                    }))
                }
                None => Some(refused(name, "use_3a_fl87 must be logical")),
            },
            "use_special_weak_rates"
            | "special_weak_states_file"
            | "special_weak_transitions_file"
            | "ion_coulomb_corrections"
            | "electron_coulomb_corrections" => {
                let use_sw = match flag(get("use_special_weak_rates")) {
                    Some(b) => b,
                    None => {
                        return Some(refused(
                            "use_special_weak_rates",
                            "use_special_weak_rates must be logical",
                        ));
                    }
                };
                let ion = text(get("ion_coulomb_corrections"));
                let electron = text(get("electron_coulomb_corrections"));
                if let Err(why) =
                    spyres_next_net::provider::validate_coulomb_options(
                        &ion, &electron,
                    )
                {
                    return Some(refused(name, &why));
                }
                if !use_sw {
                    const OFF: &str = "used only with use_special_weak_rates = .true. (eval_coulomb.f90 / eval_ecapture.f90)";
                    return Some(if at_default(name) {
                        Class::AtDefault(OFF)
                    } else {
                        Class::Inert(OFF)
                    });
                }
                let resolve = |raw: String| -> String {
                    let s = raw.trim_end();
                    let p = std::path::Path::new(s);
                    if p.is_relative() {
                        if let Some(dir) = v.case_dir() {
                            return dir.join(p).to_string_lossy().into_owned();
                        }
                    }
                    s.to_owned()
                };
                let states_file = resolve(text(get("special_weak_states_file")));
                let transitions_file =
                    resolve(text(get("special_weak_transitions_file")));
                cfg.special_weak_rates = Some(
                    spyres_next_net::provider::SpecialWeakRatesSpec {
                        states_file: states_file.clone(),
                        transitions_file: transitions_file.clone(),
                        ion_coulomb: ion.trim_end().to_owned(),
                        electron_coulomb: electron.trim_end().to_owned(),
                    },
                );
                Some(Class::Honoured(format!(
                    "special weak rates (use_special_weak_rates=.true., states={states_file}, transitions={transitions_file}, ion={}, electron={})",
                    ion.trim_end(),
                    electron.trim_end()
                )))
            }
            "adjust_abundances_for_new_isos" => match flag(get(name)) {
                Some(b) => Some(Class::Honoured(format!(
                    "set_new_abundances adjust_abundances_for_new_isos = {b} (adjust_xyz.f90)"
                ))),
                None => Some(refused(
                    name,
                    "adjust_abundances_for_new_isos must be logical",
                )),
            },
            "steps_to_take_before_terminate" => match get(name) {
                Some(ControlValue::Integer(n)) if n >= 0 => {
                    stops.steps_to_take_before_terminate = u64::try_from(n).ok();
                    Some(Class::Honoured(format!(
                        "sets max_model_number = model_number + {n} \
                         (run_star_support.f90:2014-2019)"
                    )))
                }
                Some(ControlValue::Integer(_)) => Some(Class::Inert(
                    "a negative steps_to_take_before_terminate sets no \
                     model limit (run_star_support.f90:2014)",
                )),
                _ => Some(refused(
                    name,
                    "steps_to_take_before_terminate must be an integer",
                )),
            },
            "create_initial_model" => match flag(get(name)) {
                Some(true) => {
                    let custom =
                        flag(v.get("controls", "use_other_build_initial_model", 1))
                            == Some(true);
                    let m = real(get("mass_in_gm_for_create_initial_model"));
                    let r = real(get("radius_in_cm_for_create_initial_model"));
                    let pos = |x: Option<f64>| {
                        x.is_some_and(|v| v.is_finite() && v > 0.0)
                    };
                    if custom {
                        Some(Class::Honoured(
                            "create_initial_model delegated to \
                             use_other_build_initial_model hook"
                                .to_owned(),
                        ))
                    } else if pos(m) && pos(r) {
                        Some(Class::Honoured(format!(
                            "init_initial_model (M={} g, R={} cm; \
                             create_initial_model.f90:70-501)",
                            m.unwrap_or_default(),
                            r.unwrap_or_default(),
                        )))
                    } else {
                        Some(refused(
                            name,
                            "create_initial_model requires finite positive \
                             mass_in_gm_for_create_initial_model and \
                             radius_in_cm_for_create_initial_model",
                        ))
                    }
                }
                Some(false) => Some(Class::Inert(
                    "create_initial_model is false \
                     (run_star_support.f90:1677)",
                )),
                None => Some(refused(
                    name,
                    "create_initial_model must be logical",
                )),
            },
            "mass_in_gm_for_create_initial_model"
            | "radius_in_cm_for_create_initial_model"
                if flag(get("create_initial_model")) == Some(true) =>
            {
                if flag(v.get("controls", "use_other_build_initial_model", 1))
                    == Some(true)
                {
                    Some(Class::Inert(
                        "ignored when use_other_build_initial_model is true",
                    ))
                } else {
                    match real(get(name)) {
                        Some(x) if x.is_finite() && x > 0.0 => {
                            Some(Class::Honoured(format!(
                                "{x:e} for create_initial_model \
                                 (create_initial_model.f90:103-116)"
                            )))
                        }
                        _ => Some(refused(
                            name,
                            &format!("{name} must be finite and positive"),
                        )),
                    }
                }
            }
            // `init.f90:1110-1117`: the relax runs only after
            // `create_initial_model` and only for a positive count.
            "initial_model_relax_num_steps" => match get(name) {
                Some(ControlValue::Integer(n))
                    if flag(get("create_initial_model")) == Some(true) =>
                {
                    Some(Class::Honoured(if n > 0 {
                        format!(
                            "{n} relax steps after create_initial_model \
                             (init.f90:1110-1117)"
                        )
                    } else {
                        format!(
                            "{n}: no relax after create_initial_model \
                             (init.f90:1111 needs a positive count)"
                        )
                    }))
                }
                Some(ControlValue::Integer(_)) => Some(Class::Inert(
                    "read only after create_initial_model (init.f90:1110)",
                )),
                _ => Some(refused(
                    name,
                    "initial_model_relax_num_steps must be an integer",
                )),
            },
            "remove_initial_center_by_temperature" => match real(get(name)) {
                Some(t) if t.is_finite() && t > 0.0 => {
                    Some(Class::Honoured(format!(
                        "removes inner zones with T >= {t:e} K into \
                         State::inner (remove_shells.f90:75-93, 609-700)"
                    )))
                }
                Some(t) if t.is_finite() && t >= 0.0 => Some(Class::Inert(
                    "remove_initial_center_by_temperature = 0 disables \
                     center removal (star_job.defaults:2046)",
                )),
                _ => Some(refused(
                    name,
                    "remove_initial_center_by_temperature must be finite \
                     and >= 0",
                )),
            },
            "remove_initial_center_by_entropy" => match real(get(name)) {
                Some(s) if s.is_finite() && s > 0.0 => {
                    Some(Class::Honoured(format!(
                        "removes inner zones with entropy <= {s:e} k_B/baryon \
                         into State::inner (remove_shells.f90:452-470, 638-700)"
                    )))
                }
                Some(s) if s.is_finite() && s >= 0.0 => Some(Class::Inert(
                    "remove_initial_center_by_entropy = 0 disables \
                     center removal (star_job.defaults:2059)",
                )),
                _ => Some(refused(
                    name,
                    "remove_initial_center_by_entropy must be finite and >= 0",
                )),
            },
            "remove_center_adjust_l_center"
            | "remove_center_set_zero_v_center"
                if flag(get(name)).is_some()
                    && real(get("remove_initial_center_by_temperature"))
                        .unwrap_or(0.0)
                        <= 0.0
                    && real(get("remove_initial_center_by_entropy"))
                        .unwrap_or(0.0)
                        <= 0.0 =>
            {
                Some(Class::Inert(
                    "read only when remove_initial_center_by_temperature or \
                     remove_initial_center_by_entropy > 0 removes a centre \
                     (remove_shells.f90:665-681)",
                ))
            }
            "remove_center_adjust_l_center" => match flag(get(name)) {
                Some(b) => Some(Class::Honoured(format!(
                    "remove_center sets L_center = L(k) when true: {b} \
                     (remove_shells.f90:665)"
                ))),
                None => Some(refused(
                    name,
                    "remove_center_adjust_L_center must be logical",
                )),
            },
            "remove_center_set_zero_v_center" => match flag(get(name)) {
                Some(b) => {
                    cfg.remove_center_set_zero_v_center = b;
                    Some(Class::Honoured(format!(
                        "remove_center zeroes v_center when true: {b} \
                         (remove_shells.f90:681)"
                    )))
                }
                None => Some(refused(
                    name,
                    "remove_center_set_zero_v_center must be logical",
                )),
            },
            "change_rti_flag" | "change_initial_rti_flag" | "new_rti_flag" => {
                let asked = flag(v.get("star_job", "change_rti_flag", 1))
                    == Some(true)
                    || flag(v.get("star_job", "change_initial_rti_flag", 1))
                        == Some(true);
                if !asked {
                    return Some(if name == "new_rti_flag" {
                        Class::Inert(
                            "read only with change_RTI_flag or change_initial_RTI_flag",
                        )
                    } else {
                        Class::Honoured("no change of RTI_flag".to_owned())
                    });
                }
                let want = flag(v.get("star_job", "new_rti_flag", 1))
                    .unwrap_or(false);
                cfg.rti_flag = Some(want);
                Some(Class::Honoured(format!(
                    "RTI_flag = {want} (hydro_alpha_rti_eqns.f90, mix_info.f90:1958-2130)"
                )))
            }
            "remove_fallback_at_each_step" => match flag(get(name)) {
                Some(b) => {
                    cfg.remove_fallback_at_each_step = b;
                    Some(Class::Honoured(format!(
                        "remove_fallback_at_each_step = {b} (remove_shells.f90:268-365)"
                    )))
                }
                None => Some(refused(
                    name,
                    "remove_fallback_at_each_step must be logical",
                )),
            },
            "fallback_check_total_energy" => match flag(get(name)) {
                Some(b) => {
                    cfg.fallback_check_total_energy = b;
                    Some(Class::Honoured(format!(
                        "fallback_check_total_energy = {b} (remove_shells.f90:297)"
                    )))
                }
                None => Some(refused(
                    name,
                    "fallback_check_total_energy must be logical",
                )),
            },
            "remove_fallback_speed_limit" => match real(get(name)) {
                Some(x) if x.is_finite() && x >= 0.0 => {
                    cfg.remove_fallback_speed_limit = x;
                    Some(Class::Honoured(format!(
                        "remove_fallback_speed_limit = {x:e} (remove_shells.f90:348)"
                    )))
                }
                _ => Some(refused(
                    name,
                    "remove_fallback_speed_limit must be finite and >= 0",
                )),
            },
            n if TAU_FACTOR_CONTROLS.contains(&n) && !at_default(n) => Some(match tau_factor(v) {
                Err(why) => refused(n, &why),
                // MESA's exact test (`star/private/atm_support.f90:487`).
                #[allow(clippy::float_cmp)]
                Ok(t) if text(v.get("controls", "atm_option", 1)) == "table" && t != 1.0 => {
                    refused(n, "tau_factor other than 1 under atm_option 'table', which MESA stops (star/private/atm_support.f90:487-490)")
                }
                Ok(_) if !matches!(text(v.get("controls", "atm_option", 1)).as_str(), "T_tau" | "table") => {
                    refused(n, "tau_factor acts only on the T_tau and table atmospheres")
                }
                Ok(t) => Class::Honoured(format!(
                    "tau_factor {t} at the start state (run_star_support.f90:1949-1953, 2542-2548); a relaxation runs in the frozen engine before the capture"
                )),
            }),
            "num_special_rate_factors"
            | "reaction_for_special_factor"
            | "special_rate_factor"
            | "filename_of_special_rate" => Some(special_rates(name, v, cfg)),
            "set_uniform_initial_composition" => match flag(get(name)) {
                Some(true) => {
                    const TINY: f64 = 1.0e-15;
                    let h1 = real(get("initial_h1"));
                    let h2 = real(get("initial_h2"));
                    let he3 = real(get("initial_he3"));
                    let he4 = real(get("initial_he4"));
                    let ok = |x: Option<f64>| {
                        x.is_some_and(|v| {
                            v.is_finite() && (v >= 0.0 || v.abs() <= TINY)
                        })
                    };
                    if ok(h1) && ok(h2) && ok(he3) && ok(he4) {
                        let sum = h1.unwrap_or(0.0)
                            + h2.unwrap_or(0.0)
                            + he3.unwrap_or(0.0)
                            + he4.unwrap_or(0.0);
                        let zf = match get("initial_zfracs") {
                            Some(ControlValue::Integer(n)) => Some(n),
                            None => Some(3),
                            _ => None,
                        };
                        if sum > 1.0 + TINY {
                            Some(refused(
                                name,
                                "initial_h1 + initial_h2 + initial_he3 + \
                                 initial_he4 exceeds 1 + 1e-15",
                            ))
                        } else if zf == Some(0) {
                            Some(refused(
                                name,
                                "custom initial_zfracs = 0 is not implemented",
                            ))
                        } else if 1.0 - sum >= 1.0e-8
                            && !zf.is_some_and(|n| (1..=10).contains(&n))
                        {
                            Some(refused(
                                name,
                                "set_uniform_initial_composition requires \
                                 initial_zfracs in 1..=10 for non-zero metals",
                            ))
                        } else {
                            Some(Class::Honoured(
                                "uniform composition from initial_h1/h2/he3/\
                                 he4, initial_zfracs, and \
                                 dump_missing_metals_into_heaviest \
                                 (adjust_xyz.f90:891-907, 1096-1149)"
                                    .to_owned(),
                            ))
                        }
                    } else {
                        Some(refused(
                            name,
                            "set_uniform_initial_composition requires finite \
                             initial_h1, initial_h2, initial_he3, and \
                             initial_he4 >= -1e-15",
                        ))
                    }
                }
                Some(false) => Some(Class::Inert(
                    "set_uniform_initial_composition is false \
                     (run_star_support.f90:2198)",
                )),
                None => Some(refused(
                    name,
                    "set_uniform_initial_composition must be logical",
                )),
            },
            "initial_h1" | "initial_h2" | "initial_he3" | "initial_he4" => {
                if flag(get("set_uniform_initial_composition")) == Some(true) {
                    const TINY: f64 = 1.0e-15;
                    match real(get(name)) {
                        Some(x)
                            if x.is_finite()
                                && (x >= 0.0 || x.abs() <= TINY) =>
                        {
                            Some(Class::Honoured(format!(
                                "{x} for set_uniform_initial_composition \
                                 (adjust_xyz.f90:891-907)"
                            )))
                        }
                        _ => Some(refused(
                            name,
                            &format!("{name} must be finite and >= -1e-15"),
                        )),
                    }
                } else {
                    Some(Class::Inert(
                        "ignored unless set_uniform_initial_composition = \
                         .true. (star_job.defaults:692-693)",
                    ))
                }
            }
            "dump_missing_metals_into_heaviest"
                if flag(get("set_uniform_initial_composition"))
                    == Some(true) =>
            {
                match flag(get(name)) {
                    Some(b) => Some(Class::Honoured(format!(
                        "{b} for set_uniform_initial_composition \
                         (adjust_xyz.f90:1096-1149)"
                    ))),
                    None => Some(refused(
                        name,
                        "dump_missing_metals_into_heaviest must be logical",
                    )),
                }
            }
            "initial_zfracs" if !at_default(name) => {
                let on = |n: &str| flag(get(n)) == Some(true);
                let rsp_mode = is_rsp_mode(v);
                let rsp_flag = (on("change_rsp_flag")
                    || on("change_initial_rsp_flag"))
                    && on("new_rsp_flag");
                let z_raw = v.get(group, name, 1);
                let z =
                    z_raw.as_ref().map_or_else(String::new, |x| format!("{x:?}"));
                let pre_ms = on("create_pre_main_sequence_model");
                let init_model = on("create_initial_model");
                let uniform = on("set_uniform_initial_composition");
                let light_sum = if uniform {
                    Some(
                        real(get("initial_h1")).unwrap_or(-1.0)
                            + real(get("initial_h2")).unwrap_or(-1.0)
                            + real(get("initial_he3")).unwrap_or(-1.0)
                            + real(get("initial_he4")).unwrap_or(-1.0),
                    )
                } else {
                    None
                };
                Some(if rsp_flag {
                    refused(
                        name,
                        "RSP reads the metal fractions every step (rsp_eval_eos_and_kap.f90:91)",
                    )
                } else if (pre_ms || init_model || uniform || rsp_mode)
                    && matches!(z_raw, Some(ControlValue::Integer(0)))
                {
                    refused(
                        name,
                        "custom initial_zfracs = 0 is not implemented",
                    )
                } else if rsp_mode
                    && !matches!(z_raw, Some(ControlValue::Integer(1..=10)))
                {
                    refused(
                        name,
                        "initial_zfracs must be in 1..=10 for RSP",
                    )
                } else if rsp_mode {
                    Class::Honoured(format!(
                        "{z} for RSP (spyres-next-rsp)"
                    ))
                } else if uniform
                    && light_sum.is_some_and(|s| s.is_finite() && 1.0 - s >= 1.0e-8)
                    && !matches!(z_raw, Some(ControlValue::Integer(1..=10)))
                {
                    refused(
                        name,
                        "initial_zfracs must be in 1..=10 for non-zero metals",
                    )
                } else if uniform {
                    Class::Honoured(format!(
                        "mapped into UniformCompOverride.initial_zfracs = {z} \
                         (adjust_xyz.f90:891-907)"
                    ))
                } else if init_model {
                    Class::Honoured(format!(
                        "mapped into InitialModelSpec.initial_zfracs = {z} \
                         (init_initial_model)"
                    ))
                } else if pre_ms {
                    Class::Honoured(format!(
                        "mapped into PreMsSpec.pre_ms_initial_zfracs = {z} (init_prems)"
                    ))
                } else {
                    Class::Shortcut(format!(
                        "started from a saved state; the case asks for initial_zfracs = {z}, which MESA reads only when it builds a starting model (create_pre_ms, create_initial_model, set_uniform_initial_composition at run_star_support.f90:2198-2232) and for colour history columns"
                    ))
                })
            }
            "new_z" if !at_default(name) => Some(new_z(v)),
            "change_z" | "change_initial_z"
                if flag(v.get("star_job", name, 1)) == Some(true) =>
            {
                Some(Class::Honoured(format!(
                    "the metals of a loaded model scaled to new_Z = {} \
                     (set_z, adjust_xyz.f90:1223-1353; \
                     run_star_support.f90:2290-2298); other starts refuse it",
                    real(v.get("star_job", "new_z", 1))
                        .map_or_else(|| "?".to_owned(), |z| z.to_string())
                )))
            }
            "set_cumulative_energy_error_each_step_if_age_less_than" => {
                let age_yr = match real(get(name)) {
                    Some(x) if x.is_finite() => x,
                    _ => return Some(refused(name, "must be a finite real")),
                };
                let new_val = match v.get(
                    "star_job",
                    "new_cumulative_energy_error",
                    1,
                ) {
                    Some(raw) => match real(Some(raw)) {
                        Some(x) if x.is_finite() => x,
                        _ => {
                            return Some(refused(
                                "new_cumulative_energy_error",
                                "must be a finite real",
                            ));
                        }
                    },
                    None => 0.0,
                };
                cfg.reset_cum_e_err_below_age_yr =
                    (age_yr > 0.0).then_some((age_yr, new_val));
                Some(Class::Honoured(format!(
                    "resets cumulative_energy_error to {new_val} while star_age < {age_yr} yr (run_star_support.f90:636-640)"
                )))
            }
            "set_cumulative_energy_error_at_step" if !at_default(name) => {
                let limit = real(v.get("controls", "max_abs_rel_run_e_err", 1));
                let stop_off = limit.is_none_or(|x| x <= 0.0 || x >= 1e99);
                Some(if stop_off {
                    Class::Inert(
                        "resets logged cumulative_energy_error only; no stellar state change and max_abs_rel_run_E_err is off (run_star_support.f90:689-692, 2764-2767)",
                    )
                } else {
                    refused(
                        name,
                        "resets cumulative_energy_error, which the stop max_abs_rel_run_E_err tests (do_one_utils.f90:713, run_star_support.f90:689-692, 2764-2767)",
                    )
                })
            }
            "remove_surface_by_relax_to_star_cut"
            | "remove_surface_do_jrot"
            | "remove_surface_do_entropy"
            | "remove_surface_turn_off_energy_sources_and_sinks"
            | "timescale_for_relax_composition"
            | "timescale_for_relax_entropy"
            | "max_dt_for_relax_entropy"
            | "num_timescales_for_relax_entropy"
            | "max_steps_to_relax_entropy" => {
                let enabled = flag(v.get(
                    "star_job",
                    "remove_surface_by_relax_to_star_cut",
                    1,
                )) == Some(true);
                let mut scratch =
                    spyres_next_star::relax_profiles::StarCutControls::default(
                    );
                let cut = if enabled || !v.at_default("star_job", name, 1) {
                    cfg.star_cut.get_or_insert_with(
                        spyres_next_star::relax_profiles::StarCutControls::default,
                    )
                } else {
                    &mut scratch
                };
                let val = v.get("star_job", name, 1);
                match name {
                    "remove_surface_by_relax_to_star_cut" => {
                        match flag(val) {
                            Some(b) => {
                                cut.enabled = b;
                                Some(Class::Honoured(format!(
                                    "do_relax_to_star_cut enabled={b} \
                                     (remove_shells.f90:1024-1404)"
                                )))
                            }
                            None => Some(refused(name, "must be a logical")),
                        }
                    }
                    "remove_surface_do_jrot" => match flag(val) {
                        Some(b) => {
                            cut.do_jrot = b;
                            Some(Class::Honoured(format!(
                                "do_relax_to_star_cut do_jrot={b} \
                                 (remove_shells.f90:1032)"
                            )))
                        }
                        None => Some(refused(name, "must be a logical")),
                    },
                    "remove_surface_do_entropy" => match flag(val) {
                        Some(b) => {
                            cut.do_entropy = b;
                            Some(Class::Honoured(format!(
                                "do_relax_to_star_cut do_entropy={b} \
                                 (remove_shells.f90:1033)"
                            )))
                        }
                        None => Some(refused(name, "must be a logical")),
                    },
                    "remove_surface_turn_off_energy_sources_and_sinks" => {
                        match flag(val) {
                            Some(b) => {
                                cut.turn_off_energy_sources_and_sinks = b;
                                Some(Class::Honoured(format!(
                                    "do_relax_to_star_cut \
                                     turn_off_energy_sources_and_sinks={b} \
                                     (remove_shells.f90:1034,1316-1319)"
                                )))
                            }
                            None => Some(refused(name, "must be a logical")),
                        }
                    }
                    "timescale_for_relax_composition" => match real(val) {
                        Some(x) if x.is_finite() => {
                            cut.timescale_for_relax_composition = x;
                            Some(Class::Honoured(format!(
                                "do_relax_composition timescale={x:e} s \
                                 (relax.f90:459-463,530-539)"
                            )))
                        }
                        _ => Some(refused(name, "must be a finite real")),
                    },
                    "timescale_for_relax_entropy" => match real(val) {
                        Some(x) if x.is_finite() && x > 0.0 => {
                            cut.timescale_for_relax_entropy = x;
                            Some(Class::Honoured(format!(
                                "do_relax_entropy timescale={x:e} yr \
                                 (relax.f90:870,943)"
                            )))
                        }
                        _ => Some(refused(name, "must be finite and > 0")),
                    },
                    "max_dt_for_relax_entropy" => match real(val) {
                        Some(x) if x.is_finite() && x > 0.0 => {
                            cut.max_dt_for_relax_entropy = x;
                            Some(Class::Honoured(format!(
                                "do_relax_entropy max_dt={x:e} yr \
                                 (relax.f90:756-757)"
                            )))
                        }
                        _ => Some(refused(name, "must be finite and > 0")),
                    },
                    "num_timescales_for_relax_entropy" => match real(val) {
                        Some(x) if x.is_finite() && x >= 0.0 => {
                            cut.num_timescales_for_relax_entropy = x;
                            Some(Class::Honoured(format!(
                                "do_relax_entropy num_timescales={x:e} \
                                 (relax.f90:870)"
                            )))
                        }
                        _ => Some(refused(name, "must be finite and >= 0")),
                    },
                    _ => match real(val) {
                        #[allow(clippy::cast_possible_truncation)]
                        Some(x) if x.is_finite() && x > 0.0 => {
                            cut.max_steps_to_relax_entropy = x as i64;
                            Some(Class::Honoured(format!(
                                "do_relax_entropy max_steps={} \
                                 (remove_shells.f90:1347)",
                                cut.max_steps_to_relax_entropy
                            )))
                        }
                        _ => Some(refused(name, "must be finite and > 0")),
                    },
                }
            }
            n if PRE_MS_MAPPED_KEYS.contains(&n) => Some(Class::Borrowed(
                "pre-MS start: mapped into init_prems::PreMsSpec".to_owned(),
            )),
            n if PRE_MS_RADIATIVE_CORE_THRESHOLDS.contains(&n) => {
                let rad_core_on =
                    flag(get("create_pre_main_sequence_model")) == Some(true)
                        && flag(get("pre_ms_relax_to_start_radiative_core"))
                            != Some(false);
                if !rad_core_on {
                    Some(Class::Inert(
                        "read only when create_pre_main_sequence_model = .true. \
                         and pre_ms_relax_to_start_radiative_core = .true. \
                         (init.f90:1102, relax.f90:3442-3523)",
                    ))
                } else if at_default(name) {
                    Some(Class::Borrowed(
                        "pre-MS radiative-core threshold at MESA's default \
                         (PreMsRelax::mesa uses MESA defaults)"
                            .to_owned(),
                    ))
                } else {
                    Some(refused(
                        name,
                        "custom pre_ms radiative-core threshold is not wired \
                         into PreMsRelax (relax_ops.rs uses MESA defaults)",
                    ))
                }
            }
            n if START_ONLY.contains(&n) => {
                Some(Class::Borrowed(
                    "start state: the case's start (its saved model, or the frozen engine's capture)"
                        .to_owned(),
                ))
            }
            _ => at_default(name).then(|| {
                Class::Borrowed(
                    "at MESA's default (frozen data and start state)"
                        .to_owned(),
                )
            }),
        };
    }
    // &controls.
    if !at_default(name) {
        if let Some(c) = solver_and_switch_controls(name, v) {
            return Some(c);
        }
    }
    let winds = !text(v.get(group, "cool_wind_rgb_scheme", 1)).is_empty()
        || !text(v.get(group, "cool_wind_agb_scheme", 1)).is_empty()
        || !text(v.get(group, "hot_wind_scheme", 1)).is_empty();
    // Whether the star's mass can change in the run: a wind scheme, a
    // non-zero `mass_change`, or a `use_other_*` hook that sets the mass
    // rate. MESA forms `eps_mdot` after every mass change
    // (`evolve.f90:590-597`), scaled by `eps_mdot_factor`
    // (`eps_mdot.f90:666`); only `relax_mass` and `relax_mass_scale` turn it
    // off, for their own steps (`relax.f90:178-194`, `:2240-2254`).
    let mass_changes = winds
        || real(v.get(group, "mass_change", 1)).is_some_and(|m| m != 0.0)
        || ["use_other_wind", "use_other_adjust_mdot"]
            .iter()
            .any(|k| flag(v.get(group, k, 1)) == Some(true));
    let remesh = flag(v.get(group, "okay_to_remesh", 1)) != Some(false);
    let class = match name {
        "gold2_solver_iters_timestep_limit" => Class::Inert(
            "dead control in MESA 26.4.1: declared in controls.defaults:9348,9389 and copied in ctrls_io.f90:371,1967,3678, read nowhere else (#2356)",
        ),
        "max_q_for_k_below_const_q" => Class::Inert(
            "overwritten unconditionally by mold_o_mnew before read in MESA 26.4.1 (adjust_mass.f90:657,688,700)",
        ),
        "min_q_for_k_below_const_q"
        | "max_logt_for_k_below_const_q"
        | "min_q_for_k_const_mass"
        | "max_q_for_k_const_mass"
        | "max_logt_for_k_const_mass" => match real(get(name)) {
            Some(x) if x.is_finite() => {
                match name {
                    "min_q_for_k_below_const_q" => {
                        cfg.adjust_mass.min_q_for_k_below_const_q = x;
                    }
                    "max_logt_for_k_below_const_q" => {
                        cfg.adjust_mass.max_logt_for_k_below_const_q = x;
                    }
                    "min_q_for_k_const_mass" => {
                        cfg.adjust_mass.min_q_for_k_const_mass = x;
                    }
                    "max_q_for_k_const_mass" => {
                        cfg.adjust_mass.max_q_for_k_const_mass = x;
                    }
                    _ => {
                        cfg.adjust_mass.max_logt_for_k_const_mass = x;
                    }
                }
                Class::Honoured(format!(
                    "three-region mass-adjustment bound {name} = {x:e} \
                     (wind_mesh::AdjustMassControls; adjust_mass.f90:692-721)"
                ))
            }
            _ => refused(name, "must be a finite real number"),
        },
        "mass_change_full_on_dt" | "mass_change_full_off_dt"
            if !winds && !at_default(name) =>
        {
            Class::Inert(
                "read only inside if (using_wind_scheme_mdot) (winds.f90:194-214); no wind scheme is set",
            )
        }
        "num_cells_for_smooth_brunt_b" | "threshold_for_smooth_brunt_b" => {
            if name == "num_cells_for_smooth_brunt_b" {
                if let Some(n) = real(get(name)) {
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss
                    )]
                    {
                        cfg.brunt_b_smoothing.num_cells = n.max(0.0) as usize;
                    }
                }
            } else if let Some(t) = real(get(name)) {
                cfg.brunt_b_smoothing.threshold = t;
            }
            Class::Inert(
                "smooths brunt_B (brunt.f90:96-104), which feeds only brunt_N2 and the outputs built on it (history and profile columns, delta_Pg, the convective time scales); overshoot_brunt_B_max reads the unsmoothed brunt_B",
            )
        }
        "energy_eqn_option" => {
            match text(get(name)).as_str() {
                "dedt" => {
                    cfg.start_energy = spyres_next_star::recipe::StartEnergy::Held;
                    cfg.energy_form = spyres_next_star::physics::EnergyForm::TotalEnergy;
                    cfg.time_centered_local_work = false;
                    Class::Honoured(
                        "MESA's dedt total-energy form (hydro_energy.f90:102-112), start energy held"
                            .to_owned(),
                    )
                }
                "eps_grav" => {
                    cfg.energy_form = spyres_next_star::physics::EnergyForm::LocalWork;
                    cfg.accrete_total_energy = false;
                    Class::Honoured(
                        "departure (#2336): EnergyForm::LocalWork (-De/Dt - P D(1/rho)/Dt) instead of MESA do_std_eps_grav"
                            .to_owned(),
                    )
                }
                _ => refused(
                    name,
                    "supported energy_eqn_option values are 'dedt' and 'eps_grav'",
                ),
            }
        }
        // MESA turns velocity time centring on at model
        // `steps_before_use_velocity_time_centering` when that is >= 0
        // (`evolve.f90:386-389`); off, the work and the luminosity of the
        // energy equation take end-of-step values (`P_theta = L_theta = 1`,
        // `hydro_energy.f90:105-111, 200-208, 660-666`), as the engine does.
        "steps_before_use_velocity_time_centering" => {
            if real(get(name))? < 0.0 {
                Class::Honoured(
                    "no velocity time centring: end-of-step pressure and luminosity in the energy equation"
                        .to_owned(),
                )
            } else {
                refused(name, "velocity time centring is not implemented")
            }
        }
        "include_p_in_velocity_time_centering"
        | "include_l_in_velocity_time_centering"
        | "include_mlt_in_velocity_time_centering"
        | "p_theta_for_velocity_time_centering"
        | "l_theta_for_velocity_time_centering"
        | "max_logt_for_include_p_and_l_in_velocity_time_centering"
        | "use_p_d_1_div_rho_form_of_work_when_time_centering_velocity" => {
            if real(v.get(group, "steps_before_use_velocity_time_centering", 1))? < 0.0 {
                Class::Inert("acts only with velocity time centring, which is off (steps_before_use_velocity_time_centering < 0)")
            } else {
                refused(name, "velocity time centring is not implemented")
            }
        }
        // Read by the eps_grav form of the energy equation and the eps_grav
        // outputs (`eps_grav.f90:145-187`); the dedt form does not use them
        // (`hydro_energy.f90:102-111`).
        "use_time_centered_eps_grav" => {
            let opt = text(v.get(group, "energy_eqn_option", 1));
            if opt == "dedt" {
                Class::Inert("read only by the eps_grav form of the energy equation and the eps_grav outputs; the case uses dedt")
            } else if opt == "eps_grav" {
                match flag(get(name)) {
                    Some(b) => {
                        cfg.time_centered_local_work = b;
                        Class::Honoured(format!(
                            "departure (#2336): EnergyForm::LocalWork time-centred pressure = {b} (not do_std_eps_grav)"
                        ))
                    }
                    None => refused(name, "use_time_centered_eps_grav must be logical"),
                }
            } else {
                refused(name, "supported energy_eqn_option values are 'dedt' and 'eps_grav'")
            }
        }
        "include_composition_in_eps_grav" => {
            let opt = text(v.get(group, "energy_eqn_option", 1));
            if opt == "dedt" {
                Class::Inert("read only by the eps_grav form of the energy equation and the eps_grav outputs; the case uses dedt")
            } else if opt == "eps_grav" {
                match flag(get(name)) {
                    Some(b) => {
                        cfg.start_energy = if b {
                            spyres_next_star::recipe::StartEnergy::Held
                        } else {
                            spyres_next_star::recipe::StartEnergy::TrialComposition
                        };
                        Class::Honoured(if b {
                            "departure (#2336): LocalWork start energy held at old composition".to_owned()
                        } else {
                            "departure (#2336): LocalWork start energy re-evaluated at trial composition".to_owned()
                        })
                    }
                    None => refused(name, "include_composition_in_eps_grav must be logical"),
                }
            } else {
                refused(name, "supported energy_eqn_option values are 'dedt' and 'eps_grav'")
            }
        }
        "eps_grav_factor" => {
            let opt = text(v.get(group, "energy_eqn_option", 1));
            if opt == "dedt" {
                Class::Inert("read only by the eps_grav form of the energy equation and the eps_grav outputs; the case uses dedt")
            } else if opt == "eps_grav" {
                match real(get(name)) {
                    Some(1.0) => Class::Honoured(
                        "eps_grav_factor = 1.0 (unscaled LocalWork)".to_owned(),
                    ),
                    _ => refused(name, "eps_grav_factor != 1.0 is not supported"),
                }
            } else {
                refused(name, "supported energy_eqn_option values are 'dedt' and 'eps_grav'")
            }
        }
        // The limits on a Newton iterate (`solver_support.f90:1138-1182,
        // 1320-1360`): MESA rejects the try (and retries the step) when an
        // iterate leaves them; the engine's solver does not test them.
        "hydro_mtx_max_allowed_logt"
        | "hydro_mtx_max_allowed_logrho"
        | "hydro_mtx_min_allowed_logt"
        | "hydro_mtx_min_allowed_logrho"
        | "min_logt_for_hydro_mtx_max_allowed"
        | "hydro_mtx_max_allowed_abs_dlogt"
        | "hydro_mtx_max_allowed_abs_dlogrho" => {
            if !at_default(name) {
                refused(name, "the limits on a Newton iterate are not applied")
            } else if name.contains("abs_dlog") {
                Class::AtDefault("a change of more than 99 dex in one try, never met")
            } else {
                Class::Shortcut(format!(
                    "at MESA's default, not applied: MESA rejects a try whose iterate has log T > 12, log rho > 12, log T < 1 or log rho < -100 (the upper two only above min_logT_for_hydro_mtx_max_allowed = -1d99) and retries the step (solver_support.f90:1156-1167, 1325-1349); the engine's solver does not test the iterate ({name})"
                ))
            }
        }
        "no_dedt_form_during_relax" => match flag(get(name)) {
            Some(true) => Class::Inert(
                "at MESA's default .true. (relax uses eps_grav form, \
                 hydro_energy.f90:400-403)",
            ),
            Some(false) => refused(
                name,
                "no_dedt_form_during_relax = .false. is not wired from inlists \
                 (engine relaxes default to eps_grav form; hydro_energy.f90:400-403)",
            ),
            None => refused(name, "must be logical"),
        },
        "use_pvsc_art_visc" => {
            if flag(get(name)) == Some(false) {
                Class::Honoured("no artificial viscosity".to_owned())
            } else {
                refused(name, "artificial viscosity is not implemented")
            }
        }
        "mlt_pturb_factor" => {
            match real(get(name)) {
                Some(x) if x.is_finite() && x >= 0.0 => {
                    cfg.mlt_pturb_factor = x;
                    if x == 0.0 {
                        Class::Honoured("no MLT turbulent pressure".to_owned())
                    } else {
                        Class::Honoured(format!(
                            "MLT turbulent pressure with factor {x} using held mlt_vc_old (hydro_momentum.f90:232-245, hydro_energy.f90:757-762,862-866)"
                        ))
                    }
                }
                _ => refused(name, "must be a finite real >= 0"),
            }
        }
        "include_mlt_pturb_in_thermodynamic_gradients" => {
            match flag(get(name)) {
                Some(b) => {
                    cfg.include_mlt_pturb_in_thermodynamic_gradients = b;
                    Class::Honoured(format!(
                        "include_mlt_Pturb_in_thermodynamic_gradients = {b} (star_utils.f90:3953-3958, turb_support.f90:246-248, hydro_temperature.f90:413-420)"
                    ))
                }
                None => refused(name, "must be logical"),
            }
        }
        "alt_scale_height_flag" => {
            if flag(get(name)) == Some(true) {
                Class::Honoured(
                    "H_P = min(P / (rho g), sqrt(P / G) / rho), as the MLT takes it".to_owned(),
                )
            } else {
                refused(name, "the MLT always caps H_P by sqrt(P / G) / rho")
            }
        }
        "use_dprad_dm_form_of_t_gradient_eqn" => {
            if flag(get(name)) == Some(false) {
                Class::Honoured(
                    "temperature-gradient row (T_{k-1} - T_k) / T_face + grad_T dP_hse / P_face (hydro_temperature.f90:270-283)".to_owned(),
                )
            } else {
                refused(name, "the dPrad/dm form of the temperature-gradient row is not implemented")
            }
        }
        "use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn" => {
            if flag(get(name)) == Some(false) {
                Class::Honoured(
                    "temperature-gradient row from the MLT grad_T and the hydrostatic dln P/dm (hydro_temperature.f90:270-283)".to_owned(),
                )
            } else {
                refused(name, "the actual-gradient form of the temperature-gradient row is not implemented")
            }
        }
        "max_logt_for_net" => {
            let v = real(get(name))?;
            if v > 0.0 {
                Class::NotReached {
                    key: name.to_owned(),
                    why: "the network does not take T at max_logT_for_net above it (star/private/net.f90:189-193)".to_owned(),
                    reach: Reach::MaxLogTAbove(v),
                }
            } else {
                Class::Honoured("off at this value (star/private/net.f90:189)".to_owned())
            }
        }
        "max_abar_for_burning" => {
            let v = real(get(name))?;
            cfg.max_abar_for_burning = v;
            Class::Honoured(format!(
                "cells with abar > {v} are not burned (star/private/net.f90:180-181), in the split burn too (departure from MESA, #2384)"
            ))
        }
        "fe56ec_fake_factor" | "min_t_for_fe56ec_fake_factor" => {
            let v = real(get(name))?;
            if name == "fe56ec_fake_factor" {
                cfg.fe56ec.0 = v;
            } else {
                cfg.fe56ec.1 = v;
            }
            Class::Honoured(format!(
                "{v}: the fake Fe56 electron captures a star sets on its network (net.f90:747-748), taken by the structure, the composition and the split burn"
            ))
        }
        "max_safe_logt_for_rates" => {
            let v = real(get(name))?;
            cfg.max_safe_logt_for_rates = v;
            Class::Honoured(format!(
                "tabulated rates of both network kinds taken at log T {v} above it, with no temperature derivative (rates/private/rates_support.f90:96-100, 135-137); above the table's top, log T 10.30103, the rates fail as MESA's do (:104-107)"
            ))
        }
        "warn_rates_for_high_temp" => Class::Inert(
            "prints a warning when rates are truncated (rates/private/rates_support.f90:90-93)",
        ),
        "net_logtcut_lo" | "net_logtcut_lim" => {
            let v = real(get(name))?;
            let i = usize::from(name == "net_logtcut_lim");
            cfg.net_log_tcut[i] = v;
            Class::Honoured(if v > 0.0 {
                format!("strong-rate cut at log T {v} (star/private/net.f90:741)")
            } else {
                format!("{v}: no strong-rate cut, as MESA's star passes it (star/private/net.f90:741)")
            })
        }
        "mixing_length_alpha" => {
            let a = real(get(name))?;
            cfg.conv.alpha = a;
            Class::Honoured(format!("alpha {a}"))
        }
        "mlt_option" => mlt_option(v, cfg, tdc)?,
        n if OP_MONO_CONTROLS.contains(&n) => op_mono_control(n, v, cfg)?,
        "steps_before_use_tdc" => {
            let n = steps_before_use_tdc(v);
            if n <= 0 {
                const OFF: &str = "acts only when positive (evolve.f90:390)";
                return Some(if at_default(name) {
                    Class::AtDefault(OFF)
                } else {
                    Class::Inert(OFF)
                });
            }
            if !tdc {
                return Some(refused(
                    name,
                    "time-dependent convection is turned off (STAR_TDC=0)",
                ));
            }
            cfg.steps_before_use_tdc = n.unsigned_abs();
            Class::Honoured(format!(
                "'Cox' in steps from a model below {n}, TDC after, chosen once per step (evolve.f90:390-396): the step that makes model m takes TDC when m - 1 >= {n}; the 'Cox' steps keep their speeds for the first TDC step (turb_info.f90:266)"
            ))
        }
        // With TDC turned off they are classed as before it (unread).
        n if tdc && TDC.contains(&n) => tdc_control(n, v)?,
        "henyey_mlt_nu_param" => {
            let nu = real(get(name))?;
            if nu > 0.0 {
                cfg.conv.henyey_nu = nu;
                Class::Honoured(format!("Henyey nu {nu}"))
            } else {
                refused(name, "Henyey nu must be > 0")
            }
        }
        "henyey_mlt_y_param" => {
            let y = real(get(name))?;
            if y > 0.0 {
                cfg.conv.henyey_y = y;
                Class::Honoured(format!("Henyey y {y}"))
            } else {
                refused(name, "Henyey y must be > 0")
            }
        }
        n if n == "do_element_diffusion"
            || n == "do_diffusion_heating"
            || n == "do_wd_sedimentation_heating"
            || n == "d_mix_ignore_diffusion"
            || n == "cgs_thermal_diffusion_eta_full_on"
            || n == "cgs_thermal_diffusion_eta_full_off"
            || n == "use_other_diffusion"
            || n == "use_other_diffusion_factor"
            || n == "use_other_diffusion_coefficients"
            || n == "min_xa_for_wd_sedimentation_heating"
            || n == "eps_wd_sedimentation_factor"
            || (n.starts_with("diffusion_") && n != "diffusion_dt_limit_extra") =>
        {
            diffusion(n, v, cfg)?
        }
        n if OVERSHOOT.contains(&n) => overshoot(n, v, cfg),
        n if PREDICTIVE.contains(&n) => predictive(v, cfg),
        "use_ledoux_criterion"
        | "num_cells_for_smooth_gradl_composition_term"
        | "threshold_for_smooth_gradl_composition_term"
        | "alpha_semiconvection"
        | "semiconvection_option"
        | "thermohaline_coeff"
        | "thermohaline_option"
        | "remove_small_d_limit" => ledoux(name, v, cfg)?,
        "remove_mixing_glitches"
        | "okay_to_remove_mixing_singleton"
        | "clip_d_limit"
        | "min_convective_gap"
        | "min_thermohaline_gap"
        | "min_thermohaline_dropout"
        | "max_dropout_gradl_sub_grada"
        | "min_semiconvection_gap"
        | "remove_embedded_semiconvection" => glitches(name, v, cfg)?,
        // `set_min_D_mix` is also read by MESA's dX timestep limit, so its
        // line is the limits' (`mesa_limits`); the floor reads it here.
        "set_min_d_mix"
        | "min_d_mix"
        | "mass_lower_limit_for_min_d_mix"
        | "mass_upper_limit_for_min_d_mix"
        | "min_center_ye_for_min_d_mix" => min_d_mix(name, v, cfg)?,
        "t_mix_limit" => {
            let t = real(get(name))?;
            cfg.t_mix_limit = t;
            Class::Honoured(if t > 0.0 {
                format!(
                    "the convective envelope below T = {t:e} K mixed to the \
                     surface (do_mix_envelope, mix_info.f90:1344-1384)"
                )
            } else {
                "off, MESA's default (mix_info.f90:1353)".to_owned()
            })
        }
        "prune_bad_cz_min_hp_height" => {
            let h = real(get(name))?;
            if !h.is_finite() || h < 0.0 {
                refused(name, "must be finite and non-negative")
            } else {
                cfg.prune_bad_cz_min_hp_height = h;
                Class::Honoured(if h > 0.0 {
                    format!(
                        "prune convective zones thinner than {h} Hp without \
                         burning (mix_info.f90:675-690)"
                    )
                } else {
                    "off, MESA's default".to_owned()
                })
            }
        }
        "prune_bad_cz_min_log_eps_nuc" => {
            let e = real(get(name))?;
            if !e.is_finite() {
                refused(name, "must be finite")
            } else {
                cfg.prune_bad_cz_min_log_eps_nuc = e;
                Class::Honoured(format!(
                    "prune_bad_cz_min_log_eps_nuc = {e} (mix_info.f90:676-679)"
                ))
            }
        }
        "mlt_make_surface_no_mixing" => {
            cfg.surface_no_mixing = flag(get(name))?;
            Class::Honoured(if cfg.surface_no_mixing {
                "the surface face does not mix (turb_info.f90:138-141)"
            } else {
                "off, MESA's default"
            }
            .to_owned())
        }
        "use_simple_es_for_kap" => {
            let on = flag(get(name))?;
            cfg.simple_es_kap = on;
            Class::Honoured(if on {
                "the opacity is electron scattering alone, 0.2 (1 + X) with zero derivatives (kap_support.f90:302-306)"
            } else {
                "off, MESA's default"
            }
            .to_owned())
        }
        "use_momentum_outer_bc" => {
            let on = flag(get(name))?;
            let u_asked = flag(v.get("star_job", "change_u_flag", 1))
                == Some(true)
                || flag(v.get("star_job", "change_initial_u_flag", 1))
                    == Some(true);
            let u_on = (u_asked
                && flag(v.get("star_job", "new_u_flag", 1)) == Some(true))
                || (!u_asked && v.start_has_u());
            let t_tau = text(v.get("controls", "atm_option", 1)) == "T_tau";
            if !on {
                cfg.momentum_outer_bc = false;
                Class::Honoured("off, MESA's default (hydro_eqns.f90:782)".to_owned())
            } else if u_on {
                cfg.momentum_outer_bc = true;
                Class::Honoured(
                    "do_surf_Riemann_dudt_eqn at surface face with u_flag (hydro_eqns.f90:1076, hydro_riemann.f90:52-58)".to_owned(),
                )
            } else if !t_tau {
                refused(
                    name,
                    "use_momentum_outer_BC is currently supported only with atm_option = 'T_tau'",
                )
            } else {
                cfg.momentum_outer_bc = true;
                Class::Honoured(
                    "do_surf_momentum_eqn at surface face without P half-cell offset; T_bc keeps half-cell offset (hydro_eqns.f90:782-794, hydro_momentum.f90:38-55)".to_owned(),
                )
            }
        }
        "use_t_tau_gradr_factor" => {
            let on = flag(get(name))?;
            let t_tau = text(v.get("controls", "atm_option", 1)) == "T_tau";
            if on && !t_tau {
                // MESA reads atm_T_tau_relation for it under any
                // atmosphere (`hydro_vars.f90:586-597`); the engine keeps
                // the relation on the T_tau boundary.
                refused(
                    name,
                    "use_T_tau_gradr_factor is implemented only under atm_option 'T_tau'",
                )
            } else {
                cfg.t_tau_gradr_factor = on;
                Class::Honoured(if on {
                    "the radiative gradient of each face times 1 + dq/dtau of \
                     the T(tau) relation at the face's optical depth \
                     (hydro_vars.f90:586-597)"
                } else {
                    "off, MESA's default"
                }
                .to_owned())
            }
        }
        "okay_to_remesh" => {
            cfg.remesh = remesh;
            cfg.remesh_once = false;
            Class::Honoured(if remesh { "remesh every step" } else { "no remeshing" }.to_owned())
        }
        "use_split_merge_amr" => {
            let on = flag(get(name))?;
            cfg.amr.use_split_merge_amr = on;
            Class::Honoured(if on {
                "split-merge AMR enabled (adjust_mesh_split_merge.f90)"
            } else {
                "off at its default (evolve.f90:1975)"
            }
            .to_owned())
        }
        "relax_dlnz" | "relax_dy" => {
            let x = real(get(name))?;
            if x.is_finite() && x > 0.0 {
                Class::Honoured(format!(
                    "{name} = {x:e} (relax.f90:3536, 3704)"
                ))
            } else {
                refused(name, "must be finite and > 0")
            }
        }
        "split_merge_amr_log_zoning" => {
            let on = flag(get(name))?;
            cfg.amr.split_merge_amr_log_zoning = on;
            Class::Honoured(format!("split_merge_amr_log_zoning = {on}"))
        }
        "split_merge_amr_logtau_zoning" => {
            let on = flag(get(name))?;
            cfg.amr.split_merge_amr_logtau_zoning = on;
            Class::Honoured(format!("split_merge_amr_logtau_zoning = {on}"))
        }
        "split_merge_amr_dq_min" => {
            let c = real(get(name))?;
            if c.is_finite() && c > 0.0 {
                cfg.amr.split_merge_amr_dq_min = c;
                Class::Honoured(format!("split_merge_amr_dq_min = {c:e}"))
            } else {
                refused(name, "must be finite and > 0")
            }
        }
        "merge_amr_du_div_cs_limit_only_for_compression" => {
            let on = flag(get(name))?;
            cfg.amr.merge_amr_du_div_cs_limit_only_for_compression = on;
            Class::Honoured(format!(
                "merge_amr_du_div_cs_limit_only_for_compression = {on}"
            ))
        }
        "split_merge_amr_nz_baseline" => {
            let raw = real(get(name))?;
            if raw.is_finite() && raw >= 1.0 {
                #[allow(clippy::cast_possible_truncation)]
                let n = raw.round() as i64;
                cfg.amr.split_merge_amr_nz_baseline = n;
                Class::Honoured(format!("split_merge_amr_nz_baseline = {n}"))
            } else {
                refused(name, "must be >= 1")
            }
        }
        "split_merge_amr_max_iters" => {
            let raw = real(get(name))?;
            if raw.is_finite() && raw >= 0.0 {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let n = raw.round() as usize;
                cfg.amr.split_merge_amr_max_iters = n;
                Class::Honoured(format!("split_merge_amr_max_iters = {n}"))
            } else {
                refused(name, "must be >= 0")
            }
        }
        "split_merge_amr_maxlong" => {
            let c = real(get(name))?;
            if c.is_finite() && c > 0.0 {
                cfg.amr.split_merge_amr_max_long = c;
                Class::Honoured(format!("split_merge_amr_MaxLong = {c}"))
            } else {
                refused(name, "must be finite and > 0")
            }
        }
        "split_merge_amr_maxshort" => {
            let c = real(get(name))?;
            if c.is_finite() && c > 0.0 {
                cfg.amr.split_merge_amr_max_short = c;
                Class::Honoured(format!("split_merge_amr_MaxShort = {c}"))
            } else {
                refused(name, "must be finite and > 0")
            }
        }
        "split_merge_amr_hybrid_zoning" => {
            let on = flag(get(name))?;
            cfg.amr.split_merge_amr_hybrid_zoning = on;
            Class::Honoured(format!("split_merge_amr_hybrid_zoning = {on}"))
        }
        "split_merge_amr_r_core_cm" => {
            let r = real(get(name))?;
            if r.is_finite() && r >= 0.0 {
                cfg.amr.split_merge_amr_r_core_cm = r;
                Class::Honoured(format!("split_merge_amr_r_core_cm = {r:e}"))
            } else {
                refused(name, "must be finite and >= 0")
            }
        }
        "split_merge_amr_nz_r_core" => {
            let raw = real(get(name))?;
            if raw.is_finite() && raw >= 0.0 {
                #[allow(clippy::cast_possible_truncation)]
                let n = raw.round() as i64;
                cfg.amr.split_merge_amr_nz_r_core = n;
                Class::Honoured(format!("split_merge_amr_nz_r_core = {n}"))
            } else {
                refused(name, "must be finite and >= 0")
            }
        }
        "split_merge_amr_okay_to_split_nz" => {
            let on = flag(get(name))?;
            cfg.amr.split_merge_amr_okay_to_split_nz = on;
            Class::Honoured(format!("split_merge_amr_okay_to_split_nz = {on}"))
        }
        "split_merge_amr_avoid_repeated_remesh" => {
            let on = flag(get(name))?;
            cfg.amr.split_merge_amr_avoid_repeated_remesh = on;
            Class::Honoured(format!(
                "split_merge_amr_avoid_repeated_remesh = {on}"
            ))
        }
        "merge_amr_max_abs_du_div_cs" => {
            let c = real(get(name))?;
            if c.is_finite() {
                cfg.amr.merge_amr_max_abs_du_div_cs = c;
                Class::Honoured(format!("merge_amr_max_abs_du_div_cs = {c}"))
            } else {
                refused(name, "must be finite")
            }
        }
        "mesh_delta_coeff" => {
            let c = real(get(name))?;
            cfg.mesh_delta_coeff = c;
            Class::Honoured(format!("mesh_delta_coeff {c}"))
        }
        "min_dq" => {
            let c = real(get(name))?;
            cfg.mesh_min_dq = c;
            Class::Honoured(format!(
                "no new cell below {c:e} of the star, MESA's floor in pick_next_dq (mesh_plan.f90:1052, 1075; adjust_mesh.f90:280)"
            ))
        }
        "min_dq_for_xa_convective" => {
            let c = real(get(name))?;
            if !c.is_finite() {
                return Some(refused(name, "must be finite"));
            }
            cfg.mesh_min_dq_for_xa = c;
            Class::Honoured(if c > 0.0 {
                format!(
                    "composition floor {c:e} in gradr > grada cells (mesh_plan.f90:643-649)"
                )
            } else {
                "off at <= 0; all cells use min_dq_for_xa (mesh_plan.f90:643-649)"
                    .to_owned()
            })
        }
        "mesh_ok_to_merge" => {
            cfg.mesh_ops.1 = flag(get(name)) != Some(false);
            Class::Honoured("merges as set".to_owned())
        }
        "xa_function_species" | "xa_function_weight" | "xa_function_param" => {
            xa_functions(v, remesh, cfg)
        }
        "max_dq" => {
            let c = real(get(name))?;
            // MESA stops on `max_dq < min_dq` (mesh_plan.f90:104-107).
            let min_dq = real(get("min_dq")).unwrap_or(1e-14);
            if c < min_dq {
                refused(name, "below min_dq, which MESA stops on (mesh_plan.f90:104-107)")
            } else {
                cfg.mesh_max_dq = c;
                Class::Honoured(format!(
                    "no new cell above {c:e} of the star times mesh_delta_coeff (adjust_mesh.f90:280; mesh_plan.f90:554, 683)"
                ))
            }
        }
        "mesh_max_allowed_ratio" | "p_function_weight" => {
            if v.set_elements(group, name).iter().all(|k| v.at_default(group, name, *k))
                && at_default(name)
            {
                Class::Honoured("the remesher's value (MESA's default)".to_owned())
            } else {
                refused(name, "the remesher holds MESA's default")
            }
        }
        "t_function1_weight" => {
            let w = real(get(name))?;
            if !w.is_finite() || w < 0.0 {
                refused(name, "must be finite and non-negative")
            } else {
                cfg.mesh_t_weight = w;
                Class::Honoured(format!(
                    "remesher log10(T) weight T_function1_weight = {w}"
                ))
            }
        }
        "mesh_min_dlnr" => {
            let x = real(get(name))?;
            if x.is_finite() && x >= 0.0 {
                cfg.mesh_min_dlnr = x;
                Class::Honoured(format!(
                    "mesh_min_dlnR = {x:e} (mesh_plan.f90:511, 833)"
                ))
            } else {
                refused(name, "must be finite and >= 0")
            }
        }
        "restore_mesh_on_retry" => {
            let on = flag(get(name))?;
            cfg.restore_mesh_on_retry = on;
            Class::Honoured(format!(
                "restore_mesh_on_retry = {on} (evolve.f90:1971-1972, 2192)"
            ))
        }
        "num_steps_to_hold_mesh_after_retry" => {
            let Some(n) =
                int_val(get(name)).and_then(|x| u64::try_from(x).ok())
            else {
                return Some(refused(name, "expected non-negative integer"));
            };
            cfg.num_steps_to_hold_mesh_after_retry = n;
            Class::Honoured(format!(
                "num_steps_to_hold_mesh_after_retry = {n} (evolve.f90:1971-1972)"
            ))
        }
        "surface_avg_abundance_dq" => {
            let x = real(get(name))?;
            if x.is_finite() && x > 0.0 && x <= 1.0 {
                cfg.report.surface_avg_abundance_dq = x;
                Class::Honoured(format!(
                    "surface_avg_abundance_dq = {x:e} (star_utils.f90:3626)"
                ))
            } else {
                refused(name, "must be finite and in (0, 1]")
            }
        }
        "center_avg_value_dq" => {
            let x = real(get(name))?;
            if x.is_finite() && x > 0.0 && x <= 1.0 {
                cfg.report.center_avg_value_dq = x;
                Class::Honoured(format!(
                    "center_avg_value_dq = {x:e} (report.f90:125, star_utils.f90:3644)"
                ))
            } else {
                refused(name, "must be finite and in (0, 1]")
            }
        }
        "include_l_in_correction_limits" => {
            let on = flag(get(name))?;
            cfg.include_l_in_correction_limits = on;
            Class::Honoured(if on {
                "luminosity included in Newton correction norm and max"
                    .to_owned()
            } else {
                "luminosity excluded from Newton correction norm and max"
                    .to_owned()
            })
        }
        "merge_if_dlnr_too_small" if remesh => {
            cfg.mesh_merge_if_dlnr_too_small = flag(get(name))?;
            Class::Honoured(
                "a cell thinner than mesh_min_dlnR in ln r, or an innermost \
                 cell that close to the centre, merges with the cell below \
                 (mesh_plan.f90:831-837)"
                    .to_owned(),
            )
        }
        "max_center_cell_dq" | "max_surface_cell_dq" if remesh => {
            let q = real(get(name))?;
            if name == "max_surface_cell_dq" {
                cfg.mesh_cell_limits.0 = Some(q);
            } else {
                cfg.mesh_cell_limits.1 = Some(q);
            }
            // Approximated: the limit caps a target, and the planner acts on
            // it only through the ratio grade, splits above 1.5 targets and
            // merges; MESA's plan sets the first cell to min(1, sqrt(min_dq))
            // and grows the next 20 at most tenfold (mesh_plan.f90:1036-1042),
            // and the remesher leaves one outer and two inner cells alone.
            Class::Shortcut(format!(
                "approximated: the remesher's target of the {} cell is at most {q:e} of the star times mesh_delta_coeff (mesh_plan.f90:151, 633, 698), acting only through the ratio grade, splits and merges; MESA's first-cell and growth rules (mesh_plan.f90:1036-1042) are not transcribed and the remesher leaves one outer and two inner cells alone",
                if name == "max_surface_cell_dq" { "outermost" } else { "innermost" }
            ))
        }
        "convective_bdy_weight"
        | "convective_bdy_dq_limit"
        | "convective_bdy_min_dt_yrs" => conv_bdy_mesh(name, v, cfg, remesh)?,
        "mesh_delta_coeff_for_hight" | "logt_max_for_standard_mesh_delta_coeff"
        | "logt_min_for_hight_mesh_delta_coeff"
            if remesh =>
        {
            high_t_mesh(v, cfg)?
        }
        "mesh_delta_coeff_for_hight" | "logt_max_for_standard_mesh_delta_coeff"
        | "logt_min_for_hight_mesh_delta_coeff" => {
            Class::Inert("okay_to_remesh = .false.: no remeshing reads it")
        }
        "rti_a"
        | "rti_b"
        | "rti_c"
        | "rti_d"
        | "rti_c_x0_frac"
        | "rti_c_x_factor"
        | "rti_max_alpha"
        | "rti_min_dm_behind_shock_for_full_on"
        | "rti_dm_for_center_eta_nondecreasing"
        | "rti_energy_floor"
        | "rti_d_mix_floor"
        | "rti_min_m_for_d_mix_floor"
        | "rti_log_max_boost"
        | "rti_m_full_boost"
        | "rti_m_no_boost"
        | "rti_smooth_mass"
        | "rti_smooth_fraction"
        | "alpha_rti_diffusion_factor"
        | "dudt_rti_diffusion_factor"
        | "dedt_rti_diffusion_factor"
        | "dlnddt_rti_diffusion_factor"
        | "composition_rti_diffusion_factor"
        | "alpha_rti_src_max_q"
        | "alpha_rti_src_min_q"
        | "alpha_rti_src_min_v_div_cs" => {
            let x = real(get(name))?;
            let r = &mut cfg.rti;
            match name {
                "rti_a" => r.a = x,
                "rti_b" => r.b = x,
                "rti_c" => r.c = x,
                "rti_d" => r.d = x,
                "rti_c_x0_frac" => r.c_x0_frac = x,
                "rti_c_x_factor" => r.c_x_factor = x,
                "rti_max_alpha" => r.max_alpha = x,
                "rti_min_dm_behind_shock_for_full_on" => {
                    r.min_dm_behind_shock_for_full_on = x;
                }
                "rti_dm_for_center_eta_nondecreasing" => {
                    r.dm_for_center_eta_nondecreasing = x;
                }
                "rti_energy_floor" => r.energy_floor = x,
                "rti_d_mix_floor" => r.d_mix_floor = x,
                "rti_min_m_for_d_mix_floor" => r.min_m_for_d_mix_floor = x,
                "rti_log_max_boost" => r.log_max_boost = x,
                "rti_m_full_boost" => r.m_full_boost = x,
                "rti_m_no_boost" => r.m_no_boost = x,
                "rti_smooth_mass" => r.smooth_mass = x,
                "rti_smooth_fraction" => r.smooth_fraction = x,
                "alpha_rti_diffusion_factor" => r.alpha_diffusion_factor = x,
                "dudt_rti_diffusion_factor" => r.dudt_diffusion_factor = x,
                "dedt_rti_diffusion_factor" => r.dedt_diffusion_factor = x,
                "dlnddt_rti_diffusion_factor" => r.dlnddt_diffusion_factor = x,
                "composition_rti_diffusion_factor" => {
                    r.composition_diffusion_factor = x;
                }
                "alpha_rti_src_max_q" => r.alpha_src_max_q = x,
                "alpha_rti_src_min_q" => r.alpha_src_min_q = x,
                _ => r.alpha_src_min_v_div_cs = x,
            }
            Class::Honoured(format!(
                "{name} = {x:e} (hydro_alpha_rti_eqns.f90, mix_info.f90:1958-2305)"
            ))
        }
        "rti_smooth_iterations" => match get(name) {
            Some(ControlValue::Integer(i)) if i >= 0 => {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                {
                    cfg.rti.smooth_iterations = i as usize;
                }
                Class::Honoured(format!(
                    "RTI_smooth_iterations = {i} (mix_info.f90:2182)"
                ))
            }
            _ => refused(name, "RTI_smooth_iterations must be integer >= 0"),
        },
        n if remesh
            && (BURN_FACTORS.contains(&n) || BURN_SHARED.contains(&n)) =>
        {
            mesh_burn(n, v, cfg)
        }
        n if remesh && LOGX_CONTROLS.contains(&n) => mesh_logx(n, v, cfg),
        "sig_term_limit" => {
            let s = real(get(name))?;
            cfg.sig_term_limit = s;
            Class::Honoured(format!("mixing coefficient cap {s:e}"))
        }
        "sig_min_factor_for_high_tcenter"
        | "tcenter_min_for_sig_min_factor_full_on"
        | "tcenter_max_for_sig_min_factor_full_off"
        | "max_delta_m_to_bdy_for_sig_min_factor"
        | "delta_m_upper_for_sig_min_factor"
        | "delta_m_lower_for_sig_min_factor" => {
            let x = real(get(name))?;
            let l = &mut cfg.sig_limit;
            match name {
                "sig_min_factor_for_high_tcenter" => l.factor = x,
                "tcenter_min_for_sig_min_factor_full_on" => l.full_on = x,
                "tcenter_max_for_sig_min_factor_full_off" => l.full_off = x,
                "max_delta_m_to_bdy_for_sig_min_factor" => {
                    l.max_delta_m_to_bdy = x;
                }
                "delta_m_upper_for_sig_min_factor" => l.delta_m_upper = x,
                _ => l.delta_m_lower = x,
            }
            Class::Honoured(format!(
                "{x:e} in MESA's second limit on the mixing coefficients, \
                 on above Tcenter_max_for_sig_min_factor_full_off \
                 (mix_info.f90:1447-1557)"
            ))
        }
        "conv_core_gap_dq_limit" => {
            let g = real(get(name))?;
            cfg.conv_core_gap_dq_limit = g;
            Class::Honoured(format!(
                "gap {g:e} of the history's mass_conv_core when it follows the mixing table (core_definition; report.f90:456-475)"
            ))
        }
        "relax_max_number_retries" => {
            let n = real(get(name))?;
            if !n.is_finite() {
                return Some(refused(name, "must be finite"));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                cfg.relax_max_number_retries = (n >= 0.0).then_some(n as u64);
            }
            Class::Honoured(
                "relax retry cap; no limit below 0 (relax.f90:3990)".to_owned(),
            )
        }
        "max_number_retries" => {
            let n = real(get(name))?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                cfg.max_number_retries = (n >= 0.0).then_some(n as u64);
            }
            Class::Honoured(
                "the run ends when its retries pass it; no limit below 0 \
                 (evolve.f90:2259-2264)"
                    .to_owned(),
            )
        }
        "max_model_number" => {
            let n = real(get(name))?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                stops.max_model_number = (n >= 0.0).then_some(n as u64);
            }
            Class::Honoured("stop at this model number".to_owned())
        }
        "min_timestep_limit" => {
            let m = real(get(name))?;
            cfg.min_dt_s = m;
            Class::Honoured(format!(
                "smallest step {m:e} s: the run stops before a step below it and when a try at or below it fails (evolve.f90:1845, 2240)"
            ))
        }
        "log_l_upper_limit" => {
            let l = real(get(name))?;
            cfg.log_l_upper_limit = l;
            Class::Honoured("stop above this log L".to_owned())
        }
        // Classed once per pair, on the limit; the species is read with
        // it.
        "xa_central_lower_limit" => central_limits(v, cfg, true),
        "xa_central_upper_limit" => central_limits(v, cfg, false),
        "xa_central_lower_limit_species" | "xa_central_upper_limit_species" => {
            Class::Honoured("read with its limit".to_owned())
        }
        "star_species_mass_min_limit" => species_mass_limit(v, cfg, true),
        "star_species_mass_max_limit" => species_mass_limit(v, cfg, false),
        "star_species_mass_min_limit_iso" | "star_species_mass_max_limit_iso" => {
            // The limit's rule adds it, also when the case leaves the
            // limit at 0.
            Class::Honoured("read with its limit".to_owned())
        }
        "when_to_stop_rtol" | "when_to_stop_atol" => {
            let x = real(get(name))?;
            if name == "when_to_stop_rtol" {
                cfg.stops.rtol = x;
            } else {
                cfg.stops.atol = x;
            }
            Class::Honoured("compare_to_target: a stop farther from its limit than the tolerances redoes the try with half the step (do_one_utils.f90:1427-1446)".to_owned())
        }
        "stop_near_zams" => {
            if flag(get(name))? {
                let l = real(get("lnuc_div_l_zams_limit"))?;
                table_push(cfg, name, l)
            } else {
                Class::Honoured("off".to_owned())
            }
        }
        "stop_at_phase_tp_agb"
        | "stop_at_phase_c_burn"
        | "stop_at_phase_ne_burn"
        | "stop_at_phase_o_burn" => {
            if flag(get(name))? {
                table_push(cfg, name, 1.0)
            } else {
                Class::Honoured("off".to_owned())
            }
        }
        "lnuc_div_l_zams_limit" => Class::Honoured("read with stop_near_zams".to_owned()),
        "max_abs_rel_run_e_err" => {
            let l = real(get(name))?;
            if l > 0.0 {
                cfg.energy_check = true;
            }
            match table_push(cfg, name, l) {
                Class::Honoured(_) if l > 0.0 => Class::Honoured(format!(
                    "stop when |sum over steps of |E_end - E_start - dt (L_nuc - L_nu - L_surf)|| / E_total exceeds it (do_one_utils.f90:713, evolve.f90:1356-1361); the error is the energy check's total-energy balance, which turns the check on (do_one_utils.f90:{})",
                    stop_line(name)
                )),
                c => c,
            }
        }
        n if table_stop(n) => {
            if at_default(n) {
                return Some(Class::AtDefault("a stop condition, off at its default"));
            }
            table_push(cfg, n, real(get(n))?)
        }
        n if super::winds::KEYS.contains(&n) => super::winds::classify(n, v, cfg),
        "cool_wind_full_on_t" | "hot_wind_full_on_t" => {
            let cool = real(v.get(group, "cool_wind_full_on_t", 1))?;
            let hot = real(v.get(group, "hot_wind_full_on_t", 1))?;
            if hot < cool {
                refused(
                    "hot_wind_full_on_t",
                    "hot_wind_full_on_t must be >= cool_wind_full_on_t",
                )
            } else {
                cfg.cool_wind_full_on_t = cool;
                cfg.winds.cool_wind_full_on_t = cool;
                cfg.winds.hot_wind_full_on_t = hot;
                Class::Honoured(format!(
                    "cool wind blend over Teff {cool}..{hot} K"
                ))
            }
        }
        // Without the term the compression heat of the added matter is
        // counted as luminosity, which then follows the step (#2205).
        "eps_mdot_factor" if !mass_changes => Class::Inert(
            "the star's mass never changes, so eps_mdot is 0 whatever the factor (eps_mdot.f90:494-678)",
        ),
        "eps_mdot_factor" => {
            let Some(val) = real(get(name)) else {
                return Some(refused(
                    name,
                    "eps_mdot_factor must be a finite number",
                ));
            };
            if !val.is_finite() {
                refused(name, "eps_mdot_factor must be finite")
            } else if val == 0.0 {
                cfg.eps_mdot_factor = 0.0;
                Class::Honoured("no mass-change energy term".to_owned())
            } else if !matches!(
                text(v.get(group, "energy_eqn_option", 1)).as_str(),
                "dedt" | "eps_grav"
            ) {
                refused(
                    name,
                    "eps_mdot_factor != 0 requires energy_eqn_option = 'dedt' or 'eps_grav'",
                )
            } else {
                cfg.eps_mdot_factor = val;
                cfg.wind_mass_rule =
                    spyres_next_star::wind_mesh::WindMassRule::MesaThreeRegion;
                Class::Honoured(format!(
                    "mass-change energy term (eps_mdot_factor = {val}) via three-region wind mesh"
                ))
            }
        }
        "eps_mdot_leak_frac_factor" => {
            let Some(val) = real(get(name)) else {
                return Some(refused(
                    name,
                    "eps_mdot_leak_frac_factor must be a finite number >= 0",
                ));
            };
            if !val.is_finite() || val < 0.0 {
                refused(
                    name,
                    "eps_mdot_leak_frac_factor must be finite and >= 0",
                )
            } else {
                cfg.eps_mdot_leak_frac_factor = val;
                Class::Honoured(format!(
                    "eps_mdot radiative leakage fraction scale ({val})"
                ))
            }
        }
        "atm_option" | "atm_t_tau_relation" | "atm_t_tau_opacity"
        | "pextra_factor" | "atm_t_tau_errtol" | "atm_t_tau_max_iters"
        | "atm_t_tau_max_steps" | "atm_table" | "atm_off_table_option"
        | "atm_irradiated_opacity" | "atm_irradiated_t_eq"
        | "atm_irradiated_kap_v" | "atm_irradiated_kap_v_div_kap_th"
        | "atm_irradiated_p_surf" | "atm_irradiated_errtol"
        | "atm_irradiated_max_iters" => {
            atmosphere(v, cfg, name)?
        }
        "use_gold_tolerances" | "use_gold2_tolerances" => {
            Class::Shortcut(NEWTON_STOP_TEXT.to_owned())
        }
        "do_starspots" | "fspot" | "xspot" => {
            let get = |n: &str| v.get("controls", n, 1);
            let Some(on) = flag(get("do_starspots")) else {
                return Some(refused("do_starspots", "must be a logical value"));
            };
            if !on {
                if name == "do_starspots" {
                    Class::Honoured("starspots off".to_owned())
                } else {
                    Class::Inert(
                        "read only under do_starspots, which is off \
                         (star/private/starspots.f90:41-102)",
                    )
                }
            } else {
                let Some(fspot) = real(get("fspot")) else {
                    return Some(refused(
                        "fspot",
                        "must be a real value in [0, 1]",
                    ));
                };
                let Some(xspot) = real(get("xspot")) else {
                    return Some(refused(
                        "xspot",
                        "must be a real value in [0.5, 1]",
                    ));
                };
                if !(fspot.is_finite() && (0.0..=1.0).contains(&fspot)) {
                    return Some(refused(
                        "fspot",
                        "must be finite and in [0.0, 1.0]",
                    ));
                }
                if !(xspot.is_finite() && (0.5..=1.0).contains(&xspot)) {
                    return Some(refused(
                        "xspot",
                        "must be finite and in [0.5, 1.0]",
                    ));
                }
                cfg.do_starspots = true;
                cfg.fspot = fspot;
                cfg.xspot = xspot;
                Class::Honoured(format!(
                    "MESA's starspots (fspot={fspot}, xspot={xspot}; \
                     star/private/starspots.f90:41-102)"
                ))
            }
        }
        n if NEWTON_STOP.contains(&n) => {
            Class::Shortcut(NEWTON_STOP_TEXT.to_owned())
        }
        n if NEWTON_ITERATION.contains(&n) => {
            Class::Shortcut(NEWTON_ITERATION_TEXT.to_owned())
        }
        n if STEP_RULES.iter().any(|(m, _, _)| *m == n) => {
            let &(_, default, why) =
                STEP_RULES.iter().find(|(m, _, _)| *m == n)?;
            let val = real(get(n))?;
            #[allow(clippy::float_cmp)]
            if val == default {
                Class::Shortcut(why.to_owned())
            } else if n == "redo_limit" && val < 0.0 {
                Class::Shortcut(format!("unlimited redos ({n} = {val}); {why}"))
            } else {
                refused(n, &format!("set by the case; {why}"))
            }
        }
        "eps_nuc_factor" => {
            // `net.f90:365-372`, and with `dxdt_nuc_factor` also `0` the
            // network is skipped (`net.f90:59`, `:180`).
            cfg.eps_nuc_factor = real(get(name))?;
            Class::Honoured(format!(
                "applied to eps_nuc, its partials and categories \
                 (net.f90:365-372): {}",
                cfg.eps_nuc_factor
            ))
        }
        "non_nuc_neu_factor" => {
            // `neu.f90:67`, `:106`, `micro.f90:227`.
            cfg.non_nuc_neu_factor = real(get(name))?;
            Class::Honoured(format!(
                "applied to the thermal neutrino loss; none at or below 0 \
                 (neu.f90:67, :106): {}",
                cfg.non_nuc_neu_factor
            ))
        }
        n if UNIT_FACTORS.contains(&n) => {
            #[allow(clippy::float_cmp)]
            if real(get(n))? == 1.0 {
                Class::Honoured("a factor of 1: none applied".to_owned())
            } else {
                refused(n, "the engine applies no such factor")
            }
        }
        n if OFF_SWITCHES.iter().any(|(m, _)| *m == n) => {
            let at = OFF_SWITCHES.iter().find(|(m, _)| *m == n)?.1;
            if flag(get(n)) == Some(false) {
                Class::Honoured(format!("off, as the engine ({at})"))
            } else {
                refused(n, &format!("not implemented ({at})"))
            }
        }
        "use_fixed_vsurf_outer_bc" => {
            if flag(get(name)) == Some(true) {
                let vf = match real(v.get("controls", "fixed_vsurf", 1)) {
                    Some(x) if x.is_finite() => x,
                    _ => {
                        return Some(refused(
                            "fixed_vsurf",
                            "must be a finite real",
                        ));
                    }
                };
                cfg.riemann.fixed_vsurf = Some(vf);
                Class::Honoured(format!(
                    "fixed_vsurf outer BC = {vf:e} cm/s (hydro_eqns.f90:1103-1122)"
                ))
            } else {
                cfg.riemann.fixed_vsurf = None;
                Class::AtDefault("use_fixed_vsurf_outer_bc is off")
            }
        }
        "fixed_vsurf" => {
            if flag(v.get("controls", "use_fixed_vsurf_outer_bc", 1))
                == Some(true)
            {
                Class::Honoured(
                    "read with use_fixed_vsurf_outer_bc (hydro_eqns.f90:1103-1122)"
                        .to_owned(),
                )
            } else {
                Class::AtDefault("use_fixed_vsurf_outer_bc is off")
            }
        }
        "screening_mode" => {
            let mode = text(get(name));
            if mode.eq_ignore_ascii_case("chugunov") {
                cfg.screening_mode = spyres_next_net::ScreeningMode::Chugunov;
                Class::Honoured("Chugunov screening (net.f90)".to_owned())
            } else if mode.eq_ignore_ascii_case("extended") {
                cfg.screening_mode = spyres_next_net::ScreeningMode::Extended;
                Class::Honoured(
                    "Extended screening (Graboske et al. 1973 / Alastuey & Jancovici 1978, screen5.f90)"
                        .to_owned(),
                )
            } else {
                refused(
                    name,
                    &format!("unsupported screening_mode '{mode}' (supported: chugunov, extended)"),
                )
            }
        }
        "max_num_merge_cells" => {
            #[allow(clippy::float_cmp)]
            if real(get(name))? == 2.0 {
                Class::Honoured("cells merge in pairs (adjust_mesh.f90:284-285)".to_owned())
            } else {
                refused(name, "the remesher merges pairs of cells")
            }
        }
        "max_num_merge_surface_cells" => {
            let n = real(get(name))?;
            if n.is_finite() && n >= 1.0 && n.fract() == 0.0 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = n as usize;
                cfg.mesh_max_num_merge_surface_cells = k;
                Class::Honoured(format!(
                    "max_num_merge_surface_cells = {k} (mesa_plan.rs; adjust_mesh.f90:285)"
                ))
            } else {
                refused(name, "must be a positive integer")
            }
        }
        "min_surface_cell_dq" => {
            let x = real(get(name))?;
            if x.is_finite() && x >= 0.0 {
                cfg.mesh_min_surface_cell_dq = Some(x);
                Class::Honoured(format!(
                    "min_surface_cell_dq = {x:e} (mesa_plan.rs; mesh_plan.f90:633)"
                ))
            } else {
                refused(name, "must be finite and >= 0")
            }
        }
        "max_conv_vel_div_csound" => {
            let x = real(get(name))?;
            if x.is_finite() && x >= 0.0 {
                cfg.conv_vel_cap.0 = x;
                Class::Honoured(format!(
                    "max_conv_vel_div_csound = {x:e} (turb_support.f90:271-278)"
                ))
            } else {
                refused(name, "must be finite and >= 0")
            }
        }
        "max_conv_vel_div_csound_maxq" => {
            let x = real(get(name))?;
            if x.is_finite() {
                cfg.conv_vel_cap.1 = x;
                Class::Honoured(format!(
                    "max_conv_vel_div_csound_maxq = {x:e} (turb_support.f90:271-278)"
                ))
            } else {
                refused(name, "must be finite")
            }
        }
        "retry_for_v_above_clight" => {
            let Some(on) = flag(get(name)) else {
                return Some(refused(name, "expected a logical"));
            };
            cfg.retry_for_v_above_clight = on;
            Class::Honoured(format!(
                "retry_for_v_above_clight = {on} (do_one_utils.f90:726-736)"
            ))
        }
        "ignore_min_corr_coeff_for_scale_max_correction" => {
            if flag(get(name)).is_none() {
                return Some(refused(name, "expected a logical"));
            }
            if at_default("scale_max_correction") {
                Class::Inert(
                    "acts only when scale_max_correction caps a correction (star_solver.f90:398-413); scale_max_correction is at default 1e99",
                )
            } else {
                Class::Shortcut(
                    "ignore_min_corr_coeff_for_scale_max_correction: our solver uses trust-region damping with max_newton_iterations = 25 without scale_max_correction or min_corr_coeff capping (star_solver.f90:398-413)".to_owned(),
                )
            }
        }
        "mesh_adjust_get_t_from_e" => {
            if flag(get(name)) == Some(true) {
                Class::Honoured("T of a remapped cell solved from its energy (mesh_adjust.f90:1393)".to_owned())
            } else {
                refused(name, "the remap always solves T from the energy")
            }
        }
        "max_rel_delta_ie_for_mesh_total_energy_balance" => {
            let cap = real(get(name))?;
            cfg.mesh_max_rel_delta_ie = cap;
            Class::Honoured(format!(
                "the remap keeps e + pe of split and merged cells, correcting e by at most {cap:e} of it (mesh_adjust.f90:1430, 1474), in the total-energy form; the local form ignores it. Open difference: MESA keeps the averaged ln T in cells with eta >= -1e-6 (mesh_adjust.f90:38, 1403), we solve T from the energy in every cell"
            ))
        }
        "set_rho_to_dm_div_dv" => Class::Shortcut(
            "rho is the solved unknown, consistent with dm/dV to the Newton tolerance: the largest |ln(rho dV/dm)| over every model is 2.5e-5, 6.8e-6, 4.4e-6 on timing, 1.3M, 16M, and 1.4e-7, 5.6e-7 on timing, 1.3M with newton_target ten times tighter (16M's 7.0e-5 in the surface cell is the rounding of the stored ln r, bound 5.6e-5); MESA resets rho = dm/dV at the start of each step (evolve.f90:1854). Honoured after each relax_core change, where the faces keep the old cell volumes and the cell masses fall, so the reset is not a no-op (relax.f90:2616-2636)".to_owned(),
        ),
        "op_split_burn" => {
            let on = flag(get(name)) == Some(true);
            cfg.op_split_burn_min_t = if on {
                real(get("op_split_burn_min_t")).or(Some(2e9))
            } else {
                None
            };
            Class::Shortcut(format!(
                "burning split from the structure solve (run notes: composition); MESA couples it in one Newton solve when op_split_burn is false and splits only above op_split_burn_min_T when true (struct_burn_mix.f90){}",
                if on {
                    "; while a start cell is hotter than op_split_burn_min_T the delta_lgL_* limits stop the run, since MESA's burning powers there come from the split burn (net.f90:160-162, hydro_vars.f90:157-162), which is not passed to the limits"
                } else {
                    ""
                }
            ))
        }
        "max_delta_x_for_merge" => {
            let c = real(get(name))?;
            cfg.mesh_max_delta_x_for_merge = c;
            Class::Shortcut(format!(
                "honoured by MESA's planner (STAR_MESH_PLANNER=mesa) as {c}, with the same dominant species and no convective boundary (mesh_plan.f90:790-797); and by MESA's merge decision on the default planner (STAR_MESH_MESA=1); the default planner's own merge rule allows a composition difference of at most 0.01"
            ))
        }
        "min_dq_for_xa" => {
            let c = real(get(name))?;
            if !c.is_finite() {
                return Some(refused(name, "must be finite"));
            }
            cfg.mesh_mesa_min_dq_for_xa = c;
            // Acts in the smooth planner only when `min_dq_for_xa` differs
            // from MESA's default (`1e-14`) — naming `1e-14` still gets our
            // `min_dq_for_xa_convective` (`1e-6`).
            let active = !v.at_default("controls", name, 1);
            cfg.mesh_mesa_min_dq_for_xa_active = active;
            let conv_off = real(get("min_dq_for_xa_convective"))
                .is_some_and(|mc| mc <= 0.0);
            if active || conv_off {
                Class::Honoured(format!(
                    "composition floor {c:e} outside gradr > grada (and in all cells when min_dq_for_xa_convective <= 0) in both the smooth and MESA planners (mesh_plan.f90:643-649)"
                ))
            } else {
                Class::Shortcut(format!(
                    "honoured by MESA's planner (STAR_MESH_PLANNER=mesa) as {c} outside gradr > grada (mesh_plan.f90:643-649); at MESA's default (1e-14), even if named in the inlist, the smooth planner keeps min_dq_for_xa_convective (default 1e-6) everywhere unless min_dq_for_xa differs from 1e-14 or min_dq_for_xa_convective <= 0"
                ))
            }
        }
        "remesh_max_allowed_logt" => {
            let t = real(get(name))?;
            if t < 1e2 {
                Class::NotReached {
                    key: name.to_owned(),
                    why: "MESA skips remeshing above it (adjust_mesh.f90:89-93)".to_owned(),
                    reach: Reach::MaxLogTAbove(t),
                }
            } else {
                Class::Honoured("off at 100 or more (adjust_mesh.f90:89)".to_owned())
            }
        }
        "max_allowed_nz" => {
            let n = real(get(name))?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let limit = if n > 0.0 { n as usize } else { 0 };
            cfg.mesh_max_allowed_nz = limit;
            Class::Honoured(if limit > 0 {
                format!("a plan above {limit} cells stops the run with an error while it is planned (mesh_plan.f90:405, 917; adjust_mesh.f90:288-298)")
            } else {
                "off at 0 or less (mesh_plan.f90:405)".to_owned()
            })
        }
        "initial_mass" | "initial_z" | "initial_y" | "initial_he3" => Class::Borrowed(
            "start state: the case's start (its saved model, or the frozen engine's capture)".to_owned(),
        ),
        "inject_until_reach_model_with_total_energy"
        | "base_of_inject_extra_ergs_sec"
        | "total_mass_for_inject_extra_ergs_sec"
        | "start_time_for_inject_extra_ergs_sec"
        | "duration_for_inject_extra_ergs_sec"
        | "inject_extra_ergs_sec" => {
            let x = real(get(name))?;
            if !x.is_finite() {
                return Some(refused(name, "must be finite"));
            }
            match name {
                "inject_until_reach_model_with_total_energy" => {
                    cfg.extra_heat.target_total_energy = x;
                }
                "base_of_inject_extra_ergs_sec" => {
                    cfg.extra_heat.base_msun = x;
                }
                "total_mass_for_inject_extra_ergs_sec" => {
                    cfg.extra_heat.total_mass_msun = x;
                }
                "start_time_for_inject_extra_ergs_sec" => {
                    cfg.extra_heat.start_time_s = x;
                }
                "duration_for_inject_extra_ergs_sec" => {
                    cfg.extra_heat.duration_s = x;
                }
                _ => {
                    cfg.extra_heat.ergs_per_sec = x;
                }
            }
            Class::Honoured(format!(
                "{name} = {x:e} (check_for_extra_heat, evolve.f90:1692-1740)"
            ))
        }
        "corr_coeff_limit" => {
            let x = real(get(name))?;
            if x.is_finite() && x > 0.0 && x <= 1.0 {
                cfg.corr_coeff_limit = Some(x);
                Class::Honoured(format!(
                    "corr_coeff_limit = {x:e} (xa_limits.rs; solver_support.f90:680-706)"
                ))
            } else {
                refused(name, "must be in (0, 1]")
            }
        }
        "min_xa_hard_limit" => {
            let x = real(get(name))?;
            if x.is_finite() && x <= 0.0 {
                cfg.xa_limits.min_xa_hard_limit = x;
                Class::Honoured(format!(
                    "min_xa_hard_limit = {x:e} (star_utils.f90:3162, solver_support.f90:680,1384)"
                ))
            } else {
                refused(name, "must be finite and <= 0")
            }
        }
        n if XA_LIMITS.contains(&n) => {
            if at_default(n) {
                Class::Honoured("MESA's mass-fraction limits (xa_limits)".to_owned())
            } else {
                refused(n, "the composition solve holds MESA's default")
            }
        }
        n if STOPS_NOT_IMPLEMENTED.contains(&n) => {
            if v.set_elements(group, n).iter().all(|k| v.at_default(group, n, *k)) {
                return Some(Class::AtDefault("a stop condition, off at its default"));
            }
            refused(n, "stop condition not implemented (P11)")
        }
        _ => return None,
    };
    Some(class)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_star::physics::EnergyForm;
    use spyres_next_star::recipe::StartEnergy;
    use std::collections::HashMap;

    struct FakeValues(HashMap<(&'static str, &'static str), ControlValue>);

    impl Values for FakeValues {
        fn get(
            &self,
            group: &str,
            name: &str,
            _k: usize,
        ) -> Option<ControlValue> {
            self.0.get(&(group, name)).cloned()
        }

        fn at_default(&self, group: &str, name: &str, _k: usize) -> bool {
            !self.0.contains_key(&(group, name))
        }

        fn set_elements(&self, _group: &str, _name: &str) -> Vec<usize> {
            Vec::new()
        }
    }

    #[test]
    fn eps_grav_intake_maps_local_work_options_and_refuses_factor() {
        let mut map = HashMap::new();
        map.insert(
            ("controls", "energy_eqn_option"),
            ControlValue::String("eps_grav".to_owned()),
        );
        map.insert(
            ("controls", "use_time_centered_eps_grav"),
            ControlValue::Logical(true),
        );
        map.insert(
            ("controls", "include_composition_in_eps_grav"),
            ControlValue::Logical(false),
        );
        map.insert(("controls", "eps_grav_factor"), ControlValue::Float(1.0));
        let vals = FakeValues(map);
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let mut stops = CaseStops::default();

        for name in [
            "energy_eqn_option",
            "use_time_centered_eps_grav",
            "include_composition_in_eps_grav",
            "eps_grav_factor",
        ] {
            let cls =
                classify("controls", name, &vals, &mut cfg, &mut stops, false)
                    .expect("classified");
            assert!(
                matches!(cls, Class::Honoured(_)),
                "expected Honoured for {name}, got {cls:?}"
            );
        }
        assert_eq!(cfg.energy_form, EnergyForm::LocalWork);
        assert!(cfg.time_centered_local_work);
        assert_eq!(cfg.start_energy, StartEnergy::TrialComposition);
        assert!(!cfg.accrete_total_energy);

        let mut bad_map = vals.0.clone();
        bad_map.insert(
            ("controls", "include_composition_in_eps_grav"),
            ControlValue::Logical(true),
        );
        bad_map
            .insert(("controls", "eps_grav_factor"), ControlValue::Float(0.5));
        let bad_vals = FakeValues(bad_map);
        assert!(matches!(
            classify(
                "controls",
                "include_composition_in_eps_grav",
                &bad_vals,
                &mut cfg,
                &mut stops,
                false,
            ),
            Some(Class::Honoured(_))
        ));
        assert_eq!(cfg.start_energy, StartEnergy::Held);
        assert!(matches!(
            classify(
                "controls",
                "eps_grav_factor",
                &bad_vals,
                &mut cfg,
                &mut stops,
                false,
            ),
            Some(Class::Refused { .. })
        ));
        // `eps_mdot_factor != 0` is honoured for `eps_grav` as well as `dedt`
        // when winds are active.
        let mut mdot_map = vals.0.clone();
        mdot_map.insert(
            ("controls", "cool_wind_rgb_scheme"),
            ControlValue::String("Reimers".to_owned()),
        );
        mdot_map
            .insert(("controls", "eps_mdot_factor"), ControlValue::Float(1.0));
        let mdot_vals = FakeValues(mdot_map);
        let mdot_cls = classify(
            "controls",
            "eps_mdot_factor",
            &mdot_vals,
            &mut cfg,
            &mut stops,
            false,
        )
        .expect("classified");
        assert!(
            matches!(mdot_cls, Class::Honoured(_)),
            "expected Honoured for eps_mdot_factor with eps_grav, got {mdot_cls:?}"
        );
    }

    #[test]
    fn use_momentum_outer_bc_honoured_for_t_tau_and_u_flag() {
        let mut map = HashMap::new();
        map.insert(
            ("controls", "atm_option"),
            ControlValue::String("T_tau".to_owned()),
        );
        map.insert(
            ("controls", "use_momentum_outer_bc"),
            ControlValue::Logical(true),
        );
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let mut stops = CaseStops::default();
        let vals = FakeValues(map.clone());
        let cls = classify(
            "controls",
            "use_momentum_outer_bc",
            &vals,
            &mut cfg,
            &mut stops,
            false,
        )
        .expect("classified");
        assert!(matches!(cls, Class::Honoured(_)), "{cls:?}");
        assert!(cfg.momentum_outer_bc);

        // u_flag = .true. is now honoured with T_tau (direct surface P/T
        // residual from t_tau_surf_p_and_t_res, hydro_eqns.f90:782, 1076).
        let mut cfg_u = StarConfig::new("basic.net", 0.02, 2.0);
        let mut u_map = map.clone();
        u_map.insert(
            ("star_job", "change_initial_u_flag"),
            ControlValue::Logical(true),
        );
        u_map.insert(("star_job", "new_u_flag"), ControlValue::Logical(true));
        let u_vals = FakeValues(u_map);
        let cls_u = classify(
            "controls",
            "use_momentum_outer_bc",
            &u_vals,
            &mut cfg_u,
            &mut stops,
            false,
        )
        .expect("classified");
        assert!(matches!(cls_u, Class::Honoured(_)), "{cls_u:?}");
        assert!(cfg_u.momentum_outer_bc);

        // Non-T_tau atm_option must be refused explicitly.
        let mut g_map = map;
        g_map.insert(
            ("controls", "atm_option"),
            ControlValue::String("table".to_owned()),
        );
        let g_vals = FakeValues(g_map);
        let cls_g = classify(
            "controls",
            "use_momentum_outer_bc",
            &g_vals,
            &mut cfg,
            &mut stops,
            false,
        )
        .expect("classified");
        assert!(matches!(cls_g, Class::Refused { .. }), "{cls_g:?}");
    }

    #[test]
    fn min_dlnr_hold_mesh_avg_dq_min_xa_and_relax_retries_parse() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let mut stops = CaseStops::default();
        let mut map = HashMap::new();
        map.insert(
            ("controls", "t_function1_weight"),
            ControlValue::Float(175.0),
        );
        map.insert(("controls", "mesh_min_dlnr"), ControlValue::Float(1.0e-8));
        map.insert(
            ("controls", "restore_mesh_on_retry"),
            ControlValue::Logical(true),
        );
        map.insert(
            ("controls", "num_steps_to_hold_mesh_after_retry"),
            ControlValue::Integer(2),
        );
        map.insert(
            ("controls", "surface_avg_abundance_dq"),
            ControlValue::Float(1.0e-1),
        );
        map.insert(
            ("controls", "center_avg_value_dq"),
            ControlValue::Float(1.0e-13),
        );
        map.insert(
            ("controls", "relax_max_number_retries"),
            ControlValue::Integer(-1),
        );
        map.insert(
            ("controls", "min_xa_hard_limit"),
            ControlValue::Float(-5.0e-5),
        );
        let vals = FakeValues(map);
        for key in [
            "t_function1_weight",
            "mesh_min_dlnr",
            "restore_mesh_on_retry",
            "num_steps_to_hold_mesh_after_retry",
            "surface_avg_abundance_dq",
            "center_avg_value_dq",
            "relax_max_number_retries",
            "min_xa_hard_limit",
        ] {
            let cls =
                classify("controls", key, &vals, &mut cfg, &mut stops, false)
                    .expect("classified");
            assert!(matches!(cls, Class::Honoured(_)), "{key}: {cls:?}");
        }
        assert_eq!(cfg.mesh_t_weight, 175.0);
        assert_eq!(cfg.mesh_min_dlnr, 1.0e-8);
        assert!(cfg.restore_mesh_on_retry);
        assert_eq!(cfg.num_steps_to_hold_mesh_after_retry, 2);
        assert_eq!(cfg.report.surface_avg_abundance_dq, 1.0e-1);
        assert_eq!(cfg.report.center_avg_value_dq, 1.0e-13);
        assert_eq!(cfg.relax_max_number_retries, None);
        assert_eq!(cfg.xa_limits.min_xa_hard_limit, -5.0e-5);
    }
}

/// MESA's composition-gradient mesh controls (`num_mesh_logX = 9`,
/// `star_data_def.inc:372`, `adjust_mesh_support.f90:120-123, 179-211`).
const LOGX_CONTROLS: &[&str] = &[
    "mesh_logx_species",
    "mesh_logx_min_for_extra",
    "mesh_dlogx_dlogp_extra",
    "mesh_dlogx_dlogp_full_on",
    "mesh_dlogx_dlogp_full_off",
];

fn mesh_logx(name: &str, values: &dyn Values, cfg: &mut StarConfig) -> Class {
    let mut entries = Vec::new();
    for j in 1..=9 {
        let species = text(values.get("controls", "mesh_logx_species", j));
        let logx_min_for_extra =
            real(values.get("controls", "mesh_logx_min_for_extra", j))
                .unwrap_or(0.0);
        let extra = real(values.get("controls", "mesh_dlogx_dlogp_extra", j))
            .unwrap_or(0.0);
        let full_on =
            real(values.get("controls", "mesh_dlogx_dlogp_full_on", j))
                .unwrap_or(0.0);
        let full_off =
            real(values.get("controls", "mesh_dlogx_dlogp_full_off", j))
                .unwrap_or(0.0);
        if !species.is_empty() && extra > 0.0 && extra < 1.0 {
            entries.push(spyres_next_star::remesh::LogXFactor {
                species,
                logx_min_for_extra,
                extra,
                full_on,
                full_off,
            });
        }
    }
    let count = entries.len();
    cfg.mesh_logx = entries;
    if count > 0 {
        Class::Honoured(format!(
            "MESA's composition-gradient mesh factor ({name}; {count} active \
             slot(s), adjust_mesh_support.f90:179-211)"
        ))
    } else {
        Class::Honoured(
            "inactive (empty species or extra outside (0, 1))".to_owned(),
        )
    }
}
