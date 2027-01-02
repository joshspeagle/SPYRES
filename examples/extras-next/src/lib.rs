// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks of MESA `26.4.1` test cases for the `spyres` engine
//! (`#2225`).
//!
//! Each case whose `run_star_extras.f90` does more than MESA's template
//! has a [`StarHooks`] set here: its declaration says what the extras do
//! with every `x_*ctrl` entry the case sets and which outputs the run does
//! not write, and its hooks reproduce what the engine can call. The
//! declarations were written from a full reading of each file at MESA
//! `26.4.1`; each cites the upstream `file:line` of every read, and the
//! case intake refuses a declaration for any other version of the file
//! (by SHA-256).

#![forbid(unsafe_code)]

mod accreted_material_j;
mod adjust_net;
mod alpha;
mod ccsn_iip;
mod check_pulse_atm;
mod conductive_flame;
mod conv_core_cpm;
mod diffusion_smoothness;
mod dynamo_15m;
mod extended_cp;
mod gyre_in_mesa;
mod hb_2m;
mod hot_cool_wind;
mod make_co_wd;
mod make_env;
mod make_sdb;
mod ns_cgrav;
mod op_mono_check;
mod other_physics_hooks;
pub mod other_timestep_limit;
mod output_only;
mod own_check;
mod pisn;
mod ppisn;
mod pulses;
mod radiative_levitation;
mod redo;
mod relax_composition_j_entropy;
mod rotation;
mod rsp;
mod rsp_crossing;
mod rsp_gyre;
mod semiconvection_check;
pub mod simplex_solar_calibration;
mod stops;
mod t_tau_gradr;
mod thermohaline_1m;
pub mod tzo;
pub mod w2_hooks;
mod wd_acc_small_dm;
mod wd_diffusion_check;
mod xtra_coeff_os;

use std::fmt::Write as _;

use spyres_next_star::hooks::{ControlUse, Declaration, OtherUse, StarHooks};

pub use accreted_material_j::{
    accretor_adjust_mdot, check_accreted_j_step, AccretedMaterialJ,
};
pub use adjust_net::{AdjustNet, ADJUST_NET_DECL};
pub use alpha::HydrogenAlpha;
pub use ccsn_iip::{
    boxcar_smooth_xa, place_ni56_shell, CcsnIipHooks, CCSN_IIP_DECL,
};
pub use check_pulse_atm::CheckPulseAtm;
pub use conductive_flame::{
    build_isothermal_ball_state, flame_properties, ConductiveFlame,
    ConductiveFlameParams, CONDUCTIVE_FLAME_DECL,
};
pub use conv_core_cpm::ConvCoreCpm;
pub use diffusion_smoothness::{
    diffusion_smoothness_metrics, DiffusionSmoothness, SmoothnessMetrics,
    SMOOTHNESS_LIMIT, SMOOTHNESS_WINDOW,
};
pub use dynamo_15m::Dynamo15M;
pub use extended_cp::{
    extended_penetration_profile, peclet_gradt_fraction,
    ExtendedConvectivePenetration,
};
pub use gyre_in_mesa::{
    build_gyre_model, format_mode_row, mode_matches_target, GyreInMesa,
    GYRE_IN_MESA_DECL, GYRE_IN_MESA_RSG_DECL,
};
pub use hb_2m::Hb2m;
pub use hot_cool_wind::HotCoolWind;
pub use make_co_wd::{
    c12_c12_luminosity_lsun, MakeCoWd, C12_C12_CATEGORY, C_BURN_LIMIT_LSUN,
};
pub use make_env::MakeEnv;
pub use make_sdb::MakeSdb;
pub use ns_cgrav::TovGravity;
pub use op_mono_check::OpMonoCheck;
pub use other_physics_hooks::{
    eval_other_wind, eval_overshoot_dbl_exp, eval_xtrans_mesh_factor,
    OtherPhysicsHooks, OTHER_PHYSICS_HOOKS_DECL,
};
pub use output_only::{Declared, DECLARED};
pub use own_check::{evaluate_checks, RangeCheck};
pub use pisn::{gamma1_integral, Pisn};
pub use pulses::{C13Pocket, ONE_PULSE, THIRD_PULSE};
pub use radiative_levitation::{
    RadiativeLevitation, RADIATIVE_LEVITATION_DECL,
};
pub use redo::CheckRedo;
pub use relax_composition_j_entropy::RelaxCompositionJEntropy;
pub use rotation::{conserve_j_check, ConserveAngularMomentum};
pub use rsp::{RspCase, RspVerdict};
pub use rsp_crossing::{pchip_eval, RspCheck2ndCrossing, RSP_CHECK_2ND_DECL};
pub use rsp_gyre::{apply_gyre_modes, GyreModeData, RspGyre};
pub use semiconvection_check::SemiconvectionCheck;
pub use simplex_solar_calibration::{
    calc_solar_cs_rms, gradr_grada_mesh_fcn, parse_solar_csound_data,
    SimplexSolarHooks, SIMPLEX_SOLAR_DECL,
};
pub use stops::{
    has_ignited, rcrb_nzhi, signed_log, wd_aic_test, CburnInward,
    CepheidBlueLoop, InertPartStop, NovaBurst, RcrbStar, ShockStop, WdAic,
    WdAicCentre,
};
pub use t_tau_gradr::TTauGradr;
pub use thermohaline_1m::Thermohaline1M;
pub use tzo::{tzo_center_step, tzo_check_ns_mass, TzoHooks, TZO_DECL};
pub use w2_hooks::{
    eval_brott_wind, eval_magnetic_braking_torque, BrottWind, JdotLsCheck,
    MagneticBraking,
};
pub use wd_acc_small_dm::{check_accretion_profile, WdAccSmallDmCheck};
pub use wd_diffusion_check::WdDiffusionCheck;
pub use xtra_coeff_os::{OneSolarPreMsToWd, XtraCoeffOs};

/// The values of the case's `x_*ctrl` entries that hooks read, by intake
/// name (`x_ctrl(9)`), as the case intake reports them.
pub trait CaseValues {
    /// The value of `name` as text, `None` when the intake has no line
    /// for it.
    fn value(&self, name: &str) -> Option<String>;

    /// The case folder (beside the header inlist), if known.
    fn case_dir(&self) -> Option<&std::path::Path> {
        None
    }
}

/// The hook set of the case in directory `case` (the test-suite
/// directory name), built from its values; `None` when the case has none
/// here.
///
/// # Errors
/// When a value a hook reads cannot be parsed.
pub fn hooks_for(
    case: &str,
    values: &dyn CaseValues,
) -> Result<Option<Box<dyn StarHooks>>, String> {
    if let Some(h) = stops::for_case(case, values)? {
        return Ok(Some(h));
    }
    if case == "rsp_check_2nd_crossing" {
        return Ok(Some(Box::new(RspCheck2ndCrossing::from_values(values)?)));
    }
    if let Some(h) = rsp::for_case(case, values)? {
        return Ok(Some(h));
    }
    if case == "rsp_gyre" {
        return Ok(Some(Box::new(RspGyre::from_values(values)?)));
    }
    if case == "pisn" {
        return Ok(Some(Box::new(Pisn::from_values(values)?)));
    }
    if case == "1M_pre_ms_to_wd" {
        return Ok(Some(Box::new(OneSolarPreMsToWd::default())));
    }
    if case == "extended_convective_penetration" {
        return Ok(Some(Box::new(ExtendedConvectivePenetration::from_values(
            values,
        )?)));
    }
    if case == "make_co_wd" {
        return Ok(Some(Box::new(MakeCoWd::from_values(values)?)));
    }
    if case == "make_env" {
        return Ok(Some(Box::new(MakeEnv::from_values(values)?)));
    }
    if case == "make_sdb" {
        return Ok(Some(Box::new(MakeSdb::from_values(values)?)));
    }
    if let Some(h) = TovGravity::for_case(case) {
        return Ok(Some(Box::new(h)));
    }
    if case == "check_redo" {
        return Ok(Some(Box::new(CheckRedo::default())));
    }
    if case == "T_tau_gradr" {
        return Ok(Some(Box::new(TTauGradr::from_values(values)?)));
    }
    if case == "check_pulse_atm" {
        return Ok(Some(Box::new(CheckPulseAtm::from_values(values)?)));
    }
    if case == "accreted_material_j" {
        return Ok(Some(Box::new(AccretedMaterialJ::from_values(values)?)));
    }
    if case == "conserve_angular_momentum" {
        return Ok(Some(Box::new(ConserveAngularMomentum::default())));
    }
    if case == "magnetic_braking" {
        return Ok(Some(Box::new(MagneticBraking::from_values(values)?)));
    }
    if case == "double_bh" {
        return Ok(Some(Box::new(BrottWind::from_values(values)?)));
    }
    if case == "ppisn" {
        return Ok(Some(Box::new(ppisn::PpisnHooks::from_values(values)?)));
    }
    if case == "jdot_ls_check" {
        return Ok(Some(Box::new(JdotLsCheck)));
    }
    if case == "relax_composition_j_entropy" {
        return Ok(Some(Box::new(RelaxCompositionJEntropy::from_values(
            values,
        )?)));
    }
    if case == "diffusion_smoothness" {
        return Ok(Some(Box::new(DiffusionSmoothness::from_values(values)?)));
    }
    if case == "15M_dynamo" {
        return Ok(Some(Box::new(Dynamo15M::from_values(values))));
    }
    if case == "1M_thermohaline" {
        return Ok(Some(Box::new(Thermohaline1M)));
    }
    if case == "semiconvection" {
        return Ok(Some(Box::new(SemiconvectionCheck::from_values(values))));
    }
    if case == "simplex_solar_calibration" {
        return Ok(Some(Box::new(SimplexSolarHooks::from_values(values)?)));
    }
    if case == "wd_diffusion" {
        return Ok(Some(Box::new(WdDiffusionCheck::from_values(values))));
    }
    if case == "wd_acc_small_dm" {
        return Ok(Some(Box::new(WdAccSmallDmCheck::from_values(values))));
    }
    if case == "hb_2M" {
        return Ok(Some(Box::new(Hb2m::from_values(values)?)));
    }
    if case == "hot_cool_wind" {
        return Ok(Some(Box::new(HotCoolWind::from_values(values)?)));
    }
    if case == "conv_core_cpm" {
        return Ok(Some(Box::new(ConvCoreCpm::from_values(values)?)));
    }
    if case == "adjust_net" {
        return Ok(Some(Box::new(AdjustNet::from_values(values))));
    }
    if case == "1.4M_ms_op_mono" {
        return Ok(Some(Box::new(OpMonoCheck)));
    }
    if case == "other_physics_hooks" {
        return Ok(Some(Box::new(OtherPhysicsHooks::from_values(values)?)));
    }
    if case == "tzo" {
        return Ok(Some(Box::new(TzoHooks::from_values(values)?)));
    }
    if case == "ccsn_IIp" {
        return Ok(Some(Box::new(CcsnIipHooks::from_values(values)?)));
    }
    if case == "conductive_flame" {
        return Ok(Some(Box::new(ConductiveFlame::from_values(values)?)));
    }
    if case == "radiative_levitation" {
        return Ok(Some(Box::new(RadiativeLevitation::from_values(values)?)));
    }
    if matches!(
        case,
        "gyre_in_mesa_bcep"
            | "gyre_in_mesa_envelope"
            | "gyre_in_mesa_ms"
            | "gyre_in_mesa_rsg"
            | "gyre_in_mesa_spb"
            | "gyre_in_mesa_wd"
    ) {
        let is_rsg = case == "gyre_in_mesa_rsg";
        return Ok(Some(Box::new(GyreInMesa::from_values(is_rsg, values)?)));
    }
    Ok(DECLARED
        .iter()
        .find(|(name, _)| *name == case)
        .map(|(_, d)| Box::new(Declared(d)) as Box<dyn StarHooks>))
}

/// The cases with hooks that run, by test-suite directory name.
pub const HOOKED: [&str; 65] = [
    "other_physics_hooks",
    "tzo",
    "accreted_material_j",
    "adjust_net",
    "ccsn_IIp",
    "conductive_flame",
    "radiative_levitation",
    "conv_core_cpm",
    "hb_2M",
    "hot_cool_wind",
    "1.4M_ms_op_mono",
    "15M_dynamo",
    "1M_pre_ms_to_wd",
    "1M_thermohaline",
    "semiconvection",
    "simplex_solar_calibration",
    "wd_acc_small_dm",
    "wd_diffusion",
    "c13_pocket",
    "extended_convective_penetration",
    "hse_riemann",
    "pisn",
    "ppisn",
    "wd_aic",
    "5M_cepheid_blue_loop",
    "cburn_inward",
    "make_o_ne_wd",
    "12M_pre_ms_to_core_collapse",
    "20M_pre_ms_to_core_collapse",
    "zams_to_cc_80",
    "make_pre_ccsn_13bvn",
    "split_burn_big_net",
    "R_CrB_star",
    "check_redo",
    "make_co_wd",
    "make_env",
    "make_sdb",
    "conserve_angular_momentum",
    "T_tau_gradr",
    "wd_nova_burst",
    "rsp_Cepheid",
    "rsp_BEP",
    "rsp_Cepheid_6M",
    "rsp_RR_Lyrae",
    "rsp_Delta_Scuti",
    "rsp_BLAP",
    "rsp_Type_II_Cepheid",
    "check_pulse_atm",
    "rsp_save_and_load_file",
    "rsp_check_2nd_crossing",
    "rsp_gyre",
    "ns_he",
    "ns_c",
    "ns_h",
    "diffusion_smoothness",
    "gyre_in_mesa_bcep",
    "gyre_in_mesa_envelope",
    "gyre_in_mesa_ms",
    "gyre_in_mesa_rsg",
    "gyre_in_mesa_spb",
    "gyre_in_mesa_wd",
    "magnetic_braking",
    "double_bh",
    "jdot_ls_check",
    "relax_composition_j_entropy",
];

struct Unset;

impl CaseValues for Unset {
    fn value(&self, _name: &str) -> Option<String> {
        None
    }
}

/// Every declared case with its declaration, the hooked cases included.
///
/// # Panics
/// Never: the hooked cases build from unset values.
#[must_use]
pub fn all_declarations() -> Vec<(&'static str, Declaration)> {
    let mut v: Vec<(&'static str, Declaration)> =
        DECLARED.iter().map(|(c, d)| (*c, **d)).collect();
    for case in HOOKED {
        let h = hooks_for(case, &Unset)
            .expect("unset values parse")
            .expect("a hooked case has hooks");
        v.push((case, *h.declaration()));
    }
    v
}

/// A JSON string literal of `s`.
fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// All declarations as a JSON array of objects `{case, extras_sha256,
/// controls: [{name, usage, hook_or_output, reads}], other_hooks: [{name,
/// usage, hook_or_reason, reads}], not_written, redo_or_retry, redo}`, for tools
/// that apply them through the case intake's `apply_declaration`.
#[must_use]
pub fn declarations_json() -> String {
    let cases: Vec<String> = all_declarations()
        .iter()
        .map(|(case, d)| {
            let controls: Vec<String> = d
                .controls
                .iter()
                .map(|c| {
                    let (usage, what) = match c.usage {
                        ControlUse::Hook(h) => ("hook", h),
                        ControlUse::OutputOnly(w) => ("output_only", w),
                        ControlUse::Unread => ("unread", ""),
                        ControlUse::Refused(why) => ("refused", why),
                    };
                    format!(
                        "{{\"name\": {}, \"usage\": {}, \"hook_or_output\": {}, \
                         \"reads\": {}}}",
                        json_str(c.name),
                        json_str(usage),
                        json_str(what),
                        json_str(c.reads)
                    )
                })
                .collect();
            let other: Vec<String> = d
                .other_hooks
                .iter()
                .map(|o| {
                    let (usage, what) = match o.usage {
                        OtherUse::Hook(h) => ("hook", h),
                        OtherUse::NotPointed(w) => ("not_pointed", w),
                    };
                    format!(
                        "{{\"name\": {}, \"usage\": {}, \"hook_or_reason\": {}, \
                         \"reads\": {}}}",
                        json_str(o.name),
                        json_str(usage),
                        json_str(what),
                        json_str(o.reads)
                    )
                })
                .collect();
            let not_written: Vec<String> =
                d.not_written.iter().map(|w| json_str(w)).collect();
            let redo_or_retry: Vec<String> =
                d.redo_or_retry.iter().map(|r| json_str(r)).collect();
            let redo: Vec<String> =
                d.redo.iter().map(|r| json_str(r)).collect();
            format!(
                "  {{\"case\": {}, \"extras_sha256\": {}, \"controls\": [{}], \
                 \"other_hooks\": [{}], \"not_written\": [{}], \
                 \"redo_or_retry\": [{}], \"redo\": [{}]}}",
                json_str(case),
                json_str(d.extras_sha256),
                controls.join(", "),
                other.join(", "),
                not_written.join(", "),
                redo_or_retry.join(", "),
                redo.join(", ")
            )
        })
        .collect();
    format!("[\n{}\n]\n", cases.join(",\n"))
}
