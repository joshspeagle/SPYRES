// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone static-dispatch extras crate demonstrating the `v0.2.0` user
//! extras build and loading model (`docs/design/rust-extras-loading.md`).

#![forbid(unsafe_code)]

pub mod astero_extras;
pub mod binary_extras;
pub mod rsp_check_2nd_crossing;
pub mod rsp_format;
pub mod rsp_gyre;
pub mod rsp_period_limit;
pub mod star;
pub mod star_agb_hb;
pub mod star_atm_pulse;
pub mod star_burn_flame;
pub mod star_ccsn_iip;
pub mod star_core_collapse;
pub mod star_extras_cases;
pub mod star_mixing_init;
pub mod star_ns_wd_simplex;
pub mod star_post_checks;
pub mod star_ppisn;
pub mod star_relax_hydro;
pub mod star_rot_mix_checks;
pub mod star_wd_hooks;
pub mod star_winds_hooks;
pub mod t_tau_gradr;
pub mod twin_studies;

use std::fmt;

use spyres_astero::{AsteroConfigBundle, AsteroExtras, AsteroSearchControls};
use spyres_binary::{BinaryExtras, DefaultBinaryExtras};
use spyres_star::{
    DefaultStarExtras, InlistBundle, StarError, StarExtras, StarModel,
};

pub use t_tau_gradr::TTauGradrExtras;

/// Static registry of `StarExtras` handlers linked into this binary.
pub const LINKED_STAR_HANDLERS: &[&str] = &[
    "examples_extras::TTauGradrExtras",
    "examples_extras::star::12M_pre_ms_to_core_collapse",
    "examples_extras::star::1M_pre_ms_to_wd",
    "examples_extras::star::20M_pre_ms_to_core_collapse",
    "examples_extras::star::T_tau_gradr",
    "examples_extras::star::accreted_material_j",
    "examples_extras::star::ccsn_IIp",
    "examples_extras::star::check_redo",
    "examples_extras::star::conserve_angular_momentum",
    "examples_extras::star::extended_convective_penetration",
    "examples_extras::star::hse_riemann",
    "examples_extras::star::magnetic_braking",
    "examples_extras::star::make_co_wd",
    "examples_extras::star::make_env",
    "examples_extras::star::make_o_ne_wd",
    "examples_extras::star::make_pre_ccsn_13bvn",
    "examples_extras::star::make_sdb",
    "examples_extras::star::ns_c",
    "examples_extras::star::ns_h",
    "examples_extras::star::ns_he",
    "examples_extras::star::other_physics_hooks",
    "examples_extras::star::ppisn",
    "examples_extras::star::relax_composition_j_entropy",
    "examples_extras::star::rsp_BEP",
    "examples_extras::star::rsp_BLAP",
    "examples_extras::star::rsp_Cepheid",
    "examples_extras::star::rsp_Delta_Scuti",
    "examples_extras::star::rsp_RR_Lyrae",
    "examples_extras::star::rsp_Type_II_Cepheid",
    "examples_extras::star::rsp_check_2nd_crossing",
    "examples_extras::star::rsp_gyre",
    "examples_extras::star::rsp_save_and_load_file",
    "examples_extras::star::simplex_solar_calibration",
    "examples_extras::star::split_burn_big_net",
    "examples_extras::star::twin_studies",
    "examples_extras::star::tzo",
    "examples_extras::star::wd_acc_small_dm",
    "examples_extras::star::wd_aic",
    "examples_extras::star::wd_cool_0.6M",
    "examples_extras::star::wd_nova_burst",
    "examples_extras::star::zams_to_cc_80",
    "examples_extras::star::1.4M_ms_op_mono",
    "examples_extras::star::check_pulse_atm",
    "examples_extras::star::gyre_in_mesa_bcep",
    "examples_extras::star::gyre_in_mesa_envelope",
    "examples_extras::star::gyre_in_mesa_ms",
    "examples_extras::star::gyre_in_mesa_rsg",
    "examples_extras::star::gyre_in_mesa_spb",
    "examples_extras::star::gyre_in_mesa_wd",
    "examples_extras::star::R_CrB_star",
    "examples_extras::star::c13_pocket",
    "examples_extras::star::hb_2M",
    "examples_extras::star::low_z",
    "examples_extras::star::5M_cepheid_blue_loop",
    "examples_extras::star::adjust_net",
    "examples_extras::star::carbon_kh",
    "examples_extras::star::cburn_inward",
    "examples_extras::star::conductive_flame",
    "examples_extras::star::pisn",
    "examples_extras::star::conv_core_cpm",
    "examples_extras::star::high_rot_darkening",
    "examples_extras::star::hot_cool_wind",
    "examples_extras::star::semiconvection",
    "examples_extras::star::wd_diffusion",
    "examples_extras::star::15M_dynamo",
    "examples_extras::star::1M_thermohaline",
    "examples_extras::star::20M_z2m2_high_rotation",
    "examples_extras::star::diffusion_smoothness",
    "examples_extras::star::radiative_levitation",
];

/// Static registry of `BinaryExtras` handlers linked into this binary.
pub const LINKED_BINARY_HANDLERS: &[&str] = &[
    "examples_extras::binary::double_bh",
    "examples_extras::binary::jdot_gr_check",
    "examples_extras::binary::jdot_ls_check",
    "examples_extras::binary::jdot_ml_check",
    "examples_extras::binary::wind_fed_bhhmxb",
];

/// Static registry of `AsteroExtras` (`AsteroCaseHooks`) handlers linked here.
pub const LINKED_ASTERO_HANDLERS: &[&str] = &[
    "examples_extras::astero::astero_adipls",
    "examples_extras::astero::astero_gyre",
    "examples_extras::astero::example_astero",
    "examples_extras::astero::fast_from_file",
    "examples_extras::astero::fast_newuoa",
    "examples_extras::astero::fast_scan_grid",
    "examples_extras::astero::fast_simplex",
    "examples_extras::astero::surface_effects",
];

/// Minimal no-op [`AsteroExtras`] implementation used for API-freeze checks.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultAsteroExtras;

impl AsteroExtras for DefaultAsteroExtras {
    fn set_param(
        &mut self,
        _bundle: &mut InlistBundle,
        _ctrl: &AsteroSearchControls,
        name: &str,
        _val: f64,
    ) -> Result<(), StarError> {
        Err(StarError::InvalidInput(format!(
            "DefaultAsteroExtras has no set_param implementation for '{name}'"
        )))
    }

    fn set_constraint_value(
        &mut self,
        _model: &StarModel,
        _ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        Err(StarError::InvalidInput(format!(
            "DefaultAsteroExtras has no set_constraint_value implementation \
             for '{name}'"
        )))
    }
}

/// Request metadata inspected before dispatching an extras handler.
#[derive(Debug, Clone)]
pub struct ExtrasDispatchRequest<'a> {
    /// Config path label for error diagnostics.
    pub config_path: &'a str,
    /// Config table label (for example `"[extras]"`).
    pub table_name: &'a str,
    /// `extras.language` (`"none"`, `"rust"`, or `"python"`).
    pub language: &'a str,
    /// Optional `extras.handler` identifier.
    pub handler: Option<&'a str>,
    /// Optional `extras.status` string (for example `"active"` or
    /// `"unported_fortran_stub"`).
    pub status: Option<&'a str>,
    /// Original Fortran source path recorded on unmigrated stubs.
    pub fortran_source: Option<&'a str>,
    /// Hook names recorded on unmigrated stubs.
    pub detected_hooks: &'a [&'a str],
    /// Skeleton stub path recorded on unmigrated stubs.
    pub stub_path: Option<&'a str>,
}

/// Fail-closed dispatch error raised before step 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchError {
    /// Rejected because `[extras]` marks an unmigrated Fortran stub.
    UnmigratedFortranStub {
        /// Config file path label.
        config_path: String,
        /// Config table label.
        table_name: String,
        /// Upstream Fortran source path.
        fortran_source: String,
        /// Detected Fortran hook names.
        detected_hooks: Vec<String>,
        /// Generated skeleton stub path.
        stub_path: String,
    },
    /// Rejected because this Rust binary cannot execute Python hooks.
    PythonHandlerNotSupported {
        /// Config file path label.
        config_path: String,
        /// Config table label.
        table_name: String,
        /// Requested Python handler identifier.
        handler: String,
        /// Linked Rust handlers compiled into this binary.
        linked: Vec<String>,
    },
    /// Rejected because `language = "rust"` named no linked handler.
    UnknownHandler {
        /// Config file path label.
        config_path: String,
        /// Config table label.
        table_name: String,
        /// Requested handler identifier.
        handler: String,
        /// Linked Rust handlers compiled into this binary.
        linked: Vec<String>,
    },
    /// Rejected because `language = "rust"` omitted `handler`.
    MissingHandler {
        /// Config file path label.
        config_path: String,
        /// Config table label.
        table_name: String,
    },
    /// Rejected because `extras.language` was unrecognized.
    UnknownLanguage {
        /// Config file path label.
        config_path: String,
        /// Config table label.
        table_name: String,
        /// Unrecognized language value.
        language: String,
    },
}

impl fmt::Display for DispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnmigratedFortranStub {
                config_path,
                table_name,
                fortran_source,
                detected_hooks,
                stub_path,
            } => write!(
                f,
                "{config_path} {table_name}: refusing to run unmigrated \
                 Fortran stub (fortran_source='{fortran_source}', \
                 detected_hooks=[{}], stub_path='{stub_path}')",
                detected_hooks.join(", ")
            ),
            Self::PythonHandlerNotSupported {
                config_path,
                table_name,
                handler,
                linked,
            } => write!(
                f,
                "{config_path} {table_name}: cannot execute Python handler \
                 '{handler}' inside a compiled Rust runner binary; use \
                 `spyres run` or implement a Rust handler (linked handlers: \
                 [{}])",
                linked.join(", ")
            ),
            Self::UnknownHandler {
                config_path,
                table_name,
                handler,
                linked,
            } => write!(
                f,
                "{config_path} {table_name}: unknown Rust extras handler \
                 '{handler}'; linked handlers: [{}]",
                linked.join(", ")
            ),
            Self::MissingHandler {
                config_path,
                table_name,
            } => write!(
                f,
                "{config_path} {table_name}: language = 'rust' requires an \
                 explicit handler identifier"
            ),
            Self::UnknownLanguage {
                config_path,
                table_name,
                language,
            } => write!(
                f,
                "{config_path} {table_name}: unknown extras language \
                 '{language}'; expected 'none' or 'rust'"
            ),
        }
    }
}

impl std::error::Error for DispatchError {}

fn check_common_gates(
    req: &ExtrasDispatchRequest<'_>,
    linked: &[&str],
) -> Result<Option<String>, DispatchError> {
    if req.status == Some("unported_fortran_stub") {
        return Err(DispatchError::UnmigratedFortranStub {
            config_path: req.config_path.to_owned(),
            table_name: req.table_name.to_owned(),
            fortran_source: req.fortran_source.unwrap_or("").to_owned(),
            detected_hooks: req
                .detected_hooks
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            stub_path: req.stub_path.unwrap_or("").to_owned(),
        });
    }
    match req.language {
        "none" => Ok(None),
        "python" => Err(DispatchError::PythonHandlerNotSupported {
            config_path: req.config_path.to_owned(),
            table_name: req.table_name.to_owned(),
            handler: req.handler.unwrap_or("<unspecified>").to_owned(),
            linked: linked.iter().map(|s| (*s).to_owned()).collect(),
        }),
        "rust" => {
            let Some(handler) = req.handler.filter(|h| !h.trim().is_empty())
            else {
                return Err(DispatchError::MissingHandler {
                    config_path: req.config_path.to_owned(),
                    table_name: req.table_name.to_owned(),
                });
            };
            Ok(Some(handler.to_owned()))
        }
        other => Err(DispatchError::UnknownLanguage {
            config_path: req.config_path.to_owned(),
            table_name: req.table_name.to_owned(),
            language: other.to_owned(),
        }),
    }
}

fn dispatch_core_star_handler(handler: &str) -> Option<Box<dyn StarExtras>> {
    match handler {
        "examples_extras::TTauGradrExtras"
        | "examples_extras::star::T_tau_gradr" => {
            Some(Box::new(TTauGradrExtras::default()))
        }
        "examples_extras::star::1M_pre_ms_to_wd" => {
            Some(Box::new(star::pre_ms_1m_to_wd::extras()))
        }
        "examples_extras::star::accreted_material_j" => {
            Some(Box::new(star::accreted_material_j::extras()))
        }
        "examples_extras::star::check_redo" => {
            Some(Box::new(star::check_redo::extras()))
        }
        "examples_extras::star::conserve_angular_momentum" => {
            Some(Box::new(star::conserve_angular_momentum::extras()))
        }
        "examples_extras::star::extended_convective_penetration" => {
            Some(Box::new(star::extended_convective_penetration::extras()))
        }
        "examples_extras::star::hse_riemann" => {
            Some(Box::new(star::hse_riemann::extras()))
        }
        "examples_extras::star::magnetic_braking" => {
            Some(Box::new(star::magnetic_braking::extras()))
        }
        "examples_extras::star::make_env" => {
            Some(Box::new(star::make_env::extras()))
        }
        "examples_extras::star::make_sdb" => {
            Some(Box::new(star::make_sdb::extras()))
        }
        "examples_extras::star::ns_c" => Some(Box::new(star::ns_c::extras())),
        "examples_extras::star::ns_h" => Some(Box::new(star::ns_h::extras())),
        "examples_extras::star::ns_he" => Some(Box::new(star::ns_he::extras())),
        "examples_extras::star::other_physics_hooks" => {
            Some(Box::new(star::other_physics_hooks::extras()))
        }
        "examples_extras::star::relax_composition_j_entropy" => {
            Some(Box::new(star::relax_composition_j_entropy::extras()))
        }
        "examples_extras::star::rsp_BEP" => {
            Some(Box::new(star::rsp_bep::extras()))
        }
        "examples_extras::star::rsp_BLAP" => {
            Some(Box::new(star::rsp_blap::extras()))
        }
        "examples_extras::star::rsp_Cepheid" => {
            Some(Box::new(star::rsp_cepheid::extras()))
        }
        "examples_extras::star::rsp_Delta_Scuti" => {
            Some(Box::new(star::rsp_delta_scuti::extras()))
        }
        "examples_extras::star::rsp_RR_Lyrae" => {
            Some(Box::new(star::rsp_rr_lyrae::extras()))
        }
        "examples_extras::star::rsp_Type_II_Cepheid" => {
            Some(Box::new(star::rsp_type_ii_cepheid::extras()))
        }
        "examples_extras::star::rsp_check_2nd_crossing" => {
            Some(Box::new(star::rsp_check_2nd_crossing::extras()))
        }
        "examples_extras::star::rsp_gyre" => {
            Some(Box::new(star::rsp_gyre::extras()))
        }
        "examples_extras::star::rsp_save_and_load_file" => {
            Some(Box::new(star::rsp_save_and_load_file::extras()))
        }
        "examples_extras::star::simplex_solar_calibration" => {
            Some(Box::new(star::simplex_solar_calibration::extras()))
        }
        "examples_extras::star::twin_studies" => {
            Some(Box::new(star::twin_studies::extras()))
        }
        "examples_extras::star::tzo" => Some(Box::new(star::tzo::extras())),
        "examples_extras::star::wd_cool_0.6M" => {
            Some(Box::new(star::wd_cool_0_6m::extras()))
        }
        "examples_extras::star::wd_nova_burst" => {
            Some(Box::new(star::wd_nova_burst::extras()))
        }
        _ => None,
    }
}

fn dispatch_suite_star_handler(handler: &str) -> Option<Box<dyn StarExtras>> {
    match handler {
        "examples_extras::star::1.4M_ms_op_mono" => {
            Some(Box::new(star_atm_pulse::ms_op_mono_extras()))
        }
        "examples_extras::star::check_pulse_atm" => {
            Some(Box::new(star_atm_pulse::check_pulse_atm_extras()))
        }
        "examples_extras::star::gyre_in_mesa_bcep"
        | "examples_extras::star::gyre_in_mesa_envelope"
        | "examples_extras::star::gyre_in_mesa_ms"
        | "examples_extras::star::gyre_in_mesa_rsg"
        | "examples_extras::star::gyre_in_mesa_spb"
        | "examples_extras::star::gyre_in_mesa_wd" => {
            Some(Box::new(star_atm_pulse::gyre_in_mesa_extras()))
        }
        "examples_extras::star::R_CrB_star" => {
            Some(Box::new(star_agb_hb::r_crb_star_extras()))
        }
        "examples_extras::star::c13_pocket" => {
            Some(Box::new(star_agb_hb::c13_pocket_extras()))
        }
        "examples_extras::star::hb_2M" => {
            Some(Box::new(star_agb_hb::hb_2m_extras()))
        }
        "examples_extras::star::low_z" => {
            Some(Box::new(star_agb_hb::low_z_extras()))
        }
        "examples_extras::star::5M_cepheid_blue_loop" => {
            Some(Box::new(star_burn_flame::cepheid_blue_loop_extras()))
        }
        "examples_extras::star::adjust_net" => {
            Some(Box::new(star_burn_flame::adjust_net_extras()))
        }
        "examples_extras::star::carbon_kh" => {
            Some(Box::new(star_burn_flame::carbon_kh_extras()))
        }
        "examples_extras::star::cburn_inward" => {
            Some(Box::new(star_burn_flame::cburn_inward_extras()))
        }
        "examples_extras::star::conductive_flame" => {
            Some(Box::new(star_burn_flame::conductive_flame_extras()))
        }
        "examples_extras::star::pisn" => {
            Some(Box::new(star_burn_flame::pisn_extras()))
        }
        "examples_extras::star::conv_core_cpm" => {
            Some(Box::new(star_post_checks::conv_core_cpm_extras()))
        }
        "examples_extras::star::high_rot_darkening" => {
            Some(Box::new(star_post_checks::high_rot_darkening_extras()))
        }
        "examples_extras::star::hot_cool_wind" => {
            Some(Box::new(star_post_checks::hot_cool_wind_extras()))
        }
        "examples_extras::star::semiconvection" => {
            Some(Box::new(star_post_checks::semiconvection_extras()))
        }
        "examples_extras::star::wd_diffusion" => {
            Some(Box::new(star_post_checks::wd_diffusion_extras()))
        }
        "examples_extras::star::15M_dynamo" => {
            Some(Box::new(star_rot_mix_checks::dynamo_15m_extras()))
        }
        "examples_extras::star::1M_thermohaline" => {
            Some(Box::new(star_rot_mix_checks::thermohaline_1m_extras()))
        }
        "examples_extras::star::20M_z2m2_high_rotation" => Some(Box::new(
            star_rot_mix_checks::high_rotation_20m_z2m2_extras(),
        )),
        "examples_extras::star::diffusion_smoothness" => {
            Some(Box::new(star_rot_mix_checks::diffusion_smoothness_extras()))
        }
        "examples_extras::star::radiative_levitation" => {
            Some(Box::new(star_rot_mix_checks::radiative_levitation_extras()))
        }
        _ => None,
    }
}

fn dispatch_ccsn_wd_star(handler: &str) -> Option<Box<dyn StarExtras>> {
    match handler {
        "examples_extras::star::12M_pre_ms_to_core_collapse" => {
            Some(Box::new(star::pre_ms_12m_core_collapse::extras()))
        }
        "examples_extras::star::20M_pre_ms_to_core_collapse" => {
            Some(Box::new(star::pre_ms_20m_core_collapse::extras()))
        }
        "examples_extras::star::ccsn_IIp" => {
            Some(Box::new(star::ccsn_iip::extras()))
        }
        "examples_extras::star::make_co_wd" => {
            Some(Box::new(star::make_co_wd::extras()))
        }
        "examples_extras::star::make_o_ne_wd" => {
            Some(Box::new(star::make_o_ne_wd::extras()))
        }
        "examples_extras::star::make_pre_ccsn_13bvn" => {
            Some(Box::new(star::make_pre_ccsn_13bvn::extras()))
        }
        "examples_extras::star::ppisn" => Some(Box::new(star::ppisn::extras())),
        "examples_extras::star::split_burn_big_net" => {
            Some(Box::new(star::split_burn_big_net::extras()))
        }
        "examples_extras::star::wd_acc_small_dm" => {
            Some(Box::new(star::wd_acc_small_dm::extras()))
        }
        "examples_extras::star::wd_aic" => {
            Some(Box::new(star::wd_aic::extras()))
        }
        "examples_extras::star::zams_to_cc_80" => {
            Some(Box::new(star::zams_to_cc_80::extras()))
        }
        _ => None,
    }
}

/// Statically dispatches a [`StarExtras`] handler or fails closed.
///
/// # Errors
/// Returns [`DispatchError`] on stub status, Python language requests, missing
/// or unknown handlers, or unknown languages.
pub fn dispatch_star_handler(
    req: &ExtrasDispatchRequest<'_>,
) -> Result<Box<dyn StarExtras>, DispatchError> {
    let Some(handler) = check_common_gates(req, LINKED_STAR_HANDLERS)? else {
        return Ok(Box::new(DefaultStarExtras));
    };
    dispatch_core_star_handler(&handler)
        .or_else(|| dispatch_suite_star_handler(&handler))
        .or_else(|| dispatch_ccsn_wd_star(&handler))
        .ok_or_else(|| DispatchError::UnknownHandler {
            config_path: req.config_path.to_owned(),
            table_name: req.table_name.to_owned(),
            handler,
            linked: LINKED_STAR_HANDLERS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        })
}

/// Statically dispatches a [`BinaryExtras`] handler or fails closed.
///
/// # Errors
/// Returns [`DispatchError`] on stub status, Python language requests, missing
/// or unknown handlers, or unknown languages.
pub fn dispatch_binary_handler(
    req: &ExtrasDispatchRequest<'_>,
) -> Result<Box<dyn BinaryExtras>, DispatchError> {
    let Some(handler) = check_common_gates(req, LINKED_BINARY_HANDLERS)? else {
        return Ok(Box::new(DefaultBinaryExtras));
    };
    match handler.as_str() {
        "examples_extras::binary::double_bh" => {
            Ok(Box::new(binary_extras::DoubleBhBinaryExtras::new()))
        }
        "examples_extras::binary::jdot_gr_check" => {
            Ok(Box::new(binary_extras::JdotGrCheckBinaryExtras::new()))
        }
        "examples_extras::binary::jdot_ls_check" => {
            Ok(Box::new(binary_extras::JdotLsCheckBinaryExtras::new()))
        }
        "examples_extras::binary::jdot_ml_check" => {
            Ok(Box::new(binary_extras::JdotMlCheckBinaryExtras::new()))
        }
        "examples_extras::binary::wind_fed_bhhmxb" => {
            Ok(Box::new(binary_extras::WindFedBhHmxbBinaryExtras::new()))
        }
        other => Err(DispatchError::UnknownHandler {
            config_path: req.config_path.to_owned(),
            table_name: req.table_name.to_owned(),
            handler: other.to_owned(),
            linked: LINKED_BINARY_HANDLERS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }),
    }
}

/// Statically dispatches an [`AsteroExtras`] handler or fails closed.
///
/// # Errors
/// Returns [`DispatchError`] on stub status, Python language requests, missing
/// or unknown handlers, or unknown languages.
pub fn dispatch_astero_handler(
    req: &ExtrasDispatchRequest<'_>,
) -> Result<Option<Box<dyn AsteroExtras>>, DispatchError> {
    dispatch_astero_handler_inner(req, None)
}

/// Statically dispatches an [`AsteroExtras`] handler, forwarding `case_dir`
/// to cases that read auxiliary files during `extras_startup`.
///
/// # Errors
/// Returns [`DispatchError`] on stub status, Python language requests, missing
/// or unknown handlers, or unknown languages.
pub fn dispatch_astero_handler_with_case_dir(
    req: &ExtrasDispatchRequest<'_>,
    case_dir: &std::path::Path,
) -> Result<Option<Box<dyn AsteroExtras>>, DispatchError> {
    dispatch_astero_handler_inner(req, Some(case_dir))
}

fn dispatch_astero_handler_inner(
    req: &ExtrasDispatchRequest<'_>,
    case_dir: Option<&std::path::Path>,
) -> Result<Option<Box<dyn AsteroExtras>>, DispatchError> {
    let Some(handler) = check_common_gates(req, LINKED_ASTERO_HANDLERS)? else {
        return Ok(None);
    };
    match handler.as_str() {
        "examples_extras::astero::astero_adipls" => {
            let mut ex = astero_extras::AsteroAdiplsExtras::new();
            if let Some(dir) = case_dir {
                ex.set_case_dir(dir);
            }
            Ok(Some(Box::new(ex)))
        }
        "examples_extras::astero::astero_gyre" => {
            let mut ex = astero_extras::AsteroGyreExtras::new();
            if let Some(dir) = case_dir {
                ex.set_case_dir(dir);
            }
            Ok(Some(Box::new(ex)))
        }
        "examples_extras::astero::example_astero" => {
            Ok(Some(Box::new(astero_extras::ExampleAsteroExtras::new())))
        }
        "examples_extras::astero::fast_from_file" => Ok(Some(Box::new(
            astero_extras::FastFromFileAsteroExtras::new(),
        ))),
        "examples_extras::astero::fast_newuoa" => {
            Ok(Some(Box::new(astero_extras::SearchAsteroExtras::new())))
        }
        "examples_extras::astero::fast_scan_grid"
        | "examples_extras::astero::fast_simplex" => Ok(Some(Box::new(
            astero_extras::SampleFilesAsteroExtras::new(),
        ))),
        "examples_extras::astero::surface_effects" => {
            let mut ex = astero_extras::SurfaceEffectsExtras::new();
            if let Some(dir) = case_dir {
                ex.set_case_dir(dir);
            }
            Ok(Some(Box::new(ex)))
        }
        other => Err(DispatchError::UnknownHandler {
            config_path: req.config_path.to_owned(),
            table_name: req.table_name.to_owned(),
            handler: other.to_owned(),
            linked: LINKED_ASTERO_HANDLERS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }),
    }
}

/// Returns the [`StarExtras`] implementation for linked astero cases whose
/// `astero_just_call_my_extras_check_model` path delegates directly to
/// `StarExtras` callbacks (`astero_adipls`, `astero_gyre`, `surface_effects`),
/// or `None` for pure search cases.
///
/// # Errors
/// Returns an error string when `key` is not in [`LINKED_ASTERO_HANDLERS`].
pub fn dispatch_astero_star_extras(
    key: &str,
) -> Result<Option<Box<dyn StarExtras>>, String> {
    match key {
        "examples_extras::astero::astero_adipls" => {
            Ok(Some(Box::new(astero_extras::AsteroAdiplsExtras::new())))
        }
        "examples_extras::astero::astero_gyre" => {
            Ok(Some(Box::new(astero_extras::AsteroGyreExtras::new())))
        }
        "examples_extras::astero::surface_effects" => {
            Ok(Some(Box::new(astero_extras::SurfaceEffectsExtras::new())))
        }
        "examples_extras::astero::example_astero"
        | "examples_extras::astero::fast_from_file"
        | "examples_extras::astero::fast_newuoa"
        | "examples_extras::astero::fast_scan_grid"
        | "examples_extras::astero::fast_simplex" => Ok(None),
        other => Err(format!(
            "unknown Rust astero extras handler '{other}'; linked handlers: \
             [{}]",
            LINKED_ASTERO_HANDLERS.join(", ")
        )),
    }
}

/// Smoke helper ensuring [`AsteroConfigBundle`] is re-exported cleanly at the
/// `spyres_astero` crate root without internal module paths.
#[must_use]
pub fn astero_bundle_suite_name(bundle: &AsteroConfigBundle) -> &str {
    bundle.config.run.suite.as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req<'a>(
        language: &'a str,
        handler: Option<&'a str>,
        status: Option<&'a str>,
    ) -> ExtrasDispatchRequest<'a> {
        ExtrasDispatchRequest {
            config_path: "spyres.toml",
            table_name: "[extras]",
            language,
            handler,
            status,
            fortran_source: Some("src/run_star_extras.f90"),
            detected_hooks: &["extras_check_model"],
            stub_path: Some("stubs/extras.rs"),
        }
    }

    #[test]
    fn star_dispatch_accepts_none_and_linked_handler() {
        assert!(dispatch_star_handler(&req("none", None, None)).is_ok());
        for &handler in LINKED_STAR_HANDLERS {
            assert!(
                dispatch_star_handler(&req(
                    "rust",
                    Some(handler),
                    Some("active")
                ))
                .is_ok(),
                "expected linked handler '{handler}' to dispatch"
            );
        }
    }

    #[test]
    fn dispatch_fails_closed_for_python_unknown_and_stub_all_suites() {
        let py_star = dispatch_star_handler(&req(
            "python",
            Some("my_mod:CustomExtras"),
            None,
        ));
        assert!(matches!(
            py_star,
            Err(DispatchError::PythonHandlerNotSupported { .. })
        ));
        let py_bin = dispatch_binary_handler(&req(
            "python",
            Some("my_mod:CustomBinary"),
            None,
        ));
        assert!(matches!(
            py_bin,
            Err(DispatchError::PythonHandlerNotSupported { .. })
        ));
        let py_ast = dispatch_astero_handler(&req(
            "python",
            Some("my_mod:CustomAstero"),
            None,
        ));
        assert!(matches!(
            py_ast,
            Err(DispatchError::PythonHandlerNotSupported { .. })
        ));

        let unk_star = dispatch_star_handler(&req(
            "rust",
            Some("examples_extras::Missing"),
            None,
        ));
        assert!(matches!(
            unk_star,
            Err(DispatchError::UnknownHandler { .. })
        ));
        let unk_bin = dispatch_binary_handler(&req(
            "rust",
            Some("examples_extras::MissingBin"),
            None,
        ));
        assert!(matches!(unk_bin, Err(DispatchError::UnknownHandler { .. })));
        let unk_ast = dispatch_astero_handler(&req(
            "rust",
            Some("examples_extras::MissingAst"),
            None,
        ));
        assert!(matches!(unk_ast, Err(DispatchError::UnknownHandler { .. })));

        let stub_err = dispatch_star_handler(&req(
            "rust",
            Some("examples_extras::TTauGradrExtras"),
            Some("unported_fortran_stub"),
        ))
        .err()
        .expect("stub status must fail closed");
        let msg = stub_err.to_string();
        assert!(msg.contains("src/run_star_extras.f90"));
        assert!(msg.contains("extras_check_model"));
        assert!(msg.contains("stubs/extras.rs"));

        assert!(matches!(
            dispatch_star_handler(&req("rust", None, None)),
            Err(DispatchError::MissingHandler { .. })
        ));
        assert!(matches!(
            dispatch_star_handler(&req("julia", None, None)),
            Err(DispatchError::UnknownLanguage { .. })
        ));
    }

    #[test]
    fn binary_and_astero_none_dispatch_and_alias_compile() {
        assert!(dispatch_binary_handler(&req("none", None, None)).is_ok());
        assert!(dispatch_astero_handler(&req("none", None, None))
            .expect("none astero dispatch succeeds")
            .is_none());
        let _: Box<dyn AsteroExtras> = Box::new(DefaultAsteroExtras);
    }
}
