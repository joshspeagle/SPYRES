// SPDX-License-Identifier: GPL-3.0-or-later
//! Nuclear reaction networks, analytical Jacobians, `approx21`, and stiff
//! one-zone burners (`spyres-net`, Wave 3b.4).
//!
//! Ports upstream MESA `net` (`net_def.f90`, `net_lib.f90`, `net_initialize.f90`,
//! `net_eval.f90`, `net_derivs.f90`, `net_derivs_support.f90`, `net_screen.f90`,
//! `net_approx21.f90`, `net_burn.f90`, `net_burn_support.f90`, and
//! `net_burn_const_p.f90`) into Safe Rust (`#![forbid(unsafe_code)]`) with
//! IEEE-754 `f64` and `Quad` extended-precision accumulation.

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
    clippy::if_not_else,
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
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::unreadable_literal
)]

pub mod approx21;
pub mod approx21_dfdy;
pub(crate) mod approx21_dfdy_heavy;
pub mod approx21_dydt;
pub mod approx21_eps;
pub mod approx21_eval;
pub mod approx21_qs;
pub mod approx21_rates;
pub mod approx21_special;
pub mod burn;
pub mod burn_const_density;
pub mod burn_const_p;
pub mod burn_stepper;
pub mod derivs;
pub mod derivs_paired;
pub mod derivs_support;
pub mod initialize;
mod net_bundle;
mod net_tokens;
pub mod parser;
mod parser_approx21;
pub mod rate_cache;
pub mod reaction_synth;
mod reverse_pairs;
pub(crate) mod rosenbrock_tableau;
pub mod run_state;
pub mod screen;
pub mod screen_combo;
pub mod types;
#[cfg(test)]
mod unit_tests;
pub mod unwired_api;
pub mod weak_eval;
pub mod work_state;

pub use approx21::{
    approx21_pa_pg_fractions, approx21_weak_rates, Approx21Indices,
};
pub use approx21_eps::{
    approx21_d_epsneu_dy_with_qs, approx21_eps_info, try_approx21_eps_info,
};
pub use approx21_eval::eval_net_approx21_procs;
pub use approx21_qs::{std_reaction_qs_tables, try_global_approx21_qs};
pub use burn::{
    burn_1_zone, burn_1_zone_with_screening, Burn1ZoneInput, Burn1ZoneOutput,
    Burn1ZoneOutput as OneZoneBurnResult,
};
pub use burn_const_density::{
    burn_1_zone_const_density, burn_1_zone_const_density_with_qs,
    burn_1_zone_const_density_with_screening, BurnConstDensityInput,
    BurnConstDensityOutput,
    BurnConstDensityOutput as OneZoneBurnConstDensityResult,
};
pub use burn_const_p::{
    burn_1_zone_const_p, BurnConstPInput, BurnConstPOutput,
    BurnConstPOutput as OneZoneBurnConstPResult,
};
pub use derivs::{
    eval_net, eval_net_with_qs, eval_net_with_work, eval_net_with_work_and_qs,
    eval_net_with_work_and_qs_and_hook, get_derivs, get_derivs_with_hook,
    with_thread_local_work, OtherNetDerivsArgs, OtherNetDerivsHook,
};
pub use derivs_support::{NetWorkOutputs, NetWorkState};
pub use initialize::{global_logttab, global_ttab};
pub use parser::{builtin_net_files, ParsedNetDef};
pub use reaction_synth::synthesize_reaction_info;
pub use run_state::{
    CreatedTable, RateTableCache, RatesCacheSummary, RatesRun, SharedApprox21,
};
pub use screen::{
    init_screening_tables, screen_net, try_init_screening_tables,
};
pub use spyres_math::Quad;
pub use types::{
    require_defined, NetError, NetEvalResult, NetGeneralInfo, ReaclibKind,
    ReactionKind, ScreenPairParams, APPROX21_CO56_NUM_MESA_REACTIONS,
    APPROX21_CO56_NUM_REACTIONS, APPROX21_NUM_MESA_REACTIONS,
    APPROX21_NUM_REACTIONS, MAX_SAFE_LOGT_FOR_RATES, NRATTAB, NUM_RVS,
    RATTAB_TEMP_LO, RATTAB_THI, RATTAB_TLO, RATTAB_TSTP,
};
pub use weak_eval::{
    eval1_weak_rate, eval_co56_ec_rate, eval_ni56_ec_rate, SingleWeakRateEval,
};

use spyres_rates::Screening;

/// High-level single-zone network evaluation (`net_get` in `net/public/net_lib.f90`).
///
/// Evaluates nuclear energy generation `eps_nuc`, neutrino losses `eps_neu_total`,
/// category-resolved rates `eps_nuc_categories`, mass-fraction time derivatives
/// `dxdt`, and analytical Jacobians `(d_dxdt_dRho, d_dxdt_dT, d_dxdt_dx)` at a
/// single thermodynamic and composition state.
///
/// # Errors
/// Returns [`NetError`] if composition or rate evaluation fails.
pub fn net_get<'s>(
    g: &NetGeneralInfo,
    skip_jacobian: bool,
    x: &[f64],
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dlnt: f64,
    d_eta_dlnrho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    screening: impl Into<Screening<'s>>,
) -> Result<NetEvalResult, NetError> {
    eval_net(
        g,
        false,
        skip_jacobian,
        x,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dlnt,
        d_eta_dlnrho,
        rate_factors,
        weak_rate_factor,
        screening,
        g.use_3a_fl87,
        g.use_suzuki_weak_rates,
        false,
    )
}

/// Result returned by [`net_get_with_qs`], adding per-reaction resolved $Q$,
/// $Q_{\nu}$, and `from_weaklib` provenance (`net/public/net_lib.f90:878-961`,
/// `net/private/net_eval.f90:173-188`).
#[derive(Debug, Clone)]
pub struct NetEvalWithQsResult {
    /// Standard [`NetEvalResult`] outputs (`eps_nuc`, `dxdt`, derivatives, rates).
    pub eval: NetEvalResult,
    /// Actual total $Q$ used for each reaction in `g` (`[num_reactions]`).
    pub actual_qs: Vec<f64>,
    /// Actual neutrino $Q_{\nu}$ used for each reaction in `g` (`[num_reactions]`).
    pub actual_neu_qs: Vec<f64>,
    /// Whether each reaction took its Q values from `weakreactions.tables` (`[num_reactions]`).
    pub from_weaklib: Vec<bool>,
}

/// Evaluates a single-zone network with explicit caller `reaction_qs` and
/// `reaction_neu_qs` arrays and returns the actual per-reaction Q provenance
/// (`net_get_with_Qs` in `net/public/net_lib.f90:878-961`, `#731`).
///
/// # Errors
/// Returns [`NetError`] if composition, Q-table indexing, or rate evaluation fails.
pub fn net_get_with_qs<'s>(
    g: &NetGeneralInfo,
    skip_jacobian: bool,
    x: &[f64],
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dlnt: f64,
    d_eta_dlnrho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
    screening: impl Into<Screening<'s>>,
) -> Result<NetEvalWithQsResult, NetError> {
    let screening: Screening<'s> = screening.into();
    let mut w = NetWorkState::new(g);
    let eval = derivs::eval_net_result_with_work_and_qs(
        g,
        &mut w,
        false,
        skip_jacobian,
        x,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dlnt,
        d_eta_dlnrho,
        rate_factors,
        weak_rate_factor,
        reaction_qs,
        reaction_neu_qs,
        screening,
        g.use_3a_fl87,
        g.use_suzuki_weak_rates,
        false,
    )?;
    let (actual_qs, actual_neu_qs, from_weaklib) =
        derivs::collect_actual_qs(g, &w)?;
    Ok(NetEvalWithQsResult {
        eval,
        actual_qs,
        actual_neu_qs,
        from_weaklib,
    })
}

/// Evaluates the symbolic sparsity pattern of the mass-fraction Jacobian
/// $\partial(\mathrm{d}X_i/\mathrm{d}t)/\partial X_j$ (`net_get_symbolic_d_dxdt_dx`
/// in `net/public/net_lib.f90`).
///
/// # Errors
/// Returns [`NetError`] if network evaluation fails.
pub fn net_get_symbolic_d_dxdt_dx<'s>(
    g: &NetGeneralInfo,
    x: &[f64],
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dlnt: f64,
    d_eta_dlnrho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    screening: impl Into<Screening<'s>>,
) -> Result<Vec<f64>, NetError> {
    let res = eval_net(
        g,
        false,
        false,
        x,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dlnt,
        d_eta_dlnrho,
        rate_factors,
        weak_rate_factor,
        screening,
        g.use_3a_fl87,
        g.use_suzuki_weak_rates,
        true,
    )?;
    require_defined(res.d_dxdt_dx, "d_dxdt_dx")
}
