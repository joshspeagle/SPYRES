// SPDX-License-Identifier: GPL-3.0-or-later
//! Nuclear reaction rates, plasma electrostatic screening, tabulated weak
//! reactions, and on-the-fly relativistic Fermi-Dirac electron captures
//! (`rates`, Wave 3b.3).
//!
//! Ports upstream MESA `rates/public/rates_def.f90`, `rates/public/rates_lib.f90`,
//! and `rates/private/{ratelib,raw_rates,reaclib_input,reaclib_eval,screen,screen5,
//! screen_chugunov,pycno,load_weak,eval_weak,suzuki_tables,coulomb,eval_psi,
//! eval_ecapture}.f90` to Safe Rust (`#![forbid(unsafe_code)]`).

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
    clippy::inline_always,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::unreadable_literal
)]

pub mod coulomb;
pub mod ecapnuc;
pub mod ecapture;
pub mod ecapture_psi;
pub mod fortran_unformatted;
mod h5;
pub mod loader;
pub mod mesa_io;
pub mod other_screening;
pub mod pycno;
pub mod rate_table_cache;
pub mod ratelib;
pub mod ratelib_unwired;
pub mod rates_api;
pub mod rates_state;
pub mod raw_rate_case;
pub mod raw_rates;
pub mod reaclib_input;
pub mod reaclib_support;
pub mod reaction_parameters;
pub mod screen;
pub mod screen_chugunov;
mod special_rates;
pub mod tfactors;
pub mod types;
#[cfg(test)]
mod unit_tests;
pub mod user_tables;
pub mod weak;
pub mod weaklib_setup;

pub use coulomb::{
    coulomb_set_context, do_mui_coulomb, do_vs_coulomb, eval_mui_coulomb,
    eval_mui_coulomb_with_derivs, eval_vs_coulomb, eval_vs_coulomb_with_derivs,
    CoulombInfo,
};
pub use ecapnuc::eval_ecapnuc_rate;
pub use ecapture::{
    eval_ecapture_pair, eval_ecapture_pair_with_derivs,
    eval_ecapture_pair_with_tables, SpecialWeakRates,
};
pub use loader::{EcaptureTables, RatesCatalog, SuzukiTable, WeakTable};
pub use other_screening::{OtherScreening, ScreenInfo, Screening};
pub use pycno::{eval_fl_epsnuc_3alf, eval_fl_epsnuc_3alf_with_derivs};
pub use ratelib::eval_analytic_rate;
pub use raw_rates::{
    eval_interp_rate_table, eval_reaclib_handle, eval_reaclib_range,
    eval_reaction_raw, eval_reaction_raw_with_overrides,
    eval_reaction_raw_with_table_policy, get_reaclib_rate_and_dlnt,
    set_raw_rate, set_raw_rate_with, set_raw_rates, set_raw_rates_with,
    OtherRateGet, RateTable1D,
};
pub use screen::{
    screen5_init_az_info, screen_extended, screen_init_az_info, screen_pair,
    screen_salpeter,
};
pub use screen_chugunov::screen_chugunov;
pub use tfactors::{
    compute_rev_ratio_coeff1, eval_reaclib_inverse_ratio,
    eval_reaclib_inverse_term, eval_reaclib_terms,
    eval_reaclib_terms_with_mode, get_partition_fcn_indx, TFactors, TPART,
};
pub use types::{
    is_weak_reaction, CoulombMuiOption, CoulombVsOption, RatesError,
    ReaclibTerm, ReactionInfo, ScreenEval, ScreeningMode, WeakRateEval,
    DEFAULT_REACLIB_MIN_T9, LOW_T9_PP_CUTOFF, MAX_LN_LAMBDA,
    NUM_BUNDLED_REACTIONS, NUM_PREDEFINED_REACTIONS,
};
pub use user_tables::{
    load_user_weak_tables, read_rate_list, resolve_rate_table_file,
    ActiveWeakTables,
};
pub use weak::{
    eval_weak_reaction_info, eval_weak_reaction_pair,
    eval_weak_reaction_pair_ierr, try_bilinear_interp_2d, try_eval_suzuki_one,
    try_eval_weak_reaction_with_table, try_eval_weak_reaction_with_table_ierr,
    set_weaklib_blend, try_eval_weaklib_one, weaklib_blend,
    WeaklibBlendControls,
};
