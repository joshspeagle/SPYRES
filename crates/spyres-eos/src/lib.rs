// SPDX-License-Identifier: GPL-3.0-or-later
//! Equation of State (`eos`) engine for `SPYRES` (Waves 3a & 3b.1).
//!
//! Provides the canonical 26-slot thermodynamic result schema (`eos_def`),
//! ground-state nuclear binding and ionization energy offsets (`ion_offset`),
//! third-order dual Helmholtz free-energy reduction (`free_energy`),
//! analytical neutral ideal gas plus radiation (`ideal`), $C^2$-continuous
//! polygonal quintic blending (`blend`), Aparicio (1998) 20-point
//! Gauss-Legendre/Gauss-Laguerre relativistic Fermi-Dirac integrals
//! (`gauss_fermi`), Helmholtz biquintic/bicubic electron-positron EOS (`helm`),
//! Potekhin & Chabrier (`pc`) and `Skye` (`skye`) plasma/crystallization EOS,
//! 4D tabulated `OPAL/SCVH` and `FreeEOS` grids (`tables_4d`), Chabrier,
//! Mazevet & Soubiran (`cms`) H/He EOS, full 7-level `eosDT_get` blending
//! (`blend_dt`), and inverse `(P_gas, T)` / $(\rho, E)$ solvers (`inverse`, `eos_pt`).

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
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::unreadable_literal
)]

pub mod blend;
pub mod blend_dt;
pub mod cms;
pub mod eos_ctrls_io;
pub mod eos_def_init;
pub mod eos_init_unwired;
pub mod eos_pt;
pub mod eosdt_other;
pub mod free_energy;
pub mod gamma_de;
pub mod gauss_fermi;
pub mod helm;
pub mod ideal;
pub mod inverse;
pub mod ion_offset;
pub mod other;
pub mod pc;
pub mod skye;
pub mod tables_4d;
pub mod types;

pub use blend::{
    blend_eos_results, do_blend_full_dxa, is_contained, is_contained_scalar,
    min_distance_from_point_to_line_segment, min_distance_to_polygon, quadrant,
    quintic_blend, winding_number,
};
pub use blend_dt::{
    combine_two_eos_components, eos_dt_get, eos_dt_get_component,
    eos_dt_get_from_controls, eos_dt_get_from_weights,
    eos_dt_get_from_weights_with_tables, eos_dt_get_with_hooks,
    eos_dt_get_with_logs, eos_dt_get_zones_with_logs, get_helm_alfa,
    test_one_eosdt_component, try_test_one_eosdt_component, EosComponent,
    EosConfig,
};
pub use cms::{
    eval_cms_eos, eval_cms_eos_from_weights, eval_cms_fixed_x, get_cms_alfa,
    get_cms_for_eosdt_full_dxa, include_cms_radiation, load_eoscms_table,
    CmsConfig, CmsTableSet, CmsXTable, CMS_NUM_XS, CMS_XSTR, CMS_XVALS,
};
pub use eos_ctrls_io::{
    set_default_controls, store_controls, EosControlsState, EosNamelistBuffer,
};
pub use eos_pt::{
    compute_pt_partials, do_safe_get_pgas_t, do_safe_get_pgas_t_with_hooks,
    eos_pt_get, eos_pt_get_pgas, eos_pt_get_pgas_with_bounds,
    eos_pt_get_pgas_with_hooks, eos_pt_get_t, eos_pt_get_t_with_bounds,
    eos_pt_get_t_with_hooks, eos_pt_get_with_linear, get_eos_pt_results,
    get_eos_pt_results_with_hooks, get_pt_args, get_pt_results_using_dt,
    get_pt_results_using_dt_with_hooks, pt_get_f_df, pt_get_f_df_with_hooks,
    EosPtInverseOutput, EosPtOutput,
};
pub use free_energy::{
    compute_derived_quantities, compute_f_ideal_ion, compute_f_rad,
    compute_xne, pack_for_export, pack_for_export_into, sifac_constant,
    thermodynamics_from_free_energy, DerivedThermodynamics,
};
pub use gamma_de::{
    eos_gamma_de_get, eos_gamma_de_get_pt, eos_gamma_dp_get_et,
    eos_gamma_dt_get, eos_gamma_dt_get_p_energy, eos_gamma_prho_get_t_energy,
    eos_gamma_pt_get, eos_gamma_pt_get_rho_energy, get_eos_gamma_de_results,
    radiation_energy, radiation_pressure, try_eos_gamma_de_get_with_log10,
    EosGammaDeOutput, EosGammaDtOutput, EosGammaPtOutput,
};
pub use gauss_fermi::{
    dfermi, dfermi_order1, DQLAG020_WG, DQLAG020_XG, DQLEG020_WG, DQLEG020_XG,
};
pub use helm::{
    do_convert_helm_results, do_convert_helm_results_into,
    eos_convert_helm_results, eos_get_helm_results, eval_helm_coulomb,
    eval_helm_eos, eval_helm_eos_zones, get_helm_for_eosdt_full_dxa,
    get_helm_for_eosdt_into, get_helm_results, get_helm_results_into,
    get_helmeos_results_into, h3, h5, helmeos2, helmeos2_eval, helmeos2aux,
    read_helm_table, write_mesa_helm_cache_bin, CubicBasis1D, HelmCell,
    HelmConfig, HelmTable, HelmThermoVar, HelmVertex, QuinticBasis1D, H_VALID,
    NUM_HELM_RESULTS,
};
pub use ideal::{
    eval_ideal_eos, eval_ideal_eos_from_weights, get_ideal_alfa,
    get_ideal_eos_results_into, get_ideal_for_eosdt_into, ideal_eos_into,
    IDEAL_MASS_FRACTION_LIMIT,
};
pub use inverse::{
    eos_dt_get_rho, eos_dt_get_t, EosInverseOutput, WHICH_OTHER_EGAS,
    WHICH_OTHER_LOG_PTOT,
};
pub use ion_offset::{
    compute_ion_offset, compute_ion_offset_from_za, NIST_IONIZATION_TABLE_EV,
};
pub use pc::{
    do1_into, eval_pc_eos, eval_pc_eos_from_weights, eval_pc_eos_zones,
    get_pc_alfa, get_pc_for_eosdt_into, get_pc_results_into, melange9,
    melange9_inout, Melange9Output, PcConfig,
};
pub use skye::{
    decide_phase, eval_skye_eos, eval_skye_eos_from_weights,
    eval_skye_eos_zones, extrapolate_free_energy, get_skye_alfa,
    get_skye_alfa_simple, get_skye_eos_results_into, get_skye_for_eosdt_into,
    nonideal_corrections, ocp_free_energy, skye_eos_into,
    try_get_skye_alfa_simple, SkyeConfig, SkyeNonidealOutput,
    SkyeSolidMixingRule,
};
pub use tables_4d::{
    check_xeos_interpolation_data, do_eos_interpolations,
    eosdt_relative_data_path, eosdt_table_stem, eosdt_table_stem_with_controls,
    eval_eosdt_table_from_weights, eval_eosdt_table_from_weights_full_dxa,
    eval_free_eos, eval_opal_scvh_eos, eval_xtable, format_xz_str,
    get1_eosdt_for_x, get1_eosdt_results, get_eosdt_table_filenames,
    get_free_eos_alfa, get_opal_scvh_alfa_and_partials, locate_log_q,
    locate_log_t, make_xeos_interpolation_data,
    validate_bundled_eosdt_table_controls, DtXzInfo, EosDtTableKind,
    EosDtTableSet, EosDtVertex, EosDtXzTable, FreeEosConfig, OpalScvhConfig,
    NUM_EOS_TABLE_VALS,
};
pub use types::{
    EosError, EosEvalOutput, EOS_BASIC_RESULT_NAMES, I_CHI_RHO, I_CHI_T, I_CP,
    I_CV, I_DE_DRHO, I_DS_DRHO, I_DS_DT, I_ETA, I_FRAC_CMS, I_FRAC_FREE_EOS,
    I_FRAC_HELM, I_FRAC_IDEAL, I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE,
    I_GAMMA1, I_GAMMA3, I_GRAD_AD, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS, I_LN_S, I_MU, I_PHASE, NUM_EOS_BASIC_RESULTS,
    NUM_EOS_D_DXA_RESULTS, NUM_EOS_FRAC_RESULTS,
};

/// Emulate x86-64 SSE2 `cvttsd2si %xmm, %r32` used by Fortran `int(...)`
/// (`-march=x86-64 -O2`): truncates toward zero when in `[-2^31, 2^31 - 1]`
/// and returns `i32::MIN as isize` (`0x8000_0000`) on `NaN`, `±Inf`, or
/// overflow (`#1148`, `#1242`, `#1254`).
#[inline]
#[must_use]
pub(crate) fn fortran_cvttsd2si(pos: f64) -> isize {
    if pos > -2_147_483_649.0 && pos < 2_147_483_648.0 {
        (pos as i32) as isize
    } else {
        i32::MIN as isize
    }
}

/// Validate `int(Zion)` bounds (`1..=1000`) for MESA `pre_z` lookups
/// (`math/public/math_def.f90:max_precomp_ints = 1000`, `#169`,
/// `#1242`, `#1259`).
#[inline]
pub(crate) fn checked_pre_z_f64(
    zion: f64,
    context: &'static str,
) -> Result<f64, crate::types::EosError> {
    if !zion.is_finite() {
        return Err(crate::types::EosError::InvalidState {
            context,
            detail: format!(
                "non-finite nuclear charge Z={zion} indexing pre_z(1:1000) (#43, #1242)"
            ),
        });
    }
    let truncated = zion.trunc();
    if !(1.0..=1000.0).contains(&truncated) {
        return Err(crate::types::EosError::InvalidState {
            context,
            detail: format!(
                "out-of-range nuclear charge Z={zion} (int={truncated}) indexing pre_z(1:1000) (#43, #1259)"
            ),
        });
    }
    Ok(truncated)
}

#[cfg(test)]
mod unit_tests;
