// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust bolometric and synthetic stellar photometry (`colors`) for
//! SPYRES.
//!
//! Ports upstream MESA `colors` (`colors_def.f90`, `colors_lib.f90`,
//! `bolometric.f90`, `synthetic.f90`, `hermite_interp.f90`,
//! `linear_interp.f90`, `knn_interp.f90`, `colors_utils.f90`, and
//! `colors_history.f90`) into Safe Rust (`#![forbid(unsafe_code)]`) with
//! generic [`RealScalar`] (`f64` and `DualOrder1<N>`) automatic
//! differentiation and `rayon` multi-model batch evaluation.
//!
//! ## Submodules
//! - [`types`]: Scalar trait [`RealScalar`], [`MagSystem`] (`Vega`, `Ab`,
//!   `St`), [`SedInterpMethod`] (`Hermite`, `Linear`, `Knn`), error types, and
//!   physical constants (`D_10PC_CM`, `Z_OVER_X_REF_GS98`).
//! - [`filters_data`]: Built-in 7-band Johnson filter curves (`B, I, J, M, R,
//!   U, V`) and precomputed Vega, AB, and ST zero-point fluxes.
//! - [`utils`]: Composite non-uniform Simpson (`simpson_integration`,
//!   `simpson_integration_fn`) and trapezoidal (`trapezoidal_integration`)
//!   quadrature, geometric dilution (`dilute_flux`), piecewise-linear filter
//!   resampling (`interpolate_array`), and grid search (`find_interval`,
//!   `compute_interp_radius_lookup`).
//! - [`sed_cube`]: Preloaded 4D `Kurucz2003all` atmosphere SED lookup cube
//!   $(T_{\mathrm{eff}}, \log g, [\mathrm{M/H}], \lambda)$ and lazy singleton
//!   [`builtin_sed_cube`].
//! - [`interp`]: 3D cubic Hermite (`eval_sed_hermite_generic`), log-fallback
//!   trilinear (`eval_sed_trilinear`), and 4-nearest-neighbor inverse-distance
//!   (`eval_sed_knn`) SED interpolators.
//! - [`photometry`]: Bolometric (`calculate_bolometric_phot`), synthetic
//!   photon-counting (`calculate_synthetic`), zero-point, and 10-column
//!   history (`eval_colors`, `eval_colors_dual`, `eval_colors_zones`) kernels.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::many_single_char_names,
    clippy::module_name_repetitions,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

/// The 7-band Johnson filter passbands and zero-point fluxes.
pub mod filters_data;
/// 3D cubic Hermite, trilinear, and 4-NN SED interpolation kernels.
pub mod interp;
/// Dynamic runtime path resolution, filter/Vega/atmosphere loaders, and CSV writer.
pub mod loader;
/// MESA `26.4.1` `colors` data files packaged byte for byte.
pub mod mesa_data;
/// Bolometric, synthetic filter, and 10-column history photometry evaluators.
pub mod photometry;
/// 4D `Kurucz2003all` SED cube container and binary parser.
pub mod sed_cube;
/// Core traits (`RealScalar`), enums (`MagSystem`, `SedInterpMethod`), and
/// error types (`ColorsError`).
pub mod types;
/// Composite Simpson/trapezoidal quadrature, dilution, and grid utilities.
pub mod utils;

// Re-export primary public types, constants, and evaluators at the crate root:
// - Filter curves and column identifiers (`filters_data`)
// - Cubic Hermite basis functions (`interp`)
// - Bolometric, synthetic, and zero-point photometry (`photometry`)
// - 4D SED cube container and built-in Kurucz2003 singleton (`sed_cube`)
// - Scalar trait, magnitude/interpolation enums, and CGS constants (`types`)
// - Quadrature, dilution, resampling, and grid search helpers (`utils`)
pub use filters_data::{
    FilterCurve, COLOR_COLUMN_NAMES, JOHNSON_FILTERS, JOHNSON_FILTER_NAMES,
    NUM_COLORS_OUT, NUM_JOHNSON_FILTERS,
};
pub use interp::{
    h00, h01, h10, h11, hermite_tensor_interp3d, trilinear_interp,
};
pub use loader::{
    colors_history_column_names, get_closest_stellar_models,
    how_many_colors_history_columns, load_filter_file, load_sed_file,
    load_vega_file, ColorsContext, ColorsEvalOutput, ColorsLoadConfig,
    LoadedFilter, SedFileGrid, VegaSpectrum,
};
pub use photometry::{
    calculate_bolometric_phot, calculate_bolometric_phot_mut,
    calculate_synthetic, calculate_synthetic_flux,
    calculate_synthetic_with_csv, compute_ab_zero_point, compute_st_zero_point,
    compute_vega_zero_point, flux_to_magnitude,
};
pub use sed_cube::{builtin_sed_cube, SedCube};
pub use types::{
    ColorsError, MagSystem, RealScalar, SedInterpMethod, D_10PC_CM,
    PARALLEL_ZONE_THRESHOLD, Z_OVER_X_REF_GS98,
};
pub use utils::{
    basename, compute_interp_radius_lookup, dilute_flux, find_bracket_index,
    find_containing_cell, find_interval, find_nearest_point,
    interp_linear_internal, interpolate_array, is_dummy_axis,
    linear_interpolate, mesa_max, mesa_min, remove_dat, resolve_path,
    simpson_integration, simpson_integration_fn, trapezoidal_integration,
    MESA_X86_RUNTIME_NAN,
};

#[cfg(test)]
mod unit_tests;
