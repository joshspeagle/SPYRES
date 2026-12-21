// SPDX-License-Identifier: GPL-3.0-or-later
//! 1D stellar structure, evolution, hydrodynamics, pulsation exports,
//! diffusion/rotation, E2E test-suite drivers, and test-side extras adapters
//! (`spyres._rust`).

use pyo3::prelude::*;

/// Shared adapter state, [`PyStarExtrasAdapter`] setup, and
/// `run_with_star_extras`.
pub mod extras_adapter_setup_py;
/// [`StarExtras`] trait implementation for [`PyStarExtrasAdapter`].
pub mod extras_adapter_trait_py;
/// Directive, surface-cut, `other_adjust_mdot`, and `other_timestep_limit`
/// parsers.
pub mod extras_directives_py;
/// `PyO3` trait adapters for Python `other_*` physics and mesh hooks.
pub mod extras_hooks_py;
/// Read-only generic `s%` field accessor bindings (`#1832`).
pub mod extras_field_get_py;
/// Per-cell `other_screening` and `other_kap_get` bridges for test-side extras.
pub mod extras_micro_hooks_py;
/// Ordered `star_lib` calls (`ops`) and continuations requested by
/// test-side extras hooks.
pub mod extras_ops_py;
/// `PyRspBuildContext` wrapper and full `GYRE` mode eigensolver helpers.
pub mod extras_rsp_py;
/// Radial/composition `star_info` snapshot assembly and `star_extras_snapshot`.
pub mod extras_snapshot_arrays_py;
/// Pre-load and read-only scalar `star_info` snapshot builders (`PreLoadStarState`).
pub mod extras_snapshot_scalars_py;
/// Unit tests for `extras_*_py` directives and profile cadence logic.
#[cfg(test)]
mod extras_tests;
/// Python dictionary -> `StarModel` mutation bridge and
/// `star_apply_extras_updates`.
pub mod extras_updates_py;
/// Shared `PyO3` helpers for `override_control` and provenance export.
pub(crate) mod provenance_py;
/// Domain bindings for `star` diffusion, rotation, premix, predictive mixing,
/// and phase separation.
pub mod star_diffusion_rot_py;
/// PyO3 bindings for `star` end-to-end `inlist` parsing and `test_suite` runner.
pub mod star_e2e_py;
/// Internal helper routines for [`star_py::PyStarModel`].
pub mod star_helpers_py;
/// Domain bindings for `star` HLLC hydrodynamics and `RSP2` turbulent convection.
pub mod star_hydro_rsp2_py;
/// `star_lib` subset for test-side model builders (`StarLibModel`).
pub mod star_lib_py;
/// Domain bindings for `star` pulsation grids, file exporters, and mode
/// solvers.
pub mod star_pulse_export_py;
/// Tier A/B/C bindings for `star` (stellar structure, ZAMS/pre-MS, I/O, microphysics).
pub mod star_py;

/// Registers all stellar structure and test-side extras bindings on
/// `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    star_py::register(m)?;
    star_lib_py::register(m)?;
    extras_rsp_py::register(m)?;
    extras_snapshot_scalars_py::register(m)?;
    extras_snapshot_arrays_py::register(m)?;
    extras_updates_py::register(m)?;
    extras_field_get_py::register(m)?;
    star_e2e_py::register(m)?;
    star_diffusion_rot_py::register(m)?;
    star_hydro_rsp2_py::register(m)?;
    star_pulse_export_py::register(m)?;
    Ok(())
}
