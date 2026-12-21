// SPDX-License-Identifier: GPL-3.0-or-later
//! Interacting binary evolution, asteroseismology, `ADIPLS`, and `GYRE` `PyO3`
//! bindings (`spyres._rust`).

use pyo3::prelude::*;

/// PyO3 bindings for astero's ADIPLS interface (test-side extras).
pub mod astero_adipls_py;
/// PyO3 adapter for an `astero` case's own `set_param` (test-side extras).
pub mod astero_case_hooks_py;
/// PyO3 bindings for astero's GYRE interface (`astero/private/gyre_support.f90`).
pub mod astero_gyre_py;
/// Domain bindings for `astero` search-control parsing and optimization drivers.
pub mod astero_opt_py;
/// Domain bindings for `astero` seismic scaling relations, surface corrections,
/// separation ratios, and $\chi^2$ scoring.
pub mod astero_seism_py;
/// Thread-safe [`BinaryExtras`] callback adapter and `run_with_binary_extras`.
pub mod binary_extras_adapter_py;
/// MESA `binary_info` snapshot builder and `binary_extras_snapshot`.
pub mod binary_extras_snapshot_py;
/// Read-only generic `b%` field accessor bindings (`#1832`).
pub mod binary_field_get_py;
/// Domain bindings for `binary` orbital mechanics, RLOF, tides, and timestepping.
pub mod binary_physics_py;
/// `PyO3` wrapper class (`RustBinarySystem`) for [`spyres_binary::BinarySystem`].
pub mod binary_system_py;
/// GYRE's `gyre_mesa_m` interface for test-side star extras (`#170`).
pub mod gyre_mesa_py;

/// Registers all binary evolution, asteroseismology, `ADIPLS`, and `GYRE`
/// bindings on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    binary_system_py::register(m)?;
    binary_physics_py::register(m)?;
    binary_extras_snapshot_py::register(m)?;
    binary_field_get_py::register(m)?;
    astero_seism_py::register(m)?;
    astero_opt_py::register(m)?;
    astero_adipls_py::register(m)?;
    astero_gyre_py::register(m)?;
    gyre_mesa_py::register(m)?;
    Ok(())
}
