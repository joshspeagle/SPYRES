// SPDX-License-Identifier: GPL-3.0-or-later
//! Read-only PyO3 bindings for generic `b%` field lookup (`#1832`).

use pyo3::prelude::*;
use pyo3::types::PyList;
use spyres_binary::{binary_field_catalog, binary_get_field};

use super::binary_system_py::PyBinarySystem;
use crate::star::extras_field_get_py::{
    descriptors_to_py_list, field_lookup_err_to_py, star_field_value_to_py,
};

/// Read-only view exposing `b%` fields by MESA `26.4.1` name on a
/// [`PyBinarySystem`].
#[pyclass(name = "BinaryFieldView")]
pub struct PyBinaryFieldView {
    system: Py<PyBinarySystem>,
}

#[pymethods]
impl PyBinaryFieldView {
    /// Creates a read-only field view borrowing `system` via Python refcount.
    #[new]
    fn new(system: Py<PyBinarySystem>) -> Self {
        Self { system }
    }

    /// Returns the read-only value of `name` (`KeyError` if unmapped,
    /// `ValueError` if unavailable).
    fn get(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        let sys_ref = self.system.borrow(py);
        let value = binary_get_field(&sys_ref.inner, name)
            .map_err(field_lookup_err_to_py)?;
        star_field_value_to_py(py, value)
    }

    /// Returns descriptor metadata for all `binary` migration-map field rows.
    #[staticmethod]
    fn catalog(py: Python<'_>) -> PyResult<Py<PyList>> {
        descriptors_to_py_list(py, binary_field_catalog())
    }
}

/// Reads a `binary_info` (`b%`) field by MESA `26.4.1` name from `system`.
#[pyfunction]
#[pyo3(name = "binary_get_field")]
fn py_binary_get_field(
    py: Python<'_>,
    system: &PyBinarySystem,
    name: &str,
) -> PyResult<Py<PyAny>> {
    let value = binary_get_field(&system.inner, name)
        .map_err(field_lookup_err_to_py)?;
    star_field_value_to_py(py, value)
}

/// Returns descriptor metadata for all `binary` migration-map field rows.
#[pyfunction]
#[pyo3(name = "binary_field_catalog")]
fn py_binary_field_catalog(py: Python<'_>) -> PyResult<Py<PyList>> {
    descriptors_to_py_list(py, binary_field_catalog())
}

/// Registers `BinaryFieldView`, `binary_get_field`, and `binary_field_catalog`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBinaryFieldView>()?;
    m.add_function(wrap_pyfunction!(py_binary_get_field, m)?)?;
    m.add_function(wrap_pyfunction!(py_binary_field_catalog, m)?)?;
    Ok(())
}
