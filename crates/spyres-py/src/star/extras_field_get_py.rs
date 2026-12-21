// SPDX-License-Identifier: GPL-3.0-or-later
//! Read-only PyO3 bindings for generic `s%` field lookup (`#1832`).

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use spyres_star::{
    star_field_catalog, star_get_field, FieldDescriptor, FieldLookupError,
    StarFieldValue,
};

use crate::star::star_py::PyStarModel;

fn make_readonly<'py>(obj: Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
    obj.getattr("flags")?.setattr("writeable", false)?;
    Ok(obj.unbind())
}

/// Converts a [`StarFieldValue`] into an immutable Python object or read-only
/// NumPy array.
pub(crate) fn star_field_value_to_py(
    py: Python<'_>,
    value: StarFieldValue,
) -> PyResult<Py<PyAny>> {
    match value {
        StarFieldValue::F64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        StarFieldValue::I64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        StarFieldValue::Usize(v) => {
            Ok(v.into_pyobject(py)?.into_any().unbind())
        }
        StarFieldValue::Bool(v) => {
            Ok(v.into_pyobject(py)?.to_owned().into_any().unbind())
        }
        StarFieldValue::Str(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        StarFieldValue::None => Ok(py.None()),
        StarFieldValue::F64Vec(v) => {
            let arr = PyArray1::from_vec(py, v);
            make_readonly(arr.into_any())
        }
        StarFieldValue::I64Vec(v) => {
            let arr = PyArray1::from_vec(py, v);
            make_readonly(arr.into_any())
        }
        StarFieldValue::BoolVec(v) => {
            let arr = PyArray1::from_vec(py, v);
            make_readonly(arr.into_any())
        }
        StarFieldValue::StrVec(v) => {
            let tup = PyTuple::new(py, v)?;
            Ok(tup.into_any().unbind())
        }
        StarFieldValue::F64Matrix { rows, cols, data } => {
            let arr = PyArray1::from_vec(py, data)
                .reshape([rows, cols])
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            make_readonly(arr.into_any())
        }
    }
}

/// Converts a [`FieldLookupError`] into `KeyError` (unmapped) or `ValueError`
/// (mapped but unavailable).
pub(crate) fn field_lookup_err_to_py(err: FieldLookupError) -> PyErr {
    match err {
        FieldLookupError::Unmapped { .. } => PyKeyError::new_err(err.to_string()),
        FieldLookupError::Unavailable { .. } => {
            PyValueError::new_err(err.to_string())
        }
    }
}

/// Converts a static slice of [`FieldDescriptor`] entries into a list of
/// plain Python dictionaries.
pub(crate) fn descriptors_to_py_list(
    py: Python<'_>,
    entries: &'static [FieldDescriptor],
) -> PyResult<Py<PyList>> {
    let out = PyList::empty(py);
    for entry in entries {
        let d = PyDict::new(py);
        d.set_item("mesa_name", entry.mesa_name)?;
        d.set_item("status", entry.status)?;
        d.set_item("transform", entry.transform)?;
        d.set_item("issues", PyTuple::new(py, entry.issues)?)?;
        d.set_item("readable", entry.readable)?;
        d.set_item("unavailable_reason", entry.unavailable_reason)?;
        out.append(d)?;
    }
    Ok(out.unbind())
}

/// Read-only view exposing `s%` fields by MESA `26.4.1` name on a
/// [`PyStarModel`].
#[pyclass(name = "StarFieldView")]
pub struct PyStarFieldView {
    model: Py<PyStarModel>,
}

#[pymethods]
impl PyStarFieldView {
    /// Creates a read-only field view borrowing `model` via Python refcount.
    #[new]
    fn new(model: Py<PyStarModel>) -> Self {
        Self { model }
    }

    /// Returns the read-only value of `name` (`KeyError` if unmapped,
    /// `ValueError` if unavailable).
    fn get(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        let model_ref = self.model.borrow(py);
        let value =
            star_get_field(&model_ref.inner, name).map_err(field_lookup_err_to_py)?;
        star_field_value_to_py(py, value)
    }

    /// Returns descriptor metadata for all `star` migration-map field rows.
    #[staticmethod]
    fn catalog(py: Python<'_>) -> PyResult<Py<PyList>> {
        descriptors_to_py_list(py, star_field_catalog())
    }
}

/// Reads a `star_info` (`s%`) field by MESA `26.4.1` name from `model`.
#[pyfunction]
#[pyo3(name = "star_get_field")]
fn py_star_get_field(
    py: Python<'_>,
    model: &PyStarModel,
    name: &str,
) -> PyResult<Py<PyAny>> {
    let value =
        star_get_field(&model.inner, name).map_err(field_lookup_err_to_py)?;
    star_field_value_to_py(py, value)
}

/// Returns descriptor metadata for all `star` migration-map field rows.
#[pyfunction]
#[pyo3(name = "star_field_catalog")]
fn py_star_field_catalog(py: Python<'_>) -> PyResult<Py<PyList>> {
    descriptors_to_py_list(py, star_field_catalog())
}

/// Registers `StarFieldView`, `star_get_field`, and `star_field_catalog`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStarFieldView>()?;
    m.add_function(wrap_pyfunction!(py_star_get_field, m)?)?;
    m.add_function(wrap_pyfunction!(py_star_field_catalog, m)?)?;
    Ok(())
}
