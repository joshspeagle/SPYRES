// SPDX-License-Identifier: GPL-3.0-or-later
//! Dev-probe (`spyres-testing`, `dev-probes` feature) `PyO3` bindings:
//! `test_output` file parsing (`#1841`).

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Parses MESA golden `test_output` text into a list of tuples
/// `(line_number, section, label, indices, values_array)`.
#[pyfunction]
fn parse_golden_text<'py>(
    py: Python<'py>,
    text: &str,
) -> PyResult<Vec<(usize, String, String, Vec<i64>, Bound<'py, PyArray1<f64>>)>>
{
    let records = spyres_testing::parse_golden_text(text)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(records
        .into_iter()
        .map(|r| {
            (
                r.line_number,
                r.section,
                r.label,
                r.indices,
                PyArray1::from_vec(py, r.values),
            )
        })
        .collect())
}

/// Registers `dev-probes` `spyres-testing` parser functions on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_golden_text, m)?)?;
    Ok(())
}
