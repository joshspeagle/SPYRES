// SPDX-License-Identifier: GPL-3.0-or-later
//! Tier A (`spyres-utils`) `PyO3` bindings: IEEE-754 finiteness checks,
//! string normalization, line splitting, and `.net` stream tokenization.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_utils::Token;

/// Returns `True` when scalar `x` is `NaN` or $\pm\infty$.
///
/// Matches upstream MESA `utils_lib::is_bad`.
#[pyfunction]
fn is_bad(x: f64) -> bool {
    spyres_utils::is_bad(x)
}

/// Returns `True` if any element in the 1D `f64` array `xs` is non-finite.
///
/// Inspects the contiguous buffer zero-copy via `spyres_utils::is_bad_slice`.
#[pyfunction]
fn is_bad_array(xs: PyReadonlyArray1<'_, f64>) -> PyResult<bool> {
    let slice = xs
        .as_slice()
        .map_err(|_| PyValueError::new_err("xs must be C-contiguous"))?;
    Ok(spyres_utils::is_bad_slice(slice))
}

/// Replaces non-finite elements in 1D `f64` array `xs` with `replacement`.
///
/// Uses branch-free conditional selection rather than multiplicative masking
/// so `0.0 * NaN` never propagates.
#[pyfunction]
fn replace_bad_nums<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, f64>,
    replacement: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = xs
        .as_slice()
        .map_err(|_| PyValueError::new_err("xs must be C-contiguous"))?;
    Ok(PyArray1::from_vec(
        py,
        spyres_utils::replace_bad_nums(slice, replacement),
    ))
}

/// Replaces underscores with spaces after trimming trailing ASCII `' '` blanks.
///
/// Matches upstream MESA `utils_lib::remove_underbars` (#1119).
#[pyfunction]
fn remove_underbars(text: &str) -> String {
    spyres_utils::remove_underbars(text)
}

/// Splits `line` into `num` entries as upstream `utils_lib::split_line`.
///
/// Raises `ValueError` where upstream would read past the end of `line`.
#[pyfunction]
fn split_line(line: &str, num: usize) -> PyResult<Vec<String>> {
    spyres_utils::split_line(line, num)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Tokenizes MESA `.net` or list text into `(kind_str, value_str)` pairs.
///
/// Returns tokens terminated by `("eof", "")`.
#[pyfunction]
fn tokenize(text: &str) -> Vec<(&'static str, String)> {
    spyres_utils::tokenize(text)
        .into_iter()
        .map(|tok| match tok {
            Token::Name(s) => ("name", s),
            Token::String(s) => ("string", s),
            Token::LeftParen => ("left_paren", "(".to_string()),
            Token::RightParen => ("right_paren", ")".to_string()),
            Token::Comma => ("comma", ",".to_string()),
            Token::Eof => ("eof", String::new()),
        })
        .collect()
}

/// Returns `True` if `token` is a Fortran floating-point literal.
///
/// Recognizes standard IEEE literals, Fortran `D`/`d` exponents, and
/// exponent-less `1.0-10` notation.
#[pyfunction]
fn is_fortran_float_token(token: &str) -> bool {
    spyres_utils::is_fortran_float_token(token)
}

/// Parses a Fortran or IEEE-754 floating-point literal into `f64`.
///
/// Raises `ValueError` if `token` is not a valid floating-point literal.
#[pyfunction]
fn parse_fortran_float(token: &str) -> PyResult<f64> {
    spyres_utils::parse_fortran_float(token)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Parses MESA `test_output` text into a list of tuples
/// `(line_number, section, label, indices, values_array)`.
#[pyfunction]
fn parse_golden_text<'py>(
    py: Python<'py>,
    text: &str,
) -> PyResult<Vec<(usize, String, String, Vec<i64>, Bound<'py, PyArray1<f64>>)>>
{
    let records = spyres_utils::parse_output_text(text)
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

/// Registers Tier A `spyres-utils` functions on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(is_bad, m)?)?;
    m.add_function(wrap_pyfunction!(is_bad_array, m)?)?;
    m.add_function(wrap_pyfunction!(replace_bad_nums, m)?)?;
    m.add_function(wrap_pyfunction!(remove_underbars, m)?)?;
    m.add_function(wrap_pyfunction!(split_line, m)?)?;
    m.add_function(wrap_pyfunction!(tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(is_fortran_float_token, m)?)?;
    m.add_function(wrap_pyfunction!(parse_fortran_float, m)?)?;
    m.add_function(wrap_pyfunction!(parse_golden_text, m)?)?;
    Ok(())
}
