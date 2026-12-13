// SPDX-License-Identifier: GPL-3.0-or-later
//! Level-2 exact-hex test-suite probes for `gyre` and `adipls`.

use std::fs;
use std::path::Path;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_adipls::adipls_setobs::run_adipls_test_suite_from_fgong;
use spyres_gyre::mesa::run_gyre_test_suite_values;
use spyres_math::{math_init, with_numerics_mode, NumericsMode};

/// Runs MESA `gyre/test` (`read_model` and `set_model`, `l = 0, 1`) in
/// `NumericsMode::Strict` and returns the 136 flattened `(freq_uhz, e_norm)`
/// IEEE-754 outputs (`#170`).
#[pyfunction]
pub fn gyre_test_suite_values(
    py: Python<'_>,
    mesa_test_inputs_dir: &str,
) -> PyResult<Vec<f64>> {
    let base = Path::new(mesa_test_inputs_dir);
    let gyre_in_path = base.join("gyre/test/gyre.in");
    let model_path = base.join("gyre/test/model.dat");
    let gyre_dir = base.join("gyre/gyre").to_string_lossy().into_owned();
    py.detach(move || {
        let gyre_in = fs::read_to_string(&gyre_in_path).map_err(|err| {
            format!("failed to read `{}`: {err}", gyre_in_path.display())
        })?;
        let model_text = fs::read_to_string(&model_path).map_err(|err| {
            format!("failed to read `{}`: {err}", model_path.display())
        })?;
        with_numerics_mode(NumericsMode::Strict, || {
            math_init();
            run_gyre_test_suite_values(&gyre_in, &model_text, &gyre_dir)
                .map_err(|err| format!("GYRE test suite failed: {err}"))
        })
    })
    .map_err(PyValueError::new_err)
}

/// Runs MESA `adipls/test` (`fgong-amdl.d` -> `get-input` -> `adipls.c.d` ->
/// `set-obs.d 16`) in `NumericsMode::Strict` and returns the 92 flattened
/// `(frq_uhz, ekin)` IEEE-754 outputs (`#171`).
#[pyfunction]
pub fn adipls_test_suite_values(
    py: Python<'_>,
    mesa_test_inputs_dir: &str,
) -> PyResult<Vec<f64>> {
    let base = Path::new(mesa_test_inputs_dir);
    let fgong_path = base.join("adipls/test/Gemma.fgong");
    let in_path = base.join("adipls/test/adipls.c.in");
    py.detach(move || {
        let fgong_raw = fs::read_to_string(&fgong_path).map_err(|err| {
            format!("failed to read `{}`: {err}", fgong_path.display())
        })?;
        let adipls_in_raw = fs::read_to_string(&in_path).map_err(|err| {
            format!("failed to read `{}`: {err}", in_path.display())
        })?;
        with_numerics_mode(NumericsMode::Strict, || {
            math_init();
            run_adipls_test_suite_from_fgong(&fgong_raw, &adipls_in_raw)
                .map_err(|err| format!("ADIPLS test suite failed: {err}"))
        })
    })
    .map_err(PyValueError::new_err)
}

/// Registers Level-2 exact-hex test-suite probes for `gyre` and `adipls`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gyre_test_suite_values, m)?)?;
    m.add_function(wrap_pyfunction!(adipls_test_suite_values, m)?)?;
    Ok(())
}
