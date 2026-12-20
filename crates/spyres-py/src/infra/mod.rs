// SPDX-License-Identifier: GPL-3.0-or-later
//! Data hashing, table conversion, parsing, tracing, mathematical parity
//! probes, and feature-gated batch benchmark `PyO3` bindings (`spyres._rust`).

use pyo3::prelude::*;

/// Batch PyO3 bindings for the four-stage benchmark suite (`bench` feature).
#[cfg(feature = "bench")]
pub mod bench_batch_py;
/// Data bindings for `.safetensors` table conversion, `SHA-256` hashing, and
/// physical constants probes.
pub mod data_py;
/// Level-2 exact-hex test-suite probes for `gyre` and `adipls`.
#[cfg(feature = "dev-probes")]
pub mod gyre_adipls_hex_probe_py;
/// Level-2 exact-hex test-suite probes for `mtx`, `interp_1d`, and `interp_2d`.
#[cfg(feature = "dev-probes")]
pub mod interp_mtx_hex_probe_py;
/// Level-2 exact-hex test-suite probes for `math` and `auto_diff`.
#[cfg(feature = "dev-probes")]
pub mod math_hex_probe_py;
/// Reference-vector `Strict` digest, `Fast`-vs-`Strict` audit, and dispatch
/// timing.
#[cfg(feature = "dev-probes")]
pub mod math_vec_audit_py;
/// Level-2 exact-hex test-suite probe for `num`.
#[cfg(feature = "dev-probes")]
pub mod num_hex_probe_py;
/// Tier A (`spyres-schema`) bindings for `.defaults`, columns, and namelists.
pub mod schema_parse_py;
/// Level-2 exact-hex test-suite probe for `star`.
#[cfg(feature = "dev-probes")]
pub mod star_hex_probe_py;
/// Dev-probe (`spyres-testing`, `dev-probes` feature) bindings for
/// `test_output` parsing.
#[cfg(feature = "dev-probes")]
pub mod testing_parse_py;
/// PyO3 bindings for `spyres trace` (`star`, `binary`, `astero`) and MESA log
/// reading.
pub mod trace_py;
/// Tier A (`spyres-utils`) bindings for IEEE-754 finiteness, strings, lexer,
/// and Fortran float tokenization.
pub mod utils_parse_py;

/// Registers infrastructure, probe, tracing, and optional benchmark bindings
/// on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    utils_parse_py::register(m)?;
    #[cfg(feature = "dev-probes")]
    testing_parse_py::register(m)?;
    schema_parse_py::register(m)?;
    data_py::register(m)?;
    #[cfg(feature = "dev-probes")]
    gyre_adipls_hex_probe_py::register(m)?;
    #[cfg(feature = "dev-probes")]
    interp_mtx_hex_probe_py::register(m)?;
    #[cfg(feature = "dev-probes")]
    math_hex_probe_py::register(m)?;
    #[cfg(feature = "dev-probes")]
    math_vec_audit_py::register(m)?;
    #[cfg(feature = "dev-probes")]
    num_hex_probe_py::register(m)?;
    #[cfg(feature = "dev-probes")]
    star_hex_probe_py::register(m)?;
    trace_py::register(m)?;
    #[cfg(feature = "bench")]
    bench_batch_py::register(m)?;
    Ok(())
}
