// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `mtx` for `spyres-mtx`.

#![forbid(unsafe_code)]

mod band_lapack;
mod band_multiply_xa_oracle;
mod block;
mod fortran_io;
mod lapack_zlapack_coverage;
mod lina_dgeev_oracle;
mod mtx_161_parity;
mod mtx_core;
mod mtx_module_hex;
mod mtx_nonlapack_coverage;
mod mtx_r2_oracle;

/// `DGBSVX_wrapper.f90` writes `bands.data`, `lower.data`, `upper.data` and
/// `diagonal.data` into the working directory on (near-)singular systems,
/// as upstream does. Every test that can reach that path first moves the
/// process into the Cargo scratch directory so the files stay out of the
/// source tree.
pub(crate) fn enter_dump_dir() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::env::set_current_dir(env!("CARGO_TARGET_TMPDIR"))
            .expect("chdir to CARGO_TARGET_TMPDIR");
    });
}
