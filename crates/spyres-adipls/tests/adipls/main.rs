// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `adipls` for `spyres-adipls`.

#![forbid(unsafe_code)]

mod adipls_module_hex;
mod captures_parity;
mod ci_a1;
mod ci_a2a;
mod ci_a2b;
mod core_171;
mod cov3c_adipls_coverage;
mod fitting_point_oracle;
mod gensr_ode;
mod gensr_oracle;
mod kiner_oracle;
mod modes_parity;
mod ofiles_units;
mod parameter_call;
mod program;
mod solver_oracle;
mod srdist_main;
mod srdist_oracle;
mod state_carry_oracle;
mod taps_parity;
mod text_outputs;

/// A new empty directory for the files an ADIPLS call writes
/// (`gensr/ofiles.c.f`), so that tests do not write into the crate.
pub(crate) fn io_dir() -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    // Cargo's per-target scratch directory, so the files do not pile up in
    // the system temporary directory.
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "spyres_adipls_io_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create ADIPLS io dir");
    dir
}

