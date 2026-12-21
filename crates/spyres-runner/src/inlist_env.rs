// SPDX-License-Identifier: GPL-3.0-or-later
//! Process-boundary environment resolution for `spyres-runner` (`#1841`).
//!
//! Resolves `MESA_INLIST`, `MESA_TEST_SUITE_RESOLUTION_FACTOR`, `MESA_DIR`,
//! and `SPYRES_BENCH_LOG` once at the runner boundary so Layer 0-3 simulation
//! crates receive explicit options instead of reading runner env vars.

use std::path::PathBuf;

use spyres_star::controls::StarError;
use spyres_star::init::run_star_support_extra::{
    parse_resolution_factor, resolve_inlist_fname_with,
};
use spyres_star::inlist::parser::InlistLoadOptions;

/// Resolves `MESA_DIR` from the process environment, treating empty or
/// whitespace-only values as unset.
#[must_use]
pub fn resolve_mesa_dir_env() -> Option<PathBuf> {
    std::env::var("MESA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
}

/// Resolves the entry inlist filename from CLI argv and `MESA_INLIST`.
#[must_use]
pub fn resolve_inlist_fname(use_mesa_inlist: bool) -> String {
    let cli_arg = std::env::args().nth(1);
    let env_val = std::env::var("MESA_INLIST").ok();
    resolve_inlist_fname_with(
        use_mesa_inlist,
        cli_arg.as_deref(),
        None,
        env_val.as_deref(),
    )
}

/// Parses `MESA_TEST_SUITE_RESOLUTION_FACTOR` from the process environment
/// using the canonical `spyres-star` parser (`star/job/run_star_support.f90:3647-3655`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if the variable is non-blank and invalid.
pub fn resolve_resolution_factor_env() -> Result<Option<f64>, StarError> {
    parse_resolution_factor(
        std::env::var("MESA_TEST_SUITE_RESOLUTION_FACTOR")
            .ok()
            .as_deref(),
    )
}

/// Populates `load_opts.resolution_factor` from
/// `MESA_TEST_SUITE_RESOLUTION_FACTOR` when not already set explicitly.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if the variable is non-blank and invalid.
pub fn apply_runner_inlist_env(
    mut load_opts: InlistLoadOptions,
) -> Result<InlistLoadOptions, StarError> {
    if load_opts.resolution_factor.is_none() {
        load_opts.resolution_factor = resolve_resolution_factor_env()?;
    }
    Ok(load_opts)
}

/// Returns whether `SPYRES_BENCH_LOG` is set in the process environment.
#[must_use]
pub fn resolve_bench_log_enabled() -> bool {
    std::env::var_os("SPYRES_BENCH_LOG").is_some()
}
