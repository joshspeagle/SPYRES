// SPDX-License-Identifier: GPL-3.0-or-later
//! Canonical data, runtime derived-cache, and MESA test-input directory resolvers.

use std::path::PathBuf;

use crate::env_flags::{is_runtime_cache_disabled, require_zero_skips_enabled};

/// On-disk envelope schema version for runtime derived caches (`FMCENV01`).
pub const RUNTIME_CACHE_SCHEMA_VERSION: u32 = 1;

/// Resolve the canonical immutable `SPYRES` physics data directory (`#1279` & `#132`).
///
/// Precedence:
/// 1. `SPYRES_DATA_DIR` when set and non-empty.
/// 2. `XDG_CACHE_HOME/spyres/data` when `XDG_CACHE_HOME` is set and non-empty.
/// 3. `HOME/.cache/spyres/data` (or `LOCALAPPDATA/spyres/data` on Windows).
///
/// Runtime derived caches are stored separately via [`resolve_spyres_cache_dir`]
/// and never written inside this directory.
#[must_use]
pub fn resolve_spyres_data_dir() -> PathBuf {
    if let Some(val) = std::env::var_os("SPYRES_DATA_DIR") {
        if !val.is_empty() {
            return PathBuf::from(val);
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("spyres").join("data");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("spyres")
                .join("data");
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        if !local.is_empty() {
            return PathBuf::from(local).join("spyres").join("data");
        }
    }
    PathBuf::from(".spyres_data")
}

fn normalize_lexical_path(path: &std::path::Path) -> PathBuf {
    use std::path::Component;
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                let _ = out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn paths_overlap(a: &std::path::Path, b: &std::path::Path) -> bool {
    let na = normalize_lexical_path(a);
    let nb = normalize_lexical_path(b);
    na.starts_with(&nb) || nb.starts_with(&na)
}

/// Resolve the versioned runtime derived-cache directory, or `None` when disabled.
///
/// Returns `None` when [`is_runtime_cache_disabled`] is `true` or when the
/// configured `SPYRES_CACHE_DIR` overlaps [`resolve_spyres_data_dir`].
/// Otherwise resolves `SPYRES_CACHE_DIR/v1`,
/// `XDG_CACHE_HOME/spyres/derived/v1`, `HOME/.cache/spyres/derived/v1`,
/// `LOCALAPPDATA/spyres/derived/v1`, or `.spyres_cache/v1`.
#[must_use]
pub fn resolve_spyres_cache_dir() -> Option<PathBuf> {
    if is_runtime_cache_disabled() {
        return None;
    }
    let ver_dir = format!("v{RUNTIME_CACHE_SCHEMA_VERSION}");
    let candidate = if let Some(val) =
        std::env::var_os("SPYRES_CACHE_DIR").filter(|v| !v.is_empty())
    {
        let base = PathBuf::from(val);
        if base.file_name().and_then(|s| s.to_str()) == Some(ver_dir.as_str()) {
            base
        } else {
            base.join(&ver_dir)
        }
    } else if let Some(xdg) =
        std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty())
    {
        PathBuf::from(xdg)
            .join("spyres")
            .join("derived")
            .join(&ver_dir)
    } else if let Some(home) =
        std::env::var_os("HOME").filter(|v| !v.is_empty())
    {
        PathBuf::from(home)
            .join(".cache")
            .join("spyres")
            .join("derived")
            .join(&ver_dir)
    } else if let Some(local) =
        std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty())
    {
        PathBuf::from(local)
            .join("spyres")
            .join("derived")
            .join(&ver_dir)
    } else {
        PathBuf::from(".spyres_cache").join(&ver_dir)
    };
    let data_dir = resolve_spyres_data_dir();
    if paths_overlap(&candidate, &data_dir) {
        return None;
    }
    Some(candidate)
}

/// Resolve the upstream MESA release `26.4.1` verification directory (`MESA_DIR` or `mesa_test_inputs`).
#[must_use]
pub fn resolve_mesa_test_inputs_dir() -> PathBuf {
    if let Some(val) = std::env::var_os("MESA_DIR") {
        if !val.is_empty() {
            return PathBuf::from(val);
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("spyres").join("mesa_test_inputs");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("spyres")
                .join("mesa_test_inputs");
        }
    }
    PathBuf::from(".spyres_test_inputs")
}

/// Resolve an upstream MESA test input (`rel_path`) under
/// [`resolve_mesa_test_inputs_dir`].
///
/// # Panics
/// Panics if the target file or directory is absent while `MESA_DIR` is set or
/// zero-skip enforcement is active (default).
#[must_use]
pub fn require_mesa_test_input_path(rel_path: &str) -> Option<PathBuf> {
    let path = resolve_mesa_test_inputs_dir().join(rel_path);
    if path.exists() {
        return Some(path);
    }
    let has_mesa_dir =
        std::env::var_os("MESA_DIR").is_some_and(|v| !v.is_empty());
    assert!(
        !has_mesa_dir && !require_zero_skips_enabled(),
        "missing required upstream MESA test input `{}` (set MESA_DIR, run \
         `spyres data fetch --include-test-inputs`, or set \
         SPYRES_REQUIRE_ZERO_SKIPS=0 to opt out locally)",
        path.display()
    );
    // Reachable only with the opt-out set. The calling test then checks
    // nothing and is still reported as passed, so say so.
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): missing {}; the \
         calling test checks nothing",
        path.display()
    );
    None
}
