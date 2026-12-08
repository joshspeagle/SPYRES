// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of `eos/private/eos_initialize.f90::Init_eos`
//! (`:26-73`) and the remaining 4 `eos/public/eos_lib.f90` routines
//! (`eos_init` `:29-39`, `num_eos_files_loaded` `:872-879`,
//! `eos_get_control_namelist` `:882-894`, `eos_set_control_namelist` `:896-908`).

use std::fs;
use std::path::{Path, PathBuf};

use crate::eos_ctrls_io::{
    get_eos_controls, set_eos_controls, EosControlsState,
};
use crate::eos_def_init::eos_def_init;
use crate::eos_def_init::EosDefState;
use crate::helm::table::HelmTable;
use crate::types::EosError;

/// Initializes global EOS table cache paths, ensures cache directories exist
/// when `use_cache` is true, initializes [`HelmTable::builtin`], and sets
/// `state` via [`eos_def_init`] (`eos/private/eos_initialize.f90:26-73`).
///
/// No-op if `state.eos_root_is_initialized` is already true.
///
/// # Errors
/// Returns [`EosError::TableIo`] if creating cache directories or loading
/// `HelmTable` fails.
pub fn init_eos(
    state: &mut EosDefState,
    eosdt_cache_dir_in: &str,
    use_cache: bool,
    mesa_data_dir: &Path,
    mesa_caches_dir: Option<&Path>,
    mesa_temp_caches_dir: Option<&Path>,
) -> Result<&'static HelmTable, EosError> {
    if state.eos_root_is_initialized {
        return HelmTable::builtin();
    }

    let eosdt_data_dir = mesa_data_dir.join("eosDT_data");
    let resolved_cache_dir = if use_cache {
        let dir = if !eosdt_cache_dir_in.trim().is_empty() {
            PathBuf::from(eosdt_cache_dir_in.trim())
        } else if let Some(mc) =
            mesa_caches_dir.filter(|p| !p.as_os_str().is_empty())
        {
            mc.join("eosDT_cache")
        } else {
            eosdt_data_dir.join("cache")
        };
        fs::create_dir_all(&dir).map_err(|e| EosError::TableIo {
            context: "Init_eos",
            detail: format!("failed mkdir {}: {e}", dir.display()),
        })?;
        if let Some(temp_root) = mesa_temp_caches_dir {
            let temp_cache = temp_root.join("eosDT_cache");
            fs::create_dir_all(&temp_cache).map_err(|e| EosError::TableIo {
                context: "Init_eos",
                detail: format!("failed mkdir {}: {e}", temp_cache.display()),
            })?;
        }
        dir.display().to_string()
    } else {
        String::new()
    };

    let ht = HelmTable::builtin()?;
    let mut fresh = eos_def_init();
    fresh.use_cache_for_eos = use_cache;
    fresh.eosdt_cache_dir = resolved_cache_dir;
    fresh.eosdt_temp_cache_dir = mesa_temp_caches_dir
        .map_or_default(|p| p.join("eosDT_cache").display().to_string());
    fresh.eos_root_is_initialized = true;
    *state = fresh;
    Ok(ht)
}

/// Public entry wrapper delegating to [`init_eos`]
/// (`eos/public/eos_lib.f90:29-39`).
///
/// # Errors
/// Propagates any [`EosError`] from [`init_eos`].
pub fn eos_init(
    state: &mut EosDefState,
    eosdt_cache_dir: &str,
    use_cache: bool,
    mesa_data_dir: &Path,
    mesa_caches_dir: Option<&Path>,
    mesa_temp_caches_dir: Option<&Path>,
) -> Result<&'static HelmTable, EosError> {
    init_eos(
        state,
        eosdt_cache_dir,
        use_cache,
        mesa_data_dir,
        mesa_caches_dir,
        mesa_temp_caches_dir,
    )
}

/// Counts loaded `(eosDT_XZ_loaded, FreeEOS_XZ_loaded)` slices
/// (`eos/public/eos_lib.f90:872-879`).
#[must_use]
pub fn num_eos_files_loaded(state: &EosDefState) -> (usize, usize) {
    let num_dt = state
        .eosdt_xz_loaded
        .iter()
        .flatten()
        .filter(|&&loaded| loaded)
        .count();
    let num_free_eos = state
        .free_eos_xz_loaded
        .iter()
        .flatten()
        .filter(|&&loaded| loaded)
        .count();
    (num_dt, num_free_eos)
}

/// Queries a named `&eos` control value for `handle`
/// (`eos/public/eos_lib.f90:882-894`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if `handle` is inactive/out-of-range or
/// [`get_eos_controls`] fails.
pub fn eos_get_control_namelist(
    state: &EosDefState,
    handle_1based: usize,
    controls: &[Option<EosControlsState>],
    name: &str,
) -> Result<String, EosError> {
    let rq = resolve_handle(state, handle_1based, controls)?;
    get_eos_controls(rq, name)
}

/// Sets a named `&eos` control value for `handle`
/// (`eos/public/eos_lib.f90:896-908`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if `handle` is inactive/out-of-range or
/// [`set_eos_controls`] fails.
pub fn eos_set_control_namelist(
    state: &EosDefState,
    handle_1based: usize,
    controls: &mut [Option<EosControlsState>],
    name: &str,
    val: &str,
) -> Result<(), EosError> {
    if handle_1based == 0
        || handle_1based > state.eos_handles.len()
        || !state.eos_handles[handle_1based - 1].in_use
    {
        return Err(EosError::InvalidState {
            context: "eos_set_control_namelist",
            detail: format!("invalid or inactive eos handle {handle_1based}"),
        });
    }
    let rq = controls
        .get_mut(handle_1based - 1)
        .and_then(Option::as_mut)
        .ok_or_else(|| EosError::InvalidState {
            context: "eos_set_control_namelist",
            detail: format!("missing controls for handle {handle_1based}"),
        })?;
    set_eos_controls(rq, name, val)
}

fn resolve_handle<'a>(
    state: &EosDefState,
    handle_1based: usize,
    controls: &'a [Option<EosControlsState>],
) -> Result<&'a EosControlsState, EosError> {
    if handle_1based == 0
        || handle_1based > state.eos_handles.len()
        || !state.eos_handles[handle_1based - 1].in_use
    {
        return Err(EosError::InvalidState {
            context: "eos_get_control_namelist",
            detail: format!("invalid or inactive eos handle {handle_1based}"),
        });
    }
    controls
        .get(handle_1based - 1)
        .and_then(Option::as_ref)
        .ok_or_else(|| EosError::InvalidState {
            context: "eos_get_control_namelist",
            detail: format!("missing controls for handle {handle_1based}"),
        })
}

#[cfg(test)]
mod tests {
    use super::{
        eos_get_control_namelist, eos_init, eos_set_control_namelist,
        num_eos_files_loaded,
    };
    use crate::eos_ctrls_io::EosControlsState;
    use crate::eos_def_init::eos_def_init;
    use std::path::Path;

    #[test]
    fn smoke_eos_init_and_lib_unwired() {
        let mut state = eos_def_init();
        assert_eq!(num_eos_files_loaded(&state), (0, 0));
        state.eosdt_xz_loaded[0][0] = true;
        state.free_eos_xz_loaded[1][2] = true;
        assert_eq!(num_eos_files_loaded(&state), (1, 1));

        state.eos_handles[0].in_use = true;
        let mut ctrls = vec![Some(EosControlsState::default())];
        eos_set_control_namelist(&state, 1, &mut ctrls, "use_PC", ".true.")
            .unwrap();
        assert_eq!(
            eos_get_control_namelist(&state, 1, &ctrls, "use_PC").unwrap(),
            "T"
        );
        assert!(eos_get_control_namelist(&state, 2, &ctrls, "use_PC").is_err());

        let cache_dir = std::env::temp_dir().join("spyres_eos_init_smoke");
        let _ = eos_init(
            &mut state,
            &cache_dir.to_string_lossy(),
            false,
            Path::new("/nonexistent_mesa_data_dir"),
            None,
            None,
        );
        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
