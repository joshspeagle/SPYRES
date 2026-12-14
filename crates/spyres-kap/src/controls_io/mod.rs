// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` `kap` initialization, handle registry, and `&kap` namelist I/O.
//!
//! Ports the unmapped control/initialization routines verbatim without altering
//! existing live [`crate::KapConfig`] evaluation call paths:
//! * `kap/public/kap_def.f90`: `kap_def_init` (`:502-651`)
//! * `kap/public/kap_lib.f90`: `kap_init` (`:52-62`),
//!   `alloc_kap_handle_using_inlist` (`:80-96`), `kap_setup_hooks` (`:136-151`),
//!   `kap_get_control_namelist` (`:680-693`), `kap_set_control_namelist` (`:695-708`)
//! * `kap/private/kap_ctrls_io.f90`: `read_namelist` (`:136-147`),
//!   `read_controls_file` (`:150-219`), `write_namelist` (`:395-415`),
//!   `set_controls_for_writing` (`:418-453`), `get_kap_controls` (`:457-500`),
//!   `set_kap_controls` (`:502-523`)

mod kap_def;
mod namelist;
mod parser;

pub use kap_def::{kap_def_init, KapDefState, KapHandle};
pub use namelist::{
    get_kap_controls, read_controls_file, read_namelist,
    set_controls_for_writing, set_default_controls, set_kap_controls,
    store_controls, validate_kap_type2_bounds, write_namelist, KapNamelist,
};

use crate::other_opacity::{
    null_other_compton_opacity, null_other_elect_cond_opacity,
    null_other_radiative_opacity,
};
use crate::types::KapError;

/// Maximum `kap` handles (`max_kap_handles` in `kap/public/kap_def.f90:397`).
pub const MAX_KAP_HANDLES: usize = 10;
/// Maximum X/Z grid entries per custom table (`kap_max_dim`, `kap_def.f90:292`).
pub const KAP_MAX_DIM: usize = 50;
/// Maximum extra inlist slots (`max_extra_inlists`, `const_def.f90:39`).
pub const MAX_EXTRA_INLISTS: usize = 5;
/// Number of `kap_option` entries (`kap_options_max`, `kap_def.f90:289`).
pub const KAP_OPTIONS_MAX: usize = 11;
/// Number of `kap_CO_option` entries (`kap_CO_options_max`, `kap_def.f90:310`).
pub const KAP_CO_OPTIONS_MAX: usize = 5;
/// Number of `kap_lowT_option` entries (`kap_lowT_options_max`, `kap_def.f90:336`).
pub const KAP_LOW_T_OPTIONS_MAX: usize = 12;
/// Number of OP monochromatic elements (`num_op_mono_elements`, `kap_def.f90:92`).
pub const NUM_OP_MONO_ELEMENTS: usize = 17;

/// User Type 1 table option slot (`kap_user`, `kap/public/kap_def.f90:287`).
pub const KAP_USER: usize = 10;
/// Test Type 1 table option slot (`kap_test`, `kap/public/kap_def.f90:288`).
pub const KAP_TEST: usize = 11;
/// User Type 2 CO option slot (`kap_CO_user`, `kap/public/kap_def.f90:308`).
pub const KAP_CO_USER: usize = 4;
/// Test Type 2 CO option slot (`kap_CO_test`, `kap/public/kap_def.f90:309`).
pub const KAP_CO_TEST: usize = 5;
/// Freedman (2011) low-$T$ option index (`kap_lowT_Freedman11`, `:326`).
pub const KAP_LOW_T_FREEDMAN11: usize = 3;
/// User low-$T$ option slot (`kap_lowT_user`, `kap/public/kap_def.f90:334`).
pub const KAP_LOW_T_USER: usize = 11;
/// Test low-$T$ option slot (`kap_lowT_test`, `kap/public/kap_def.f90:335`).
pub const KAP_LOW_T_TEST: usize = 12;

/// Port of `kap_init` (`kap/public/kap_lib.f90:52-62`).
pub fn kap_init(
    state: &mut KapDefState,
    use_cache: bool,
    kap_cache_dir: &str,
) -> i32 {
    if state.kap_is_initialized {
        return 0;
    }
    kap_def_init(state, kap_cache_dir);
    state.kap_use_cache = use_cache;
    state.kap_is_initialized = true;
    0
}

pub(super) fn handle_slot(
    state: &KapDefState,
    handle: usize,
) -> Result<&KapHandle, KapError> {
    if !state.kap_is_initialized {
        return Err(KapError::InvalidOption(
            "kap module is not initialized".to_string(),
        ));
    }
    let idx = handle
        .checked_sub(1)
        .filter(|&i| i < state.handles.len())
        .ok_or(KapError::InvalidOption(format!(
            "invalid kap handle {handle}"
        )))?;
    let slot = &state.handles[idx];
    if !slot.in_use {
        return Err(KapError::InvalidOption(format!(
            "kap handle {handle} is not in use"
        )));
    }
    Ok(slot)
}

pub(super) fn handle_slot_mut(
    state: &mut KapDefState,
    handle: usize,
) -> Result<&mut KapHandle, KapError> {
    if !state.kap_is_initialized {
        return Err(KapError::InvalidOption(
            "kap module is not initialized".to_string(),
        ));
    }
    let idx = handle
        .checked_sub(1)
        .filter(|&i| i < state.handles.len())
        .ok_or(KapError::InvalidOption(format!(
            "invalid kap handle {handle}"
        )))?;
    let slot = &mut state.handles[idx];
    if !slot.in_use {
        return Err(KapError::InvalidOption(format!(
            "kap handle {handle} is not in use"
        )));
    }
    Ok(slot)
}

/// Port of `kap_setup_hooks` (`kap/public/kap_lib.f90:136-151`).
///
/// Installs [`null_other_elect_cond_opacity`], [`null_other_compton_opacity`],
/// and [`null_other_radiative_opacity`] on the handle.
///
/// # Errors
/// Returns [`KapError::InvalidOption`] if `handle` is not allocated.
pub fn kap_setup_hooks(
    state: &mut KapDefState,
    handle: usize,
) -> Result<(), KapError> {
    let slot = handle_slot_mut(state, handle)?;
    slot.other_elect_cond_opacity = Some(null_other_elect_cond_opacity);
    slot.other_compton_opacity = Some(null_other_compton_opacity);
    slot.other_radiative_opacity = Some(null_other_radiative_opacity);
    Ok(())
}

/// Port of `alloc_kap_handle_using_inlist` (`kap/public/kap_lib.f90:80-96`).
///
/// Allocates a handle (`1..=MAX_KAP_HANDLES`), populates controls via
/// [`read_namelist`], and installs default hooks via [`kap_setup_hooks`].
///
/// # Errors
/// Returns [`KapError::InvalidOption`] if uninitialized or all handle slots
/// are exhausted, or [`KapError::TableIo`] on malformed inlist files.
pub fn alloc_kap_handle_using_inlist(
    state: &mut KapDefState,
    inlist: &str,
) -> Result<usize, KapError> {
    if !state.kap_is_initialized {
        return Err(KapError::InvalidOption(
            "kap_is_initialized is false".to_string(),
        ));
    }
    let idx = state.handles.iter().position(|h| !h.in_use).ok_or(
        KapError::InvalidOption(
            "failed in do_alloc_kap: max_kap_handles exceeded".to_string(),
        ),
    )?;
    let handle = idx + 1;
    state.handles[idx] = KapHandle::empty(handle as i32);
    state.handles[idx].in_use = true;
    read_namelist(state, handle, inlist)?;
    kap_setup_hooks(state, handle)?;
    Ok(handle)
}

/// Port of `kap_get_control_namelist` (`kap/public/kap_lib.f90:680-693`).
pub fn kap_get_control_namelist(
    state: &KapDefState,
    handle: usize,
    name: &str,
) -> Result<String, KapError> {
    let slot = handle_slot(state, handle)?;
    get_kap_controls(slot, name)
}

/// Port of `kap_set_control_namelist` (`kap/public/kap_lib.f90:695-708`).
pub fn kap_set_control_namelist(
    state: &mut KapDefState,
    handle: usize,
    name: &str,
    val: &str,
) -> Result<(), KapError> {
    let _ = handle_slot(state, handle)?;
    set_kap_controls(state, handle, name, val)
}
