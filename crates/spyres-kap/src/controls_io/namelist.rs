// SPDX-License-Identifier: GPL-3.0-or-later
//! `&kap` namelist buffer (`KapNamelist`), validation, reading, and writing
//! (`kap/private/kap_ctrls_io.f90`).

use std::fs;
use std::path::Path;

use crate::types::{KapCoOption, KapError, KapLowTOption, KapOption};

use super::parser::{apply_namelist_body, extract_kap_namelist_body};
use super::{
    handle_slot, handle_slot_mut, KapDefState, KapHandle, KAP_CO_USER,
    KAP_LOW_T_USER, KAP_MAX_DIM, KAP_USER, MAX_EXTRA_INLISTS,
};

/// Module-scope `&kap` namelist buffer mirroring `kap/private/kap_ctrls_io.f90:31-130`.
#[derive(Clone, Debug, PartialEq)]
pub struct KapNamelist {
    /// Base metallicity $Z_{\mathrm{base}}$.
    pub zbase: f64,
    /// High-$T$ Type 1 opacity table prefix.
    pub kap_file_prefix: String,
    /// Type 2 C/O-enhanced opacity table prefix.
    pub kap_co_prefix: String,
    /// Low-$T$ opacity table prefix.
    pub kap_low_t_prefix: String,
    /// HDF5 filename for `AESOPUS` low-$T$ opacities.
    pub aesopus_filename: String,
    /// Number of custom Type 1 $X$ values.
    pub user_num_kap_xs: usize,
    /// Custom Type 1 $X$ grid values.
    pub user_kap_xs: [f64; KAP_MAX_DIM],
    /// Number of custom Type 1 $Z$ values.
    pub user_num_kap_zs: usize,
    /// Custom Type 1 $Z$ grid values.
    pub user_kap_zs: [f64; KAP_MAX_DIM],
    /// Number of custom Type 1 $X$ tables per $Z$.
    pub user_num_kap_xs_for_this_z: [usize; KAP_MAX_DIM],
    /// Number of custom CO $X$ values.
    pub user_num_kap_co_xs: usize,
    /// Custom CO $X$ grid values.
    pub user_kap_co_xs: [f64; KAP_MAX_DIM],
    /// Number of custom CO $Z$ values.
    pub user_num_kap_co_zs: usize,
    /// Custom CO $Z$ grid values.
    pub user_kap_co_zs: [f64; KAP_MAX_DIM],
    /// Number of custom CO $X$ tables per $Z$.
    pub user_num_kap_co_xs_for_this_z: [usize; KAP_MAX_DIM],
    /// Number of custom low-$T$ $X$ values.
    pub user_num_kap_low_t_xs: usize,
    /// Custom low-$T$ $X$ grid values.
    pub user_kap_low_t_xs: [f64; KAP_MAX_DIM],
    /// Number of custom low-$T$ $Z$ values.
    pub user_num_kap_low_t_zs: usize,
    /// Custom low-$T$ $Z$ grid values.
    pub user_kap_low_t_zs: [f64; KAP_MAX_DIM],
    /// Number of custom low-$T$ $X$ tables per $Z$.
    pub user_num_kap_low_t_xs_for_this_z: [usize; KAP_MAX_DIM],
    /// Upper $\log_{10} T$ blend boundary.
    pub kap_blend_log_t_upper_bdy: f64,
    /// Lower $\log_{10} T$ blend boundary.
    pub kap_blend_log_t_lower_bdy: f64,
    /// Use piecewise cubic interpolation in $X$.
    pub cubic_interpolation_in_x: bool,
    /// Use piecewise cubic interpolation in $Z$.
    pub cubic_interpolation_in_z: bool,
    /// Include electron conduction opacity.
    pub include_electron_conduction: bool,
    /// Use Blouin et al. (2020) conductive correction.
    pub use_blouin_conductive_opacities: bool,
    /// Use $Z_{\mathrm{base}}$ in Type 1 opacity calls when Type 2 is active.
    pub use_zbase_for_type1: bool,
    /// Enable Type 2 C/O-enhanced opacity tables.
    pub use_type2_opacities: bool,
    /// $X$ above which Type 2 is turned off.
    pub kap_type2_full_off_x: f64,
    /// $X$ below which Type 2 can be fully active.
    pub kap_type2_full_on_x: f64,
    /// $\delta Z$ below which Type 2 is turned off.
    pub kap_type2_full_off_dz: f64,
    /// $\delta Z$ above which Type 2 can be fully active.
    pub kap_type2_full_on_dz: f64,
    /// Print extra diagnostic info while loading opacity tables.
    pub show_info: bool,
    /// Dispatch electron conduction opacity through user hook.
    pub use_other_elect_cond_opacity: bool,
    /// Dispatch Compton scattering opacity through user hook.
    pub use_other_compton_opacity: bool,
    /// Dispatch radiative blend opacity through user hook.
    pub use_other_radiative_opacity: bool,
    /// User floating-point controls `kap_ctrl(1..=10)`.
    pub kap_ctrl: [f64; 10],
    /// User integer controls `kap_integer_ctrl(1..=10)`.
    pub kap_integer_ctrl: [i64; 10],
    /// User boolean controls `kap_logical_ctrl(1..=10)`.
    pub kap_logical_ctrl: [bool; 10],
    /// User string controls `kap_character_ctrl(1..=10)`.
    pub kap_character_ctrl: [String; 10],
    /// Whether to include extra `&kap` inlist slot `1..=MAX_EXTRA_INLISTS`.
    pub read_extra_kap_inlist: [bool; MAX_EXTRA_INLISTS],
    /// Paths to extra `&kap` inlist files `1..=MAX_EXTRA_INLISTS`.
    pub extra_kap_inlist_name: [String; MAX_EXTRA_INLISTS],
}

impl Default for KapNamelist {
    /// `set_default_controls` (`kap/private/kap_ctrls_io.f90:222-224`, `kap/defaults/kap.defaults`).
    fn default() -> Self {
        Self {
            zbase: -1.0,
            kap_file_prefix: String::from("gs98"),
            kap_co_prefix: String::from("gs98_co"),
            kap_low_t_prefix: String::from("lowT_fa05_gs98"),
            aesopus_filename: String::new(),
            user_num_kap_xs: 0,
            user_kap_xs: [-1.0; KAP_MAX_DIM],
            user_num_kap_zs: 0,
            user_kap_zs: [-1.0; KAP_MAX_DIM],
            user_num_kap_xs_for_this_z: [0; KAP_MAX_DIM],
            user_num_kap_co_xs: 0,
            user_kap_co_xs: [-1.0; KAP_MAX_DIM],
            user_num_kap_co_zs: 0,
            user_kap_co_zs: [-1.0; KAP_MAX_DIM],
            user_num_kap_co_xs_for_this_z: [0; KAP_MAX_DIM],
            user_num_kap_low_t_xs: 0,
            user_kap_low_t_xs: [-1.0; KAP_MAX_DIM],
            user_num_kap_low_t_zs: 0,
            user_kap_low_t_zs: [-1.0; KAP_MAX_DIM],
            user_num_kap_low_t_xs_for_this_z: [0; KAP_MAX_DIM],
            kap_blend_log_t_upper_bdy: 3.88,
            kap_blend_log_t_lower_bdy: 3.80,
            cubic_interpolation_in_x: false,
            cubic_interpolation_in_z: false,
            include_electron_conduction: true,
            use_blouin_conductive_opacities: true,
            use_zbase_for_type1: true,
            use_type2_opacities: true,
            kap_type2_full_off_x: 1.0e-3,
            kap_type2_full_on_x: 1.0e-6,
            kap_type2_full_off_dz: 0.001,
            kap_type2_full_on_dz: 0.01,
            show_info: false,
            use_other_elect_cond_opacity: false,
            use_other_compton_opacity: false,
            use_other_radiative_opacity: false,
            kap_ctrl: [0.0; 10],
            kap_integer_ctrl: [0; 10],
            kap_logical_ctrl: [false; 10],
            kap_character_ctrl: std::array::from_fn(|_| String::new()),
            read_extra_kap_inlist: [false; MAX_EXTRA_INLISTS],
            extra_kap_inlist_name: std::array::from_fn(|_| {
                String::from("undefined")
            }),
        }
    }
}

/// Port of `set_default_controls` (`kap/private/kap_ctrls_io.f90:222-224`,
/// `kap/defaults/kap.defaults`).
#[must_use]
pub fn set_default_controls() -> KapNamelist {
    KapNamelist::default()
}

/// Validate `kap_Type2_full_{off,on}_{X,dZ}` ordering and bounds
/// (`kap/private/kap_ctrls_io.f90:242-261`).
///
/// # Errors
/// Returns [`KapError::InvalidOption`] matching upstream's bounds checks.
pub fn validate_kap_type2_bounds(
    kap_type2_full_off_x: f64,
    kap_type2_full_on_x: f64,
    kap_type2_full_off_dz: f64,
    kap_type2_full_on_dz: f64,
) -> Result<(), KapError> {
    validate_kap_type2_bounds_inner(
        kap_type2_full_off_x,
        kap_type2_full_on_x,
        kap_type2_full_off_dz,
        kap_type2_full_on_dz,
        false,
    )
}

fn validate_kap_type2_bounds_inner(
    kap_type2_full_off_x: f64,
    kap_type2_full_on_x: f64,
    kap_type2_full_off_dz: f64,
    kap_type2_full_on_dz: f64,
    emit_stdout: bool,
) -> Result<(), KapError> {
    if kap_type2_full_off_x > 0.71 {
        if emit_stdout {
            println!(" kap_Type2_full_off_X must be smaller than 0.71");
        }
        return Err(KapError::InvalidOption(format!(
            "'&kap::kap_type2_full_off_x' ({kap_type2_full_off_x}) must be <= 0.71"
        )));
    }
    if kap_type2_full_on_x > 0.71 {
        if emit_stdout {
            println!(" kap_Type2_full_on_X must be smaller than 0.71");
        }
        return Err(KapError::InvalidOption(format!(
            "'&kap::kap_type2_full_on_x' ({kap_type2_full_on_x}) must be <= 0.71"
        )));
    }
    if kap_type2_full_off_x < kap_type2_full_on_x {
        if emit_stdout {
            println!(
                " kap_Type2_full_off_X has to be bigger than kap_Type2_full_on_X"
            );
        }
        return Err(KapError::InvalidOption(format!(
            "'&kap::kap_type2_full_off_x' ({kap_type2_full_off_x}) must be >= '&kap::kap_type2_full_on_x' ({kap_type2_full_on_x})"
        )));
    }
    if kap_type2_full_off_dz > kap_type2_full_on_dz {
        if emit_stdout {
            println!(
                " kap_Type2_full_off_dZ has to be smaller than kap_Type2_full_on_dZ"
            );
        }
        return Err(KapError::InvalidOption(format!(
            "'&kap::kap_type2_full_off_dz' ({kap_type2_full_off_dz}) must be <= '&kap::kap_type2_full_on_dz' ({kap_type2_full_on_dz})"
        )));
    }
    Ok(())
}

/// Port of `read_namelist` (`kap/private/kap_ctrls_io.f90:136-147`).
pub fn read_namelist(
    state: &mut KapDefState,
    handle: usize,
    inlist: &str,
) -> Result<(), KapError> {
    let _ = handle_slot(state, handle)?;
    let mut nml = set_default_controls();
    read_controls_file(state, handle, &mut nml, inlist, 1)
}

/// Port of `store_controls` (`kap/private/kap_ctrls_io.f90:227-392`).
pub fn store_controls(
    state: &mut KapDefState,
    handle: usize,
    nml: &KapNamelist,
) -> Result<(), KapError> {
    validate_kap_type2_bounds_inner(
        nml.kap_type2_full_off_x,
        nml.kap_type2_full_on_x,
        nml.kap_type2_full_off_dz,
        nml.kap_type2_full_on_dz,
        true,
    )?;

    let kap_opt = if let Some(idx) = state
        .kap_option_str
        .iter()
        .position(|s| !s.is_empty() && s == &nml.kap_file_prefix)
    {
        idx + 1
    } else {
        println!(
            " WARNING: unknown kap_file_prefix (assuming user table): {}",
            nml.kap_file_prefix.trim()
        );
        state.kap_option_str[KAP_USER - 1] =
            nml.kap_file_prefix.trim().to_string();
        if nml.user_num_kap_xs == 0 || nml.user_num_kap_zs == 0 {
            return Err(KapError::InvalidOption(
                "must set user_num_kap_Xs, user_num_kap_Zs, and related variables"
                    .to_string(),
            ));
        }
        if nml.user_num_kap_xs > KAP_MAX_DIM
            || nml.user_num_kap_zs > KAP_MAX_DIM
        {
            return Err(KapError::InvalidOption(
                "maximum X or Z dimensions exceeded".to_string(),
            ));
        }
        state.num_kap_xs[KAP_USER - 1] = nml.user_num_kap_xs;
        state.kap_xs[KAP_USER - 1] = nml.user_kap_xs;
        state.num_kap_zs[KAP_USER - 1] = nml.user_num_kap_zs;
        state.kap_zs[KAP_USER - 1] = nml.user_kap_zs;
        state.num_kap_xs_for_this_z[KAP_USER - 1] =
            nml.user_num_kap_xs_for_this_z;
        KAP_USER
    };

    let co_opt = if let Some(idx) = state
        .kap_co_option_str
        .iter()
        .position(|s| !s.is_empty() && s == &nml.kap_co_prefix)
    {
        idx + 1
    } else {
        println!(
            " WARNING: unknown kap_CO_prefix (assuming user table): {}",
            nml.kap_co_prefix.trim()
        );
        state.kap_co_option_str[KAP_CO_USER - 1] =
            nml.kap_co_prefix.trim().to_string();
        if nml.user_num_kap_co_xs == 0 || nml.user_num_kap_co_zs == 0 {
            return Err(KapError::InvalidOption(
                "must set user_num_kap_CO_Xs, user_num_kap_CO_Zs, and related variables"
                    .to_string(),
            ));
        }
        if nml.user_num_kap_co_xs > KAP_MAX_DIM
            || nml.user_num_kap_co_zs > KAP_MAX_DIM
        {
            return Err(KapError::InvalidOption(
                "maximum CO X or Z dimensions exceeded".to_string(),
            ));
        }
        state.num_kap_co_xs[KAP_CO_USER - 1] = nml.user_num_kap_co_xs;
        state.kap_co_xs[KAP_CO_USER - 1] = nml.user_kap_co_xs;
        state.num_kap_co_zs[KAP_CO_USER - 1] = nml.user_num_kap_co_zs;
        state.kap_co_zs[KAP_CO_USER - 1] = nml.user_kap_co_zs;
        state.num_kap_co_xs_for_this_z[KAP_CO_USER - 1] =
            nml.user_num_kap_co_xs_for_this_z;
        KAP_CO_USER
    };

    let low_t_opt = if let Some(idx) = state
        .kap_low_t_option_str
        .iter()
        .position(|s| !s.is_empty() && s == &nml.kap_low_t_prefix)
    {
        idx + 1
    } else {
        println!(
            " WARNING: unknown kap_lowT_prefix (assuming user table): {}",
            nml.kap_low_t_prefix.trim()
        );
        state.kap_low_t_option_str[KAP_LOW_T_USER - 1] =
            nml.kap_low_t_prefix.trim().to_string();
        if nml.user_num_kap_low_t_xs == 0 || nml.user_num_kap_low_t_zs == 0 {
            return Err(KapError::InvalidOption(
                "must set user_num_kap_lowT_Xs, user_num_kap_lowT_Zs, and related variables"
                    .to_string(),
            ));
        }
        if nml.user_num_kap_low_t_xs > KAP_MAX_DIM
            || nml.user_num_kap_low_t_zs > KAP_MAX_DIM
        {
            return Err(KapError::InvalidOption(
                "maximum lowT X or Z dimensions exceeded".to_string(),
            ));
        }
        state.num_kap_low_t_xs[KAP_LOW_T_USER - 1] = nml.user_num_kap_low_t_xs;
        state.kap_low_t_xs[KAP_LOW_T_USER - 1] = nml.user_kap_low_t_xs;
        state.num_kap_low_t_zs[KAP_LOW_T_USER - 1] = nml.user_num_kap_low_t_zs;
        state.kap_low_t_zs[KAP_LOW_T_USER - 1] = nml.user_kap_low_t_zs;
        state.num_kap_low_t_xs_for_this_z[KAP_LOW_T_USER - 1] =
            nml.user_num_kap_low_t_xs_for_this_z;
        KAP_LOW_T_USER
    };

    let slot = handle_slot_mut(state, handle)?;
    slot.cfg.zbase = nml.zbase;
    slot.cfg.cubic_interpolation_in_x = nml.cubic_interpolation_in_x;
    slot.cfg.cubic_interpolation_in_z = nml.cubic_interpolation_in_z;
    slot.cfg.include_electron_conduction = nml.include_electron_conduction;
    slot.cfg.use_blouin_conductive_opacities =
        nml.use_blouin_conductive_opacities;
    slot.cfg.use_zbase_for_type1 = nml.use_zbase_for_type1;
    slot.cfg.use_type2_opacities = nml.use_type2_opacities;
    slot.cfg.kap_type2_full_off_x = nml.kap_type2_full_off_x;
    slot.cfg.kap_type2_full_on_x = nml.kap_type2_full_on_x;
    slot.cfg.kap_type2_full_off_dz = nml.kap_type2_full_off_dz;
    slot.cfg.kap_type2_full_on_dz = nml.kap_type2_full_on_dz;
    if nml.kap_blend_log_t_upper_bdy > 0.0 {
        slot.cfg.kap_blend_log_t_upper_bdy = nml.kap_blend_log_t_upper_bdy;
    }
    if nml.kap_blend_log_t_lower_bdy > 0.0 {
        slot.cfg.kap_blend_log_t_lower_bdy = nml.kap_blend_log_t_lower_bdy;
    }
    slot.cfg.aesopus_filename.clone_from(&nml.aesopus_filename);
    slot.kap_option_id = kap_opt;
    slot.kap_co_option_id = co_opt;
    slot.kap_low_t_option_id = low_t_opt;
    slot.kap_file_prefix.clone_from(&nml.kap_file_prefix);
    slot.kap_co_prefix.clone_from(&nml.kap_co_prefix);
    slot.kap_low_t_prefix.clone_from(&nml.kap_low_t_prefix);
    if let Ok(opt) = KapOption::from_prefix(&nml.kap_file_prefix) {
        slot.cfg.kap_option = opt;
    }
    if let Ok(opt) = KapCoOption::from_prefix(&nml.kap_co_prefix) {
        slot.cfg.kap_co_option = opt;
    }
    if let Ok(opt) = KapLowTOption::from_prefix(&nml.kap_low_t_prefix) {
        slot.cfg.kap_low_t_option = opt;
    }
    slot.show_info = nml.show_info;
    slot.use_other_elect_cond_opacity = nml.use_other_elect_cond_opacity;
    slot.use_other_compton_opacity = nml.use_other_compton_opacity;
    slot.use_other_radiative_opacity = nml.use_other_radiative_opacity;
    slot.cfg.kap_ctrl = nml.kap_ctrl;
    slot.cfg.kap_integer_ctrl = nml.kap_integer_ctrl;
    slot.cfg.kap_logical_ctrl = nml.kap_logical_ctrl;
    slot.cfg
        .kap_character_ctrl
        .clone_from(&nml.kap_character_ctrl);
    Ok(())
}

/// Port of `read_controls_file` (`kap/private/kap_ctrls_io.f90:150-219`).
pub fn read_controls_file(
    state: &mut KapDefState,
    handle: usize,
    nml: &mut KapNamelist,
    filename: &str,
    level: usize,
) -> Result<(), KapError> {
    if level >= 10 {
        println!(
            " ERROR: too many levels of nested extra controls inlist files"
        );
        return Err(KapError::InvalidOption(
            "too many levels of nested extra controls inlist files".to_string(),
        ));
    }

    let trimmed = filename.trim();
    if !trimmed.is_empty() {
        let Ok(text) = fs::read_to_string(trimmed) else {
            if level == 1 {
                return store_controls(state, handle, nml);
            }
            println!(" Failed to open kap namelist file {trimmed}");
            return Err(KapError::TableIo(format!(
                "Failed to open kap namelist file {trimmed}"
            )));
        };

        let Some(body) = extract_kap_namelist_body(&text) else {
            println!(
                " WARNING: Failed to find kap namelist in file: {trimmed}"
            );
            return store_controls(state, handle, nml);
        };
        apply_namelist_body(nml, &body)?;
    }

    store_controls(state, handle, nml)?;

    if trimmed.is_empty() {
        return Ok(());
    }

    for i in 0..MAX_EXTRA_INLISTS {
        let do_read = nml.read_extra_kap_inlist[i];
        nml.read_extra_kap_inlist[i] = false;
        let extra = nml.extra_kap_inlist_name[i].clone();
        nml.extra_kap_inlist_name[i] = String::from("undefined");
        if do_read {
            let resolved = resolve_extra_path(trimmed, &extra);
            read_controls_file(state, handle, nml, &resolved, level + 1)?;
        }
    }
    Ok(())
}

fn resolve_extra_path(parent_file: &str, extra: &str) -> String {
    let p = Path::new(extra.trim());
    if p.is_absolute() || p.exists() {
        return extra.trim().to_string();
    }
    if let Some(dir) = Path::new(parent_file).parent() {
        let joined = dir.join(p);
        if joined.exists() {
            return joined.to_string_lossy().into_owned();
        }
    }
    extra.trim().to_string()
}

/// Port of `set_controls_for_writing` (`kap/private/kap_ctrls_io.f90:418-453`).
#[must_use]
pub fn set_controls_for_writing(slot: &KapHandle) -> KapNamelist {
    KapNamelist {
        zbase: slot.cfg.zbase,
        kap_file_prefix: slot.kap_file_prefix.clone(),
        kap_co_prefix: slot.kap_co_prefix.clone(),
        kap_low_t_prefix: slot.kap_low_t_prefix.clone(),
        aesopus_filename: slot.cfg.aesopus_filename.clone(),
        kap_blend_log_t_upper_bdy: slot.cfg.kap_blend_log_t_upper_bdy,
        kap_blend_log_t_lower_bdy: slot.cfg.kap_blend_log_t_lower_bdy,
        cubic_interpolation_in_x: slot.cfg.cubic_interpolation_in_x,
        cubic_interpolation_in_z: slot.cfg.cubic_interpolation_in_z,
        include_electron_conduction: slot.cfg.include_electron_conduction,
        use_blouin_conductive_opacities: slot
            .cfg
            .use_blouin_conductive_opacities,
        use_zbase_for_type1: slot.cfg.use_zbase_for_type1,
        use_type2_opacities: slot.cfg.use_type2_opacities,
        kap_type2_full_off_x: slot.cfg.kap_type2_full_off_x,
        kap_type2_full_on_x: slot.cfg.kap_type2_full_on_x,
        kap_type2_full_off_dz: slot.cfg.kap_type2_full_off_dz,
        kap_type2_full_on_dz: slot.cfg.kap_type2_full_on_dz,
        show_info: slot.show_info,
        use_other_elect_cond_opacity: slot.use_other_elect_cond_opacity,
        use_other_compton_opacity: slot.use_other_compton_opacity,
        use_other_radiative_opacity: slot.use_other_radiative_opacity,
        kap_ctrl: slot.cfg.kap_ctrl,
        kap_integer_ctrl: slot.cfg.kap_integer_ctrl,
        kap_logical_ctrl: slot.cfg.kap_logical_ctrl,
        kap_character_ctrl: slot.cfg.kap_character_ctrl.clone(),
        ..KapNamelist::default()
    }
}

fn format_namelist(nml: &KapNamelist) -> String {
    let fbool = |b: bool| if b { "T" } else { "F" };
    let mut lines = vec![
        "&KAP".to_string(),
        format!(" ZBASE={:?},", nml.zbase),
        format!(" KAP_FILE_PREFIX=\"{}\",", nml.kap_file_prefix),
        format!(" KAP_CO_PREFIX=\"{}\",", nml.kap_co_prefix),
        format!(" KAP_LOWT_PREFIX=\"{}\",", nml.kap_low_t_prefix),
        format!(" AESOPUS_FILENAME=\"{}\",", nml.aesopus_filename),
        format!(
            " KAP_BLEND_LOGT_UPPER_BDY={:?},",
            nml.kap_blend_log_t_upper_bdy
        ),
        format!(
            " KAP_BLEND_LOGT_LOWER_BDY={:?},",
            nml.kap_blend_log_t_lower_bdy
        ),
        format!(
            " CUBIC_INTERPOLATION_IN_X={},",
            fbool(nml.cubic_interpolation_in_x)
        ),
        format!(
            " CUBIC_INTERPOLATION_IN_Z={},",
            fbool(nml.cubic_interpolation_in_z)
        ),
        format!(
            " INCLUDE_ELECTRON_CONDUCTION={},",
            fbool(nml.include_electron_conduction)
        ),
        format!(
            " USE_BLOUIN_CONDUCTIVE_OPACITIES={},",
            fbool(nml.use_blouin_conductive_opacities)
        ),
        format!(" USE_ZBASE_FOR_TYPE1={},", fbool(nml.use_zbase_for_type1)),
        format!(" USE_TYPE2_OPACITIES={},", fbool(nml.use_type2_opacities)),
        format!(" KAP_TYPE2_FULL_OFF_X={:?},", nml.kap_type2_full_off_x),
        format!(" KAP_TYPE2_FULL_ON_X={:?},", nml.kap_type2_full_on_x),
        format!(" KAP_TYPE2_FULL_OFF_DZ={:?},", nml.kap_type2_full_off_dz),
        format!(" KAP_TYPE2_FULL_ON_DZ={:?},", nml.kap_type2_full_on_dz),
        format!(" SHOW_INFO={},", fbool(nml.show_info)),
        format!(
            " USE_OTHER_ELECT_COND_OPACITY={},",
            fbool(nml.use_other_elect_cond_opacity)
        ),
        format!(
            " USE_OTHER_COMPTON_OPACITY={},",
            fbool(nml.use_other_compton_opacity)
        ),
        format!(
            " USE_OTHER_RADIATIVE_OPACITY={},",
            fbool(nml.use_other_radiative_opacity)
        ),
        format!(
            " KAP_CTRL={},",
            nml.kap_ctrl
                .iter()
                .map(|v| format!("{v:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        format!(
            " KAP_INTEGER_CTRL={},",
            nml.kap_integer_ctrl
                .iter()
                .map(|v| format!("{v}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        format!(
            " KAP_LOGICAL_CTRL={},",
            nml.kap_logical_ctrl
                .iter()
                .map(|&v| fbool(v))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        format!(
            " KAP_CHARACTER_CTRL={},",
            nml.kap_character_ctrl
                .iter()
                .map(|s| format!("\"{s}\""))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    ];
    lines.push(" /".to_string());
    lines.join("\n") + "\n"
}

/// Port of `write_namelist` (`kap/private/kap_ctrls_io.f90:395-415`).
pub fn write_namelist(
    state: &KapDefState,
    handle: usize,
    filename: &str,
) -> Result<(), KapError> {
    let slot = handle_slot(state, handle)?;
    let nml = set_controls_for_writing(slot);
    let body = format_namelist(&nml);
    fs::write(filename.trim(), body).map_err(|e| {
        KapError::TableIo(format!("failed to open {filename}: {e}"))
    })
}

/// Port of `get_kap_controls` (`kap/private/kap_ctrls_io.f90:457-500`).
pub fn get_kap_controls(
    slot: &KapHandle,
    name: &str,
) -> Result<String, KapError> {
    let nml = set_controls_for_writing(slot);
    let serialized = format_namelist(&nml);
    let target = format!("{}=", name.trim().to_ascii_uppercase());
    for line in serialized.lines() {
        if let Some(pos) = line.find(&target) {
            let mut val =
                line[pos + target.len()..line.trim_end().len()].to_string();
            if val.ends_with(',') {
                val.pop();
            }
            return Ok(val.replace('"', " "));
        }
    }
    Err(KapError::InvalidOption(format!(
        "unknown kap control '{name}'"
    )))
}

/// Port of `set_kap_controls` (`kap/private/kap_ctrls_io.f90:502-523`).
pub fn set_kap_controls(
    state: &mut KapDefState,
    handle: usize,
    name: &str,
    val: &str,
) -> Result<(), KapError> {
    let mut nml = {
        let slot = handle_slot(state, handle)?;
        set_controls_for_writing(slot)
    };
    let tmp = format!("&kap {}={} /", name.trim(), val.trim());
    let body = extract_kap_namelist_body(&tmp).ok_or_else(|| {
        KapError::InvalidOption("invalid &kap namelist fragment".to_string())
    })?;
    apply_namelist_body(&mut nml, &body)?;
    store_controls(state, handle, &nml)
}
