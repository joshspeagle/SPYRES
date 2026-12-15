// SPDX-License-Identifier: GPL-3.0-or-later
//! `kap_def` state, handle table (`KapHandle`), `KapHooks` impl, and `kap_def_init`.

use std::fs;

use crate::eval::{
    combine_rad_with_conduction_with_hooks, get_kap_results_with_hooks,
    kap_get_compton_opacity, kap_get_elect_cond_opacity,
    kap_get_radiative_opacity, kap_get_with_hooks,
};
use crate::other_opacity::{
    null_other_compton_opacity, null_other_elect_cond_opacity,
    null_other_radiative_opacity, OtherComptonFn, OtherElectCondFn,
    OtherRadiativeFn,
};
use crate::types::{KapConfig, KapError, KapEvalOutput, KapHooks};

use super::{
    handle_slot, KAP_CO_OPTIONS_MAX, KAP_LOW_T_FREEDMAN11,
    KAP_LOW_T_OPTIONS_MAX, KAP_MAX_DIM, KAP_OPTIONS_MAX, MAX_KAP_HANDLES,
    NUM_OP_MONO_ELEMENTS,
};

/// Global `kap_def` initialization and handle table state
/// (`kap/public/kap_def.f90:277-398`).
#[derive(Clone, Debug)]
pub struct KapDefState {
    /// Whether `kap_init` has initialized `kap_def` tables and handles.
    pub kap_is_initialized: bool,
    /// Enable binary table caching when loading opacity files.
    pub kap_use_cache: bool,
    /// Persistent `kap` cache directory (`kap_cache_dir`).
    pub kap_cache_dir: String,
    /// Temporary `kap` cache directory (`kap_temp_cache_dir`).
    pub kap_temp_cache_dir: String,
    /// Clip query $(\log T, \log R)$ to opacity table boundaries.
    pub clip_to_kap_table_boundaries: bool,
    /// Enable partial-derivative finite-difference checks.
    pub kap_test_partials: bool,
    /// Atomic numbers of the 17 `op_mono` elements.
    pub op_mono_element_z: [i32; NUM_OP_MONO_ELEMENTS],
    /// 2-character names of the 17 `op_mono` elements.
    pub op_mono_element_name: [&'static str; NUM_OP_MONO_ELEMENTS],
    /// Atomic masses of the 17 `op_mono` elements (amu).
    pub op_mono_element_mass: [f64; NUM_OP_MONO_ELEMENTS],
    /// Registry of `kap_file_prefix` names indexed by option ID.
    pub kap_option_str: [String; KAP_OPTIONS_MAX],
    /// Registry of `kap_CO_prefix` names indexed by option ID.
    pub kap_co_option_str: [String; KAP_CO_OPTIONS_MAX],
    /// Registry of `kap_lowT_prefix` names indexed by option ID.
    pub kap_low_t_option_str: [String; KAP_LOW_T_OPTIONS_MAX],
    /// Number of $X$ grid points per fixed-metal `kap_option`.
    pub num_kap_xs: [usize; KAP_OPTIONS_MAX],
    /// $X$ grid values per fixed-metal `kap_option`.
    pub kap_xs: [[f64; KAP_MAX_DIM]; KAP_OPTIONS_MAX],
    /// Number of $Z$ grid points per fixed-metal `kap_option`.
    pub num_kap_zs: [usize; KAP_OPTIONS_MAX],
    /// $Z$ grid values per fixed-metal `kap_option`.
    pub kap_zs: [[f64; KAP_MAX_DIM]; KAP_OPTIONS_MAX],
    /// Number of $X$ tables present for each $Z$ in fixed-metal sets.
    pub num_kap_xs_for_this_z: [[usize; KAP_MAX_DIM]; KAP_OPTIONS_MAX],
    /// Number of $X$ grid points per Type 2 CO `kap_CO_option`.
    pub num_kap_co_xs: [usize; KAP_CO_OPTIONS_MAX],
    /// $X$ grid values per Type 2 CO `kap_CO_option`.
    pub kap_co_xs: [[f64; KAP_MAX_DIM]; KAP_CO_OPTIONS_MAX],
    /// Number of $Z$ grid points per Type 2 CO `kap_CO_option`.
    pub num_kap_co_zs: [usize; KAP_CO_OPTIONS_MAX],
    /// $Z$ grid values per Type 2 CO `kap_CO_option`.
    pub kap_co_zs: [[f64; KAP_MAX_DIM]; KAP_CO_OPTIONS_MAX],
    /// Number of $X$ tables present for each $Z$ in CO sets.
    pub num_kap_co_xs_for_this_z: [[usize; KAP_MAX_DIM]; KAP_CO_OPTIONS_MAX],
    /// Number of $X$ grid points per low-$T$ `kap_lowT_option`.
    pub num_kap_low_t_xs: [usize; KAP_LOW_T_OPTIONS_MAX],
    /// $X$ grid values per low-$T$ `kap_lowT_option`.
    pub kap_low_t_xs: [[f64; KAP_MAX_DIM]; KAP_LOW_T_OPTIONS_MAX],
    /// Number of $Z$ grid points per low-$T$ `kap_lowT_option`.
    pub num_kap_low_t_zs: [usize; KAP_LOW_T_OPTIONS_MAX],
    /// $Z$ grid values per low-$T$ `kap_lowT_option`.
    pub kap_low_t_zs: [[f64; KAP_MAX_DIM]; KAP_LOW_T_OPTIONS_MAX],
    /// Number of $X$ tables present for each $Z$ in low-$T$ sets.
    pub num_kap_low_t_xs_for_this_z:
        [[usize; KAP_MAX_DIM]; KAP_LOW_T_OPTIONS_MAX],
    /// Fixed-capacity `kap` handle slots (`MAX_KAP_HANDLES`).
    pub handles: Vec<KapHandle>,
}

impl Default for KapDefState {
    fn default() -> Self {
        Self {
            kap_is_initialized: false,
            kap_use_cache: true,
            kap_cache_dir: String::new(),
            kap_temp_cache_dir: String::new(),
            clip_to_kap_table_boundaries: true,
            kap_test_partials: false,
            op_mono_element_z: [0; NUM_OP_MONO_ELEMENTS],
            op_mono_element_name: [""; NUM_OP_MONO_ELEMENTS],
            op_mono_element_mass: [0.0; NUM_OP_MONO_ELEMENTS],
            kap_option_str: std::array::from_fn(|_| String::new()),
            kap_co_option_str: std::array::from_fn(|_| String::new()),
            kap_low_t_option_str: std::array::from_fn(|_| String::new()),
            num_kap_xs: [0; KAP_OPTIONS_MAX],
            kap_xs: [[-1.0; KAP_MAX_DIM]; KAP_OPTIONS_MAX],
            num_kap_zs: [0; KAP_OPTIONS_MAX],
            kap_zs: [[-1.0; KAP_MAX_DIM]; KAP_OPTIONS_MAX],
            num_kap_xs_for_this_z: [[0; KAP_MAX_DIM]; KAP_OPTIONS_MAX],
            num_kap_co_xs: [0; KAP_CO_OPTIONS_MAX],
            kap_co_xs: [[-1.0; KAP_MAX_DIM]; KAP_CO_OPTIONS_MAX],
            num_kap_co_zs: [0; KAP_CO_OPTIONS_MAX],
            kap_co_zs: [[-1.0; KAP_MAX_DIM]; KAP_CO_OPTIONS_MAX],
            num_kap_co_xs_for_this_z: [[0; KAP_MAX_DIM]; KAP_CO_OPTIONS_MAX],
            num_kap_low_t_xs: [0; KAP_LOW_T_OPTIONS_MAX],
            kap_low_t_xs: [[-1.0; KAP_MAX_DIM]; KAP_LOW_T_OPTIONS_MAX],
            num_kap_low_t_zs: [0; KAP_LOW_T_OPTIONS_MAX],
            kap_low_t_zs: [[-1.0; KAP_MAX_DIM]; KAP_LOW_T_OPTIONS_MAX],
            num_kap_low_t_xs_for_this_z: [[0; KAP_MAX_DIM];
                KAP_LOW_T_OPTIONS_MAX],
            handles: (1..=MAX_KAP_HANDLES)
                .map(|i| KapHandle::empty(i as i32))
                .collect(),
        }
    }
}

/// Complete handle representation mirroring Fortran `Kap_General_Info`
/// (`kap/public/kap_def.f90:205-274`).
#[derive(Clone, Debug)]
pub struct KapHandle {
    /// 1-based handle ID (`1..=MAX_KAP_HANDLES`).
    pub handle: i32,
    /// Whether this slot is currently allocated.
    pub in_use: bool,
    /// Core `KapConfig` parameters populated from the namelist.
    pub cfg: KapConfig,
    /// 1-based `kap_option` table selector ID.
    pub kap_option_id: usize,
    /// 1-based `kap_CO_option` table selector ID.
    pub kap_co_option_id: usize,
    /// 1-based `kap_lowT_option` table selector ID.
    pub kap_low_t_option_id: usize,
    /// Raw `kap_file_prefix` string preserved for serialization.
    pub kap_file_prefix: String,
    /// Raw `kap_CO_prefix` string preserved for serialization.
    pub kap_co_prefix: String,
    /// Raw `kap_lowT_prefix` string preserved for serialization.
    pub kap_low_t_prefix: String,
    /// Print extra diagnostic info while loading opacity tables.
    pub show_info: bool,
    /// Dispatch electron conduction opacity through user hook.
    pub use_other_elect_cond_opacity: bool,
    /// Dispatch Compton scattering opacity through user hook.
    pub use_other_compton_opacity: bool,
    /// Dispatch radiative blend opacity through user hook.
    pub use_other_radiative_opacity: bool,
    /// Electron conduction hook pointer (default: `null_other_elect_cond_opacity`).
    pub other_elect_cond_opacity: Option<OtherElectCondFn>,
    /// Compton opacity hook pointer (default: `null_other_compton_opacity`).
    pub other_compton_opacity: Option<OtherComptonFn>,
    /// Radiative opacity hook pointer (default: `null_other_radiative_opacity`).
    pub other_radiative_opacity: Option<OtherRadiativeFn>,
    /// Upper $\log_{10} T$ bound for Compton blend.
    pub log_t_compton_blend_hi: f64,
    /// Lower $\log_{10} R$ bound for Compton blend.
    pub log_r_compton_blend_lo: f64,
}

impl KapHandle {
    pub(super) fn empty(handle: i32) -> Self {
        Self {
            handle,
            in_use: false,
            cfg: KapConfig::default(),
            kap_option_id: 2,       // kap_gs98
            kap_co_option_id: 2,    // kap_CO_gs98
            kap_low_t_option_id: 4, // kap_lowT_fa05_gs98
            kap_file_prefix: String::from("gs98"),
            kap_co_prefix: String::from("gs98_co"),
            kap_low_t_prefix: String::from("lowT_fa05_gs98"),
            show_info: false,
            use_other_elect_cond_opacity: false,
            use_other_compton_opacity: false,
            use_other_radiative_opacity: false,
            other_elect_cond_opacity: None,
            other_compton_opacity: None,
            other_radiative_opacity: None,
            log_t_compton_blend_hi: 0.0,
            log_r_compton_blend_lo: 0.0,
        }
    }
}

impl KapHooks for KapHandle {
    fn other_elect_cond_opacity(
        &self,
        _cfg: &KapConfig,
        zbar: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Option<Result<(f64, f64, f64), KapError>> {
        if !self.use_other_elect_cond_opacity {
            return None;
        }
        let hook = self
            .other_elect_cond_opacity
            .unwrap_or(null_other_elect_cond_opacity);
        let (kap, dlnkap_dln_rho, dlnkap_dln_t, ierr) =
            hook(self.handle, zbar, log_rho, log_t);
        Some(if ierr == 0 {
            Ok((kap, dlnkap_dln_rho, dlnkap_dln_t))
        } else {
            Err(KapError::NumericalFailure(
                "other_elect_cond_opacity returned non-zero ierr",
            ))
        })
    }

    fn other_compton_opacity(
        &self,
        _cfg: &KapConfig,
        rho: f64,
        t: f64,
        lnfree_e: f64,
        d_lnfree_e_dln_rho: f64,
        d_lnfree_e_dln_t: f64,
        eta: f64,
        d_eta_dln_rho: f64,
        d_eta_dln_t: f64,
    ) -> Option<Result<(f64, f64, f64), KapError>> {
        if !self.use_other_compton_opacity {
            return None;
        }
        let hook = self
            .other_compton_opacity
            .unwrap_or(null_other_compton_opacity);
        let (kap, dlnkap_dln_rho, dlnkap_dln_t, ierr) = hook(
            self.handle,
            rho,
            t,
            lnfree_e,
            d_lnfree_e_dln_rho,
            d_lnfree_e_dln_t,
            eta,
            d_eta_dln_rho,
            d_eta_dln_t,
        );
        Some(if ierr == 0 {
            Ok((kap, dlnkap_dln_rho, dlnkap_dln_t))
        } else {
            Err(KapError::NumericalFailure(
                "other_compton_opacity returned non-zero ierr",
            ))
        })
    }

    fn other_radiative_opacity(
        &self,
        _cfg: &KapConfig,
        x: f64,
        z: f64,
        xc: f64,
        xn: f64,
        xo: f64,
        xne: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Option<Result<(f64, f64, f64, f64, f64, f64), KapError>> {
        if !self.use_other_radiative_opacity {
            return None;
        }
        let hook = self
            .other_radiative_opacity
            .unwrap_or(null_other_radiative_opacity);
        let (
            frac_low_t,
            frac_high_t,
            frac_type2,
            kap_rad,
            dlnkap_dln_rho,
            dlnkap_dln_t,
            ierr,
        ) = hook(self.handle, x, z, xc, xn, xo, xne, log_rho, log_t);
        Some(if ierr == 0 {
            Ok((
                frac_low_t,
                frac_high_t,
                frac_type2,
                kap_rad,
                dlnkap_dln_rho,
                dlnkap_dln_t,
            ))
        } else {
            Err(KapError::NumericalFailure(
                "other_radiative_opacity returned non-zero ierr",
            ))
        })
    }
}

impl KapHandle {
    /// Evaluate total opacity via this handle (`Get_kap_Results`,
    /// `kap/private/kap_eval.f90:57-240`).
    ///
    /// # Errors
    /// Returns [`KapError`] if table or `other_*` hook evaluation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn get_kap_results(
        &self,
        zbar: f64,
        x: f64,
        z: f64,
        xc: f64,
        xn: f64,
        xo: f64,
        xne: f64,
        log_rho: f64,
        log_t: f64,
        lnfree_e: f64,
        d_lnfree_e_dln_rho: f64,
        d_lnfree_e_dln_t: f64,
        eta: f64,
        d_eta_dln_rho: f64,
        d_eta_dln_t: f64,
    ) -> Result<KapEvalOutput, KapError> {
        get_kap_results_with_hooks(
            &self.cfg,
            zbar,
            x,
            z,
            xc,
            xn,
            xo,
            xne,
            log_rho,
            log_t,
            lnfree_e,
            d_lnfree_e_dln_rho,
            d_lnfree_e_dln_t,
            eta,
            d_eta_dln_rho,
            d_eta_dln_t,
            Some(self),
        )
    }

    /// Evaluate total opacity from a composition vector via this handle
    /// (`kap_get`, `kap/public/kap_lib.f90:161-235`).
    ///
    /// # Errors
    /// Returns [`KapError`] if `chem_id.len() != xa.len()` or table/hook
    /// evaluation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn kap_get(
        &self,
        chem_id: &[usize],
        xa: &[f64],
        log_rho: f64,
        log_t: f64,
        lnfree_e: f64,
        d_lnfree_e_dln_rho: f64,
        d_lnfree_e_dln_t: f64,
        eta: f64,
        d_eta_dln_rho: f64,
        d_eta_dln_t: f64,
    ) -> Result<KapEvalOutput, KapError> {
        kap_get_with_hooks(
            &self.cfg,
            chem_id,
            xa,
            log_rho,
            log_t,
            lnfree_e,
            d_lnfree_e_dln_rho,
            d_lnfree_e_dln_t,
            eta,
            d_eta_dln_rho,
            d_eta_dln_t,
            Some(self),
        )
    }

    /// Combine radiative and electron-conduction opacity via this handle
    /// (`combine_rad_with_conduction`, `kap/private/kap_eval.f90:691-766`).
    ///
    /// # Errors
    /// Returns [`KapError`] if conduction evaluation or hook fails.
    pub fn combine_rad_with_conduction(
        &self,
        log_rho: f64,
        log_t: f64,
        zbar: f64,
        kap_rad: f64,
        dlnkap_rad_dln_rho: f64,
        dlnkap_rad_dln_t: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        combine_rad_with_conduction_with_hooks(
            &self.cfg,
            log_rho,
            log_t,
            zbar,
            kap_rad,
            dlnkap_rad_dln_rho,
            dlnkap_rad_dln_t,
            Some(self),
        )
    }

    /// Evaluate blended radiative opacity without Compton/conduction
    /// (`kap_get_radiative_opacity`, `kap/public/kap_lib.f90:306-342`).
    ///
    /// # Errors
    /// Returns [`KapError`] if radiative table evaluation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn kap_get_radiative_opacity(
        &self,
        x: f64,
        z: f64,
        xc: f64,
        xn: f64,
        xo: f64,
        xne: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<(f64, f64, f64, f64, f64, f64), KapError> {
        kap_get_radiative_opacity(
            &self.cfg, x, z, xc, xn, xo, xne, log_rho, log_t,
        )
    }

    /// Evaluate electron conduction opacity (`kap_get_elect_cond_opacity`,
    /// `kap/public/kap_lib.f90:238-267`).
    ///
    /// # Errors
    /// Returns [`KapError`] if conduction evaluation fails.
    pub fn kap_get_elect_cond_opacity(
        &self,
        zbar: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        kap_get_elect_cond_opacity(&self.cfg, zbar, log_rho, log_t)
    }

    /// Evaluate Compton scattering opacity (`kap_get_compton_opacity`,
    /// `kap/public/kap_lib.f90:270-303`).
    ///
    /// # Errors
    /// Built-in Compton scattering is infallible and returns `Ok(...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn kap_get_compton_opacity(
        &self,
        rho: f64,
        t: f64,
        lnfree_e: f64,
        d_lnfree_e_dln_rho: f64,
        d_lnfree_e_dln_t: f64,
        eta: f64,
        d_eta_dln_rho: f64,
        d_eta_dln_t: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        kap_get_compton_opacity(
            &self.cfg,
            rho,
            t,
            lnfree_e,
            d_lnfree_e_dln_rho,
            d_lnfree_e_dln_t,
            eta,
            d_eta_dln_rho,
            d_eta_dln_t,
        )
    }
}

impl KapDefState {
    fn checked_handle(&self, handle: usize) -> Result<&KapHandle, KapError> {
        if !self.kap_is_initialized {
            return Err(KapError::InvalidOption(
                "kap_is_initialized is false".to_string(),
            ));
        }
        handle_slot(self, handle)
    }

    /// Evaluate total opacity via handle (`kap_get`, `kap/public/kap_lib.f90:161-235`).
    ///
    /// # Errors
    /// Returns [`KapError`] if uninitialized, `handle` is invalid, or evaluation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn kap_get(
        &self,
        handle: usize,
        chem_id: &[usize],
        xa: &[f64],
        log_rho: f64,
        log_t: f64,
        lnfree_e: f64,
        d_lnfree_e_dln_rho: f64,
        d_lnfree_e_dln_t: f64,
        eta: f64,
        d_eta_dln_rho: f64,
        d_eta_dln_t: f64,
    ) -> Result<KapEvalOutput, KapError> {
        self.checked_handle(handle)?.kap_get(
            chem_id,
            xa,
            log_rho,
            log_t,
            lnfree_e,
            d_lnfree_e_dln_rho,
            d_lnfree_e_dln_t,
            eta,
            d_eta_dln_rho,
            d_eta_dln_t,
        )
    }

    /// Evaluate electron conduction opacity via handle
    /// (`kap_get_elect_cond_opacity`, `kap/public/kap_lib.f90:238-267`).
    ///
    /// # Errors
    /// Returns [`KapError`] if uninitialized, `handle` is invalid, or evaluation fails.
    pub fn kap_get_elect_cond_opacity(
        &self,
        handle: usize,
        zbar: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        self.checked_handle(handle)?
            .kap_get_elect_cond_opacity(zbar, log_rho, log_t)
    }

    /// Evaluate Compton scattering opacity via handle
    /// (`kap_get_compton_opacity`, `kap/public/kap_lib.f90:270-303`).
    ///
    /// # Errors
    /// Returns [`KapError`] if uninitialized or `handle` is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn kap_get_compton_opacity(
        &self,
        handle: usize,
        rho: f64,
        t: f64,
        lnfree_e: f64,
        d_lnfree_e_dln_rho: f64,
        d_lnfree_e_dln_t: f64,
        eta: f64,
        d_eta_dln_rho: f64,
        d_eta_dln_t: f64,
    ) -> Result<(f64, f64, f64), KapError> {
        self.checked_handle(handle)?.kap_get_compton_opacity(
            rho,
            t,
            lnfree_e,
            d_lnfree_e_dln_rho,
            d_lnfree_e_dln_t,
            eta,
            d_eta_dln_rho,
            d_eta_dln_t,
        )
    }

    /// Evaluate radiative opacity via handle
    /// (`kap_get_radiative_opacity`, `kap/public/kap_lib.f90:306-342`).
    ///
    /// # Errors
    /// Returns [`KapError`] if uninitialized, `handle` is invalid, or evaluation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn kap_get_radiative_opacity(
        &self,
        handle: usize,
        x: f64,
        z: f64,
        xc: f64,
        xn: f64,
        xo: f64,
        xne: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<(f64, f64, f64, f64, f64, f64), KapError> {
        self.checked_handle(handle)?
            .kap_get_radiative_opacity(x, z, xc, xn, xo, xne, log_rho, log_t)
    }
}

/// Port of `kap_def_init` (`kap/public/kap_def.f90:502-651`).
pub fn kap_def_init(state: &mut KapDefState, kap_cache_dir_in: &str) {
    state.kap_test_partials = false;

    let mesa_caches_dir = std::env::var("MESA_CACHES_DIR").unwrap_or_default();
    let mesa_data_dir = std::env::var("MESA_DATA_DIR").unwrap_or_default();
    let mesa_temp_caches_dir =
        std::env::var("MESA_TEMP_CACHES_DIR").unwrap_or_default();

    if !kap_cache_dir_in.trim().is_empty() {
        state.kap_cache_dir = kap_cache_dir_in.to_string();
        let _ = fs::create_dir_all(&state.kap_cache_dir);
    } else if !mesa_caches_dir.trim().is_empty() {
        state.kap_cache_dir = format!("{}/kap_cache", mesa_caches_dir.trim());
        let _ = fs::create_dir_all(&state.kap_cache_dir);
    } else if !mesa_data_dir.trim().is_empty() {
        state.kap_cache_dir =
            format!("{}/kap_data/cache", mesa_data_dir.trim());
        let _ = fs::create_dir_all(&state.kap_cache_dir);
    } else {
        state.kap_cache_dir = String::from("/kap_data/cache");
    }

    state.clip_to_kap_table_boundaries = true;

    for (idx, slot) in state.handles.iter_mut().enumerate() {
        slot.handle = (idx + 1) as i32;
        slot.in_use = false;
    }

    state.op_mono_element_z = [
        1, 2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 18, 20, 24, 25, 26, 28,
    ];
    state.op_mono_element_name = [
        "h ", "he", "c ", "n ", "o ", "ne", "na", "mg", "al", "si", "s ", "ar",
        "ca", "cr", "mn", "fe", "ni",
    ];
    state.op_mono_element_mass = [
        1.0080, 4.0026, 12.0111, 14.0067, 15.9994, 20.179, 22.9898, 24.305,
        26.9815, 28.086, 32.06, 39.948, 40.08, 51.996, 54.9380, 55.847, 58.71,
    ];

    state.kap_temp_cache_dir =
        format!("{}/kap_cache", mesa_temp_caches_dir.trim());

    state.kap_option_str[0] = String::from("gn93");
    state.kap_option_str[1] = String::from("gs98");
    state.kap_option_str[2] = String::from("a09");
    state.kap_option_str[3] = String::from("OP_gs98");
    state.kap_option_str[4] = String::from("OP_a09_nans_removed_by_hand");
    state.kap_option_str[5] = String::from("oplib_gs98");
    state.kap_option_str[6] = String::from("oplib_agss09");
    state.kap_option_str[7] = String::from("oplib_aag21");
    state.kap_option_str[8] = String::from("oplib_mb22");
    state.kap_option_str[10] = String::from("test");

    state.kap_co_option_str[0] = String::from("gn93_co");
    state.kap_co_option_str[1] = String::from("gs98_co");
    state.kap_co_option_str[2] = String::from("a09_co");
    state.kap_co_option_str[4] = String::from("test_co");

    state.kap_low_t_option_str[0] = String::from("lowT_fa05_mb22");
    state.kap_low_t_option_str[1] = String::from("lowT_fa05_aag21");
    state.kap_low_t_option_str[2] = String::from("lowT_Freedman11");
    state.kap_low_t_option_str[3] = String::from("lowT_fa05_gs98");
    state.kap_low_t_option_str[4] = String::from("lowT_fa05_gn93");
    state.kap_low_t_option_str[5] = String::from("lowT_fa05_a09p");
    state.kap_low_t_option_str[6] = String::from("lowT_af94_gn93");
    state.kap_low_t_option_str[7] = String::from("lowT_rt14_ag89");
    state.kap_low_t_option_str[8] = String::from("kapCN");
    state.kap_low_t_option_str[9] = String::from("AESOPUS");
    state.kap_low_t_option_str[11] = String::from("lowT_test");

    let oplib_xs: [f64; 30] = [
        0.0, 0.000001, 0.00001, 0.000, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25,
        0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
        0.91, 0.92, 0.93, 0.94, 0.95, 1.0,
    ];
    let oplib_zs: [f64; 41] = [
        0.0, 0.000001, 0.00001, 0.00003, 0.00007, 0.0001, 0.0003, 0.0007,
        0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.01, 0.012, 0.014, 0.015,
        0.016, 0.017, 0.018, 0.019, 0.02, 0.021, 0.022, 0.023, 0.024, 0.025,
        0.026, 0.028, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
        0.15, 0.2,
    ];
    let std_xs: [f64; 10] =
        [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0];
    let std_zs: [f64; 13] = [
        0.0, 0.0001, 0.0003, 0.001, 0.002, 0.004, 0.01, 0.02, 0.03, 0.04, 0.06,
        0.08, 0.1,
    ];

    for i in 0..KAP_OPTIONS_MAX {
        let opt_num = i + 1;
        if (6..=9).contains(&opt_num) {
            state.num_kap_xs[i] = 30;
            state.kap_xs[i][..30].copy_from_slice(&oplib_xs);
            state.num_kap_zs[i] = 41;
            state.kap_zs[i][..41].copy_from_slice(&oplib_zs);
            state.num_kap_xs_for_this_z[i][..33].fill(30);
            for k in 1..=8 {
                state.num_kap_xs_for_this_z[i][32 + k] = 30 - k;
            }
        } else {
            state.num_kap_xs[i] = 10;
            state.kap_xs[i][..10].copy_from_slice(&std_xs);
            state.num_kap_zs[i] = 13;
            state.kap_zs[i][..13].copy_from_slice(&std_zs);
            state.num_kap_xs_for_this_z[i][..13].copy_from_slice(&[
                10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 8,
            ]);
        }
    }

    let freedman_zs: [f64; 7] = [0.01, 0.02, 0.04, 0.10, 0.20, 0.63, 1.00];
    for i in 0..KAP_LOW_T_OPTIONS_MAX {
        if i + 1 == KAP_LOW_T_FREEDMAN11 {
            state.num_kap_low_t_xs[i] = 1;
            state.kap_low_t_xs[i][0] = 0.0;
            state.num_kap_low_t_zs[i] = 7;
            state.kap_low_t_zs[i][..7].copy_from_slice(&freedman_zs);
            state.num_kap_low_t_xs_for_this_z[i][..7].fill(1);
        } else {
            state.num_kap_low_t_xs[i] = 10;
            state.kap_low_t_xs[i][..10].copy_from_slice(&std_xs);
            state.num_kap_low_t_zs[i] = 13;
            state.kap_low_t_zs[i][..13].copy_from_slice(&std_zs);
            state.num_kap_low_t_xs_for_this_z[i][..13].copy_from_slice(&[
                10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 8,
            ]);
        }
    }

    let co_xs: [f64; 5] = [0.0, 0.03, 0.10, 0.35, 0.70];
    let co_zs: [f64; 8] = [0.0, 0.001, 0.004, 0.01, 0.02, 0.03, 0.05, 0.1];
    for i in 0..KAP_CO_OPTIONS_MAX {
        state.num_kap_co_xs[i] = 5;
        state.kap_co_xs[i][..5].copy_from_slice(&co_xs);
        state.num_kap_co_zs[i] = 8;
        state.kap_co_zs[i][..8].copy_from_slice(&co_zs);
        state.num_kap_co_xs_for_this_z[i][..8].fill(5);
    }
}
