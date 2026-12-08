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

use std::fs;
use std::path::Path;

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
use crate::types::{
    KapCoOption, KapConfig, KapError, KapEvalOutput, KapHooks, KapLowTOption,
    KapOption,
};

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
    fn empty(handle: i32) -> Self {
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

fn handle_slot(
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

fn handle_slot_mut(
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

fn extract_kap_namelist_body(text: &str) -> Option<String> {
    let mut in_kap = false;
    let mut in_quote: Option<char> = None;
    let mut out = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0_usize;
    while i < chars.len() {
        let ch = chars[i];
        if let Some(q) = in_quote {
            if in_kap {
                out.push(ch);
            }
            if ch == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if ch == '!' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            if in_kap {
                out.push('\n');
            }
            continue;
        }
        if ch == '\'' || ch == '"' {
            in_quote = Some(ch);
            if in_kap {
                out.push(ch);
            }
            i += 1;
            continue;
        }
        if !in_kap && ch == '&' {
            let rest: String = chars[i + 1..].iter().take(3).collect();
            let next_ok = chars
                .get(i + 4)
                .is_none_or(|c| c.is_whitespace() || *c == '!' || *c == '/');
            if rest.eq_ignore_ascii_case("kap") && next_ok {
                in_kap = true;
                i += 4;
                continue;
            }
        } else if in_kap && ch == '/' {
            return Some(out);
        }
        if in_kap {
            out.push(ch);
        }
        i += 1;
    }
    None
}

fn split_top_level_entries(body: &str) -> Vec<String> {
    let mut entries = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    let mut paren_depth = 0_usize;
    for ch in body.chars() {
        if let Some(q) = in_quote {
            cur.push(ch);
            if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => {
                in_quote = Some(ch);
                cur.push(ch);
            }
            '(' => {
                paren_depth += 1;
                cur.push(ch);
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' | '\n' | '\r' if paren_depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    entries.push(t.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        entries.push(t.to_string());
    }
    entries
}

fn parse_fortran_f64(raw: &str) -> Result<f64, KapError> {
    let norm = raw.trim().replace(['d', 'D'], "e");
    norm.parse::<f64>().map_err(|_| {
        KapError::InvalidOption(format!("invalid real literal '{raw}'"))
    })
}

fn parse_fortran_usize(raw: &str) -> Result<usize, KapError> {
    raw.trim().parse::<usize>().map_err(|_| {
        KapError::InvalidOption(format!("invalid usize literal '{raw}'"))
    })
}

fn parse_fortran_i64(raw: &str) -> Result<i64, KapError> {
    raw.trim().parse::<i64>().map_err(|_| {
        KapError::InvalidOption(format!("invalid integer literal '{raw}'"))
    })
}

fn parse_fortran_bool(raw: &str) -> Result<bool, KapError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        ".true." | "true" | "t" | ".t." => Ok(true),
        ".false." | "false" | "f" | ".f." => Ok(false),
        _ => Err(KapError::InvalidOption(format!(
            "invalid logical literal '{raw}'"
        ))),
    }
}

fn parse_fortran_str(raw: &str) -> String {
    let t = raw.trim();
    if (t.starts_with('\'') && t.ends_with('\''))
        || (t.starts_with('"') && t.ends_with('"'))
    {
        t[1..t.len().saturating_sub(1)].to_string()
    } else {
        t.to_string()
    }
}

fn parse_lhs_index(lhs: &str) -> (String, Option<usize>, bool) {
    let l = lhs.trim().to_ascii_lowercase();
    if let Some((base, rest)) = l.split_once('(') {
        if let Some(idx_str) = rest.strip_suffix(')') {
            let idx_str = idx_str.trim();
            if let Ok(idx) = idx_str.parse::<usize>() {
                return (base.trim().to_string(), Some(idx), false);
            }
            if idx_str == ":" {
                return (base.trim().to_string(), None, true);
            }
        }
    }
    (l, None, false)
}

fn apply_namelist_body(
    nml: &mut KapNamelist,
    body: &str,
) -> Result<(), KapError> {
    // Recombine continuation tokens when array values span commas: e.g. `k(:) = 1, 2`
    let raw_items = split_top_level_entries(body);
    let mut assignments: Vec<(String, String)> = Vec::new();
    for item in raw_items {
        if let Some((lhs, rhs)) = item.split_once('=') {
            assignments.push((lhs.trim().to_string(), rhs.trim().to_string()));
        } else if let Some((_, prev_rhs)) = assignments.last_mut() {
            prev_rhs.push(',');
            prev_rhs.push_str(item.trim());
        } else {
            return Err(KapError::InvalidOption(format!(
                "invalid &kap namelist entry '{item}'"
            )));
        }
    }

    for (lhs_raw, rhs_raw) in assignments {
        let (key, idx_opt, is_slice) = parse_lhs_index(&lhs_raw);
        match key.as_str() {
            "zbase" => nml.zbase = parse_fortran_f64(&rhs_raw)?,
            "kap_file_prefix" => {
                nml.kap_file_prefix = parse_fortran_str(&rhs_raw);
            }
            "kap_co_prefix" => {
                nml.kap_co_prefix = parse_fortran_str(&rhs_raw);
            }
            "kap_lowt_prefix" => {
                nml.kap_low_t_prefix = parse_fortran_str(&rhs_raw);
            }
            "aesopus_filename" => {
                nml.aesopus_filename = parse_fortran_str(&rhs_raw);
            }
            "user_num_kap_xs" => {
                nml.user_num_kap_xs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_zs" => {
                nml.user_num_kap_zs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_co_xs" => {
                nml.user_num_kap_co_xs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_co_zs" => {
                nml.user_num_kap_co_zs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_lowt_xs" => {
                nml.user_num_kap_low_t_xs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_lowt_zs" => {
                nml.user_num_kap_low_t_zs = parse_fortran_usize(&rhs_raw)?;
            }
            "kap_blend_logt_upper_bdy" => {
                nml.kap_blend_log_t_upper_bdy = parse_fortran_f64(&rhs_raw)?;
            }
            "kap_blend_logt_lower_bdy" => {
                nml.kap_blend_log_t_lower_bdy = parse_fortran_f64(&rhs_raw)?;
            }
            "cubic_interpolation_in_x" => {
                nml.cubic_interpolation_in_x = parse_fortran_bool(&rhs_raw)?;
            }
            "cubic_interpolation_in_z" => {
                nml.cubic_interpolation_in_z = parse_fortran_bool(&rhs_raw)?;
            }
            "include_electron_conduction" => {
                nml.include_electron_conduction = parse_fortran_bool(&rhs_raw)?;
            }
            "use_blouin_conductive_opacities" => {
                nml.use_blouin_conductive_opacities =
                    parse_fortran_bool(&rhs_raw)?;
            }
            "use_zbase_for_type1" => {
                nml.use_zbase_for_type1 = parse_fortran_bool(&rhs_raw)?;
            }
            "use_type2_opacities" => {
                nml.use_type2_opacities = parse_fortran_bool(&rhs_raw)?;
            }
            "kap_type2_full_off_x" => {
                nml.kap_type2_full_off_x = parse_fortran_f64(&rhs_raw)?;
            }
            "kap_type2_full_on_x" => {
                nml.kap_type2_full_on_x = parse_fortran_f64(&rhs_raw)?;
            }
            "kap_type2_full_off_dz" => {
                nml.kap_type2_full_off_dz = parse_fortran_f64(&rhs_raw)?;
            }
            "kap_type2_full_on_dz" => {
                nml.kap_type2_full_on_dz = parse_fortran_f64(&rhs_raw)?;
            }
            "show_info" => nml.show_info = parse_fortran_bool(&rhs_raw)?,
            "use_other_elect_cond_opacity" => {
                nml.use_other_elect_cond_opacity =
                    parse_fortran_bool(&rhs_raw)?;
            }
            "use_other_compton_opacity" => {
                nml.use_other_compton_opacity = parse_fortran_bool(&rhs_raw)?;
            }
            "use_other_radiative_opacity" => {
                nml.use_other_radiative_opacity = parse_fortran_bool(&rhs_raw)?;
            }
            "read_extra_kap_inlist" => {
                assign_array(
                    &mut nml.read_extra_kap_inlist,
                    idx_opt,
                    is_slice,
                    &rhs_raw,
                    parse_fortran_bool,
                )?;
            }
            "extra_kap_inlist_name" => {
                assign_array(
                    &mut nml.extra_kap_inlist_name,
                    idx_opt,
                    is_slice,
                    &rhs_raw,
                    |s| Ok(parse_fortran_str(s)),
                )?;
            }
            "kap_ctrl" => assign_array(
                &mut nml.kap_ctrl,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "kap_integer_ctrl" => assign_array(
                &mut nml.kap_integer_ctrl,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_i64,
            )?,
            "kap_logical_ctrl" => assign_array(
                &mut nml.kap_logical_ctrl,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_bool,
            )?,
            "kap_character_ctrl" => assign_array(
                &mut nml.kap_character_ctrl,
                idx_opt,
                is_slice,
                &rhs_raw,
                |s| Ok(parse_fortran_str(s)),
            )?,
            "user_kap_xs" => assign_array(
                &mut nml.user_kap_xs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_kap_zs" => assign_array(
                &mut nml.user_kap_zs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_num_kap_xs_for_this_z" => assign_array(
                &mut nml.user_num_kap_xs_for_this_z,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_usize,
            )?,
            "user_kap_co_xs" => assign_array(
                &mut nml.user_kap_co_xs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_kap_co_zs" => assign_array(
                &mut nml.user_kap_co_zs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_num_kap_co_xs_for_this_z" => assign_array(
                &mut nml.user_num_kap_co_xs_for_this_z,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_usize,
            )?,
            "user_kap_lowt_xs" => assign_array(
                &mut nml.user_kap_low_t_xs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_kap_lowt_zs" => assign_array(
                &mut nml.user_kap_low_t_zs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_num_kap_lowt_xs_for_this_z" => assign_array(
                &mut nml.user_num_kap_low_t_xs_for_this_z,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_usize,
            )?,
            _ => {
                return Err(KapError::InvalidOption(format!(
                    "unknown &kap namelist variable '{lhs_raw}'"
                )));
            }
        }
    }
    Ok(())
}

fn assign_array<T: Clone, F: Fn(&str) -> Result<T, KapError>>(
    arr: &mut [T],
    idx_opt: Option<usize>,
    is_slice: bool,
    rhs: &str,
    parse: F,
) -> Result<(), KapError> {
    let vals: Vec<&str> = rhs.split(',').collect();
    let len = arr.len();
    if let Some(one_based) = idx_opt {
        let start = one_based.checked_sub(1).ok_or_else(|| {
            KapError::InvalidOption(format!(
                "0 index out of 1-based array bounds (1..={len})"
            ))
        })?;
        for (off, raw) in vals.into_iter().enumerate() {
            let slot = arr.get_mut(start + off).ok_or_else(|| {
                KapError::InvalidOption(format!(
                    "index {} exceeds array length {len}",
                    start + off + 1
                ))
            })?;
            *slot = parse(raw)?;
        }
    } else if is_slice && vals.len() == 1 {
        let v = parse(vals[0])?;
        for slot in arr.iter_mut() {
            *slot = v.clone();
        }
    } else {
        for (off, raw) in vals.into_iter().enumerate() {
            let slot = arr.get_mut(off).ok_or_else(|| {
                KapError::InvalidOption(format!(
                    "index {} exceeds array length {len}",
                    off + 1
                ))
            })?;
            *slot = parse(raw)?;
        }
    }
    Ok(())
}
