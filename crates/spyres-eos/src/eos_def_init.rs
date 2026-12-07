// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `eos/public/eos_def.f90::eos_def_init` (`:421-500`)
//! and module-level initialization state for the `eos` library.

use spyres_chem::MAX_EL_Z;

use crate::tables_4d::DtXzInfo;

/// Number of hydrogen mass fractions in OPAL/SCVH `eosDT_XZ` tables (`num_eosDT_Xs = 6`, `eos_def.f90:201`).
pub const EOSDT_NUM_XS: usize = 6;
/// Number of metallicities in OPAL/SCVH `eosDT_XZ` tables (`num_eosDT_Zs = 3`, `eos_def.f90:200`).
pub const EOSDT_NUM_ZS: usize = 3;
/// Maximum number of hydrogen mass fractions in `FreeEOS_XZ` tables (`num_FreeEOS_Xs = 12`, `eos_def.f90:204`).
pub const FREEEOS_NUM_XS: usize = 12;
/// Number of metallicities in `FreeEOS_XZ` tables (`num_FreeEOS_Zs = 15`, `eos_def.f90:203`).
pub const FREEEOS_NUM_ZS: usize = 15;
use crate::types::{
    EOS_BASIC_RESULT_NAMES, I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_DE_DRHO,
    I_DS_DRHO, I_DS_DT, I_ETA, I_FRAC_CMS, I_FRAC_FREE_EOS, I_FRAC_HELM,
    I_FRAC_IDEAL, I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE, I_GAMMA1, I_GAMMA3,
    I_GRAD_AD, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E, I_LN_FREE_E,
    I_LN_PGAS, I_LN_S, I_MU, I_PHASE, NUM_EOS_BASIC_RESULTS,
};

/// Maximum number of EOS handles (`max_eos_handles = 10`,
/// `eos/public/eos_def.f90:405`).
pub const MAX_EOS_HANDLES: usize = 10;

/// Maximum atomic charge number supported by `FSCRliq8`
/// (`max_FSCRliq8_Zion = max_el_z`, `eos/public/eos_def.f90:398`).
pub const MAX_FSCRLIQ8_ZION: usize = MAX_EL_Z;

/// Bookkeeping slot corresponding to one entry in `eos_handles(1:max_eos_handles)`
/// (`eos/public/eos_def.f90:328-329, 434-437`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EosHandleSlot {
    /// 1-based handle slot index (`1..=10`).
    pub handle: usize,
    /// Whether this handle slot is currently allocated.
    pub in_use: bool,
}

/// Process-level state initialized by [`eos_def_init`]
/// (`eos/public/eos_def.f90:421-500`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct EosDefState {
    /// Whether binary EOS table caches are enabled (`use_cache_for_eos`).
    pub use_cache_for_eos: bool,
    /// Whether `Init_eos` has completed (`eos_root_is_initialized`).
    pub eos_root_is_initialized: bool,
    /// Whether partial derivative testing hooks are enabled (`eos_test_partials`).
    pub eos_test_partials: bool,
    /// Whether `EXCOR7` bicubic support table has been loaded.
    pub excor7_table_loaded: bool,
    /// Per-element loaded flags for `FSCRliq8_Zion_loaded(1:max_el_z)`.
    pub fscr_liq8_zion_loaded: [bool; MAX_FSCRLIQ8_ZION],
    /// Whether `FITION9` 1D spline tables have been populated.
    pub fition9_loaded: bool,
    /// Fixed-size handle registry (`eos_handles(1:max_eos_handles)`).
    pub eos_handles: [EosHandleSlot; MAX_EOS_HANDLES],
    /// Composition grid descriptor for OPAL/SCVH (`eosDT_XZ_struct`).
    pub eosdt_xz_struct: DtXzInfo,
    /// Composition grid descriptor for FreeEOS (`FreeEOS_XZ_struct`).
    pub free_eos_xz_struct: DtXzInfo,
    /// Loaded flags `eosDT_XZ_loaded(X, Z)`.
    pub eosdt_xz_loaded: [[bool; EOSDT_NUM_ZS]; EOSDT_NUM_XS],
    /// Loaded flags `eosSCVH_XZ_loaded(X, Z)`.
    pub eos_scvh_xz_loaded: [[bool; EOSDT_NUM_ZS]; EOSDT_NUM_XS],
    /// Loaded flags `FreeEOS_XZ_loaded(X, Z)`.
    pub free_eos_xz_loaded: [[bool; FREEEOS_NUM_ZS]; FREEEOS_NUM_XS],
    /// Loaded flags `eosCMS_XZ_loaded(X, Z)`.
    pub eos_cms_xz_loaded: [[bool; EOSDT_NUM_ZS]; EOSDT_NUM_XS],
    /// Human-readable names `eosDT_result_names(1:nv)`.
    pub eosdt_result_names: [&'static str; NUM_EOS_BASIC_RESULTS],
    /// Configured `eosDT_cache_dir` path string.
    pub eosdt_cache_dir: String,
    /// Configured `eosDT_temp_cache_dir` path string.
    pub eosdt_temp_cache_dir: String,
}

/// Initializes module-level EOS metadata, grid definitions, loaded flags, and
/// result labels (`eos/public/eos_def.f90:421-500`).
#[must_use]
pub fn eos_def_init() -> EosDefState {
    let eos_handles = std::array::from_fn(|idx| EosHandleSlot {
        handle: idx + 1,
        in_use: false,
    });

    // Build composition tables identically to `eos/public/eos_def.f90:439-466`.
    let eosdt_xz_struct = DtXzInfo {
        zs: vec![0.00, 0.02, 0.04],
        xs_for_z: vec![
            vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            vec![0.0, 0.2, 0.4, 0.6, 0.8],
            vec![0.0, 0.2, 0.4, 0.6, 0.8],
        ],
    };

    let free_zs = vec![
        0.00, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
        0.9, 1.0,
    ];
    let mut free_xs = Vec::with_capacity(FREEEOS_NUM_ZS);
    for z in &free_zs[..5] {
        free_xs.push(vec![
            0.0,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            1.0 - z,
        ]);
    }
    free_xs.push(vec![0.0, 0.1, 0.4, 0.9]);
    for z in &free_zs[6..13] {
        free_xs.push(vec![0.0, 0.1, 1.0 - z]);
    }
    free_xs.push(vec![0.0, 0.1]);
    free_xs.push(vec![0.0]);
    let free_eos_xz_struct = DtXzInfo {
        zs: free_zs,
        xs_for_z: free_xs,
    };

    let mut eosdt_result_names = EOS_BASIC_RESULT_NAMES;
    eosdt_result_names[I_LN_PGAS] = "lnPgas";
    eosdt_result_names[I_LN_E] = "lnE";
    eosdt_result_names[I_LN_S] = "lnS";
    eosdt_result_names[I_GRAD_AD] = "grad_ad";
    eosdt_result_names[I_CHI_RHO] = "chiRho";
    eosdt_result_names[I_CHI_T] = "chiT";
    eosdt_result_names[I_CP] = "Cp";
    eosdt_result_names[I_CV] = "Cv";
    eosdt_result_names[I_DE_DRHO] = "dE_dRho";
    eosdt_result_names[I_DS_DT] = "dS_dT";
    eosdt_result_names[I_DS_DRHO] = "dS_dRho";
    eosdt_result_names[I_MU] = "mu";
    eosdt_result_names[I_LN_FREE_E] = "lnfree_e";
    eosdt_result_names[I_GAMMA1] = "gamma1";
    eosdt_result_names[I_GAMMA3] = "gamma3";
    eosdt_result_names[I_ETA] = "eta";
    eosdt_result_names[I_PHASE] = "phase";
    eosdt_result_names[I_LATENT_DDLNT] = "latent_ddlnT";
    eosdt_result_names[I_LATENT_DDLNRHO] = "latent_ddlnRho";
    eosdt_result_names[I_FRAC_OPAL_SCVH] = "OPAL/SCVH";
    eosdt_result_names[I_FRAC_HELM] = "HELM";
    eosdt_result_names[I_FRAC_SKYE] = "Skye";
    eosdt_result_names[I_FRAC_PC] = "PC";
    eosdt_result_names[I_FRAC_FREE_EOS] = "FreeEOS";
    eosdt_result_names[I_FRAC_CMS] = "CMS";
    eosdt_result_names[I_FRAC_IDEAL] = "ideal";

    EosDefState {
        use_cache_for_eos: true,
        eos_root_is_initialized: false,
        eos_test_partials: false,
        excor7_table_loaded: false,
        fscr_liq8_zion_loaded: [false; MAX_FSCRLIQ8_ZION],
        fition9_loaded: false,
        eos_handles,
        eosdt_xz_struct,
        free_eos_xz_struct,
        eosdt_xz_loaded: [[false; EOSDT_NUM_ZS]; EOSDT_NUM_XS],
        eos_scvh_xz_loaded: [[false; EOSDT_NUM_ZS]; EOSDT_NUM_XS],
        free_eos_xz_loaded: [[false; FREEEOS_NUM_ZS]; FREEEOS_NUM_XS],
        eos_cms_xz_loaded: [[false; EOSDT_NUM_ZS]; EOSDT_NUM_XS],
        eosdt_result_names,
        eosdt_cache_dir: String::new(),
        eosdt_temp_cache_dir: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::{eos_def_init, MAX_EOS_HANDLES};
    use crate::types::I_FRAC_IDEAL;

    #[test]
    fn smoke_eos_def_init() {
        let state = eos_def_init();
        assert!(state.use_cache_for_eos);
        assert!(!state.eos_root_is_initialized);
        assert!(!state.eos_test_partials);
        assert_eq!(state.eos_handles.len(), MAX_EOS_HANDLES);
        assert_eq!(state.eos_handles[0].handle, 1);
        assert!(!state.eos_handles[0].in_use);
        assert_eq!(state.eosdt_xz_struct.zs, vec![0.0, 0.02, 0.04]);
        assert_eq!(state.free_eos_xz_struct.zs.len(), 15);
        assert_eq!(state.free_eos_xz_struct.zs[14], 1.0);
        assert_eq!(state.eosdt_result_names[I_FRAC_IDEAL], "ideal");
    }
}
