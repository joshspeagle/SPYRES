// SPDX-License-Identifier: GPL-3.0-or-later
//! Hierarchical 7-level `eosDT_get` equation of state evaluator and blending cascade.
//!
//! Ports the hierarchical evaluation tree from upstream MESA `eosdt_eval.f90`
//! (`Get_eosDT_Results`, `get_level1_for_eosdt` through `get_level6_for_eosdt`,
//! `get_HELM_alfa`, and `combine_for_eosdt`):
//! `CMS -> Skye -> PC -> FreeEOS -> OPAL/SCVH -> HELM -> ideal`.

use crate::blend::{
    blend_eos_results, blend_eos_results_zero_dxa, is_contained,
    min_distance_to_polygon,
};
use crate::cms::{
    eval_cms_eos_from_weights, get_cms_alfa, CmsConfig, CmsTableSet,
};
use crate::eos_ctrls_io::EosControlsState;
use crate::eosdt_other::get_level0_for_eosdt;
use crate::helm::{
    get_helm_for_eosdt_into, HelmConfig, HelmTable, HELM_LOGDHI, HELM_LOGDLO,
    HELM_LOGTHI, HELM_LOGTLO,
};
use crate::ideal::get_ideal_for_eosdt_into;
use crate::other::OtherEosHooks;
use crate::pc::{get_pc_alfa, get_pc_for_eosdt_into_2ch, PcConfig};
use crate::skye::{
    get_skye_alfa, get_skye_for_eosdt_into, try_get_skye_alfa_simple,
    SkyeConfig,
};
use crate::tables_4d::{
    eval_eosdt_table_from_weights, get_free_eos_alfa,
    get_opal_scvh_alfa_and_partials, EosDtTableKind, EosDtTableSet,
    FreeEosConfig, OpalScvhConfig,
};
use crate::types::{EosError, EosEvalOutput, NUM_EOS_D_DXA_RESULTS};
use rayon::prelude::*;
use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_chem::{get_composition_info, NuclideCatalog};

/// Unified configuration for the hierarchical 7-level `eosDT_get` evaluator.
#[allow(clippy::struct_excessive_bools)]
#[derive(
    Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize,
)]
pub struct EosConfig {
    /// Configuration for the `CMS` EOS component (level 1).
    pub cms: CmsConfig,
    /// Configuration for the `Skye` EOS component (level 2).
    pub skye: SkyeConfig,
    /// Configuration for the Potekhin & Chabrier (`PC`) EOS component (level 3).
    pub pc: PcConfig,
    /// Configuration for the `FreeEOS` tabulated EOS component (level 4).
    pub free_eos: FreeEosConfig,
    /// Configuration for the `OPAL/SCVH` tabulated EOS component (level 5).
    pub opal_scvh: OpalScvhConfig,
    /// Configuration for the Helmholtz (`HELM`) EOS component (level 6).
    pub helm: HelmConfig,
    /// Enable the `CMS` EOS component at level 1 (default `false`).
    pub use_cms: bool,
    /// Enable the `Skye` EOS component at level 2 (default `true`).
    pub use_skye: bool,
    /// Enable the `PC` EOS component at level 3 (default `false`).
    pub use_pc: bool,
    /// Enable the `FreeEOS` EOS component at level 4 (default `true`).
    pub use_free_eos: bool,
    /// Enable the `OPAL/SCVH` EOS component at level 5 (default `true`).
    pub use_opal_scvh: bool,
    /// Convert component evaluation errors to `skip` and fall back to the next level (default `true`).
    pub okay_to_convert_ierr_to_skip: bool,
    /// Width of the boundary blend zone around the `HELM` table polygon in dex (default `0.1`).
    pub helm_blend_width: f64,
    /// Use linear instead of quintic blending between EOS components (default `false`).
    pub linear_blend: bool,
    /// Namelist flag `eosDT_use_linear_interp_to_HELM` (`eos.defaults:298`, default `false`).
    pub eosdt_use_linear_interp_to_helm: bool,
    /// User floating-point control array `eos_ctrl(1..=10)` (`eos.defaults:336`).
    pub eos_ctrl: [f64; 10],
    /// User integer control array `eos_integer_ctrl(1..=10)` (`eos.defaults:337`).
    pub eos_integer_ctrl: [i64; 10],
    /// User boolean control array `eos_logical_ctrl(1..=10)` (`eos.defaults:338`).
    pub eos_logical_ctrl: [bool; 10],
}

impl Default for EosConfig {
    fn default() -> Self {
        Self {
            cms: CmsConfig::default(),
            skye: SkyeConfig::default(),
            pc: PcConfig::default(),
            free_eos: FreeEosConfig::default(),
            opal_scvh: OpalScvhConfig::default(),
            helm: HelmConfig::default(),
            use_cms: false,
            use_skye: true,
            use_pc: false,
            use_free_eos: true,
            use_opal_scvh: true,
            okay_to_convert_ierr_to_skip: true,
            helm_blend_width: 0.1,
            linear_blend: false,
            eosdt_use_linear_interp_to_helm: false,
            eos_ctrl: [0.0; 10],
            eos_integer_ctrl: [0; 10],
            eos_logical_ctrl: [false; 10],
        }
    }
}

/// Extracts `(z_int, azion, acmi, a_baryon)` arrays from `chem_id` and `NuclideCatalog`.
pub(crate) fn extract_species_weights(
    catalog: &NuclideCatalog,
    chem_id: &[usize],
    context: &'static str,
) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>), EosError> {
    let n = chem_id.len();
    let mut z_int = Vec::with_capacity(n);
    let mut azion = Vec::with_capacity(n);
    let mut acmi = Vec::with_capacity(n);
    let mut a_baryon = Vec::with_capacity(n);
    for &cid in chem_id {
        let nuc =
            catalog
                .get_by_id(cid)
                .ok_or_else(|| EosError::InvalidState {
                    context,
                    detail: format!("unknown chem_id {cid}"),
                })?;
        z_int.push(nuc.z as usize);
        azion.push(nuc.z as f64);
        acmi.push(nuc.w);
        a_baryon.push(nuc.z_plus_n as f64);
    }
    Ok((z_int, azion, acmi, a_baryon))
}

/// Computes `(x, z)` mass fractions from `(z_int, xa)`.
#[must_use]
pub(crate) fn compute_xz_from_weights(
    z_int: &[usize],
    xa: &[f64],
) -> (f64, f64) {
    let mut x = 0.0;
    let mut y = 0.0;
    for (&zi, &xi) in z_int.iter().zip(xa.iter()) {
        match zi {
            1 => x += xi,
            2 => y += xi,
            _ => {}
        }
    }
    // Matches `__chem_lib_MOD_get_composition_info` (`chem_lib.o:0x1ae9`
    // `minsd val, 1.0` then `0x1af5` `maxsd min_res, 0.0`): `NaN -> 1.0`.
    let z = spyres_autodiff::f_max_mesa(
        spyres_autodiff::f_min_mesa(1.0 - (x + y), 1.0),
        0.0,
    );
    (x, z)
}

/// Computes the raw `HELM` polygon blend fraction `(alfa, d_alfa_dlogT, d_alfa_dlogRho)`.
///
/// Mirrors `get_HELM_alfa` in `eos/private/eosdt_eval.f90`.
#[must_use]
pub fn get_helm_alfa(
    _ht: &HelmTable,
    log_rho: f64,
    log_t: f64,
    helm_blend_width: f64,
) -> (f64, f64, f64) {
    let bounds = [
        [HELM_LOGDLO, HELM_LOGTHI],
        [HELM_LOGDLO, HELM_LOGTLO],
        [HELM_LOGDHI, HELM_LOGTLO],
        [HELM_LOGDHI, HELM_LOGTHI],
    ];
    let p = [
        AutoDiffReal2VarOrder1::var1(log_rho),
        AutoDiffReal2VarOrder1::var2(log_t),
    ];

    let contained = is_contained(&bounds, p);
    let mut dist = min_distance_to_polygon(&bounds, p);
    if contained {
        dist = -dist;
    }

    let scaled = dist / helm_blend_width;
    let blend = scaled.max_scalar(0.0).min_scalar(1.0);

    (blend.val, blend.d1[1], blend.d1[0])
}

/// EOS component selector matching `i_eos_*` in `eos/public/eos_def.f90:137-155`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
#[repr(i32)]
pub enum EosComponent {
    /// `i_eos_HELM = 1`.
    Helm = 1,
    /// `i_eos_OPAL_SCVH = 2`.
    OpalScvh = 2,
    /// `i_eos_FreeEOS = 3`.
    FreeEos = 3,
    /// `i_eos_PC = 4`.
    Pc = 4,
    /// `i_eos_Skye = 5`.
    Skye = 5,
    /// `i_eos_CMS = 6`.
    Cms = 6,
    /// `i_eos_ideal = 7`.
    Ideal = 7,
}

#[allow(clippy::too_many_arguments)]
fn eval_eosdt_component_from_weights(
    which_eos: EosComponent,
    ht: &HelmTable,
    dt_tables: &EosDtTableSet,
    cms_tables: &CmsTableSet,
    x: f64,
    z: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z_int: &[usize],
    azion: &[f64],
    acmi: &[f64],
    a_baryon: &[f64],
    cfg: &EosConfig,
) -> Result<Option<EosEvalOutput>, EosError> {
    match which_eos {
        EosComponent::Helm => eval_helm_component(
            ht, z, rho, log_rho, t, log_t, abar, zbar, xa, z_int, a_baryon,
            &cfg.helm,
        ),
        EosComponent::OpalScvh => eval_eosdt_table_from_weights(
            dt_tables,
            EosDtTableKind::OpalScvh,
            z,
            x,
            log_rho,
            log_t,
            z_int,
            cfg.opal_scvh.use_linear_interp_for_x,
            cfg.opal_scvh.tiny_fuzz,
        )
        .map(Some),
        EosComponent::FreeEos => eval_eosdt_table_from_weights(
            dt_tables,
            EosDtTableKind::FreeEos,
            z,
            x,
            log_rho,
            log_t,
            z_int,
            cfg.free_eos.use_linear_interp_for_x,
            cfg.free_eos.tiny_fuzz,
        )
        .map(Some),
        EosComponent::Pc => {
            let mut out = EosEvalOutput::zeros(xa.len());
            let skip = get_pc_for_eosdt_into_2ch(
                &cfg.pc, rho, t, abar, zbar, xa, azion, acmi, &mut out,
            )?;
            Ok(if skip { None } else { Some(out) })
        }
        EosComponent::Skye => {
            let mut out = EosEvalOutput::zeros(0);
            let skip = get_skye_for_eosdt_into(
                &cfg.skye, ht, t, rho, abar, zbar, xa, z_int, acmi, a_baryon,
                &mut out,
            )?;
            Ok(if skip { None } else { Some(out) })
        }
        EosComponent::Cms => eval_cms_eos_from_weights(
            cms_tables, &cfg.cms, x, rho, log_rho, t, log_t, z_int,
        )
        .map(Some),
        EosComponent::Ideal => {
            let mut out = EosEvalOutput::zeros(0);
            let skip = get_ideal_for_eosdt_into(
                z, x, abar, zbar, rho, log_rho, t, log_t, xa, acmi, a_baryon,
                &mut out,
            )?;
            Ok(if skip { None } else { Some(out) })
        }
    }
}

/// Combines two evaluated EOS components (`out_1st` with weight `1 - alfa` and
/// `out_2nd` with weight `alfa`) using `blend_eos_results`.
#[must_use]
pub fn combine_two_eos_components(
    alfa_in: f64,
    d_alfa_dlog_t_in: f64,
    d_alfa_dlog_rho_in: f64,
    linear_blend: bool,
    out_1st: &EosEvalOutput,
    out_2nd: &EosEvalOutput,
) -> EosEvalOutput {
    blend_eos_results(
        alfa_in,
        d_alfa_dlog_t_in,
        d_alfa_dlog_rho_in,
        linear_blend,
        out_2nd,
        out_1st,
    )
}

/// Returns `true` when an EOS component error represents a recoverable `ierr`
/// that upstream converts to `skip` under `okay_to_convert_ierr_to_skip`
/// (`eos/private/eosdt_eval.f90:1512-1516, 1531-1535, 1548-1552, 1565-1569`).
///
/// Fatal upstream `mesa_error` stops (`EosError::Fatal`) are never skipped.
fn should_convert_to_skip(err: &EosError, cfg: &EosConfig) -> bool {
    cfg.okay_to_convert_ierr_to_skip && !matches!(err, EosError::Fatal { .. })
}

/// Executes `combine_for_eosdt` (`eos/private/eosdt_eval.f90:1464-1581`) for
/// a single cascade level (`skip = true` -> `Ok(None)` when a component skips
/// or returns a non-fatal `EosError` under `okay_to_convert_ierr_to_skip`).
pub(crate) fn combine_level_skippable<F1, F2>(
    alfa_in: f64,
    d_alfa_dlog_t_in: f64,
    d_alfa_dlog_rho_in: f64,
    cfg: &EosConfig,
    eval_1st: F1,
    eval_2nd: F2,
) -> Result<Option<EosEvalOutput>, EosError>
where
    F1: FnOnce() -> Result<Option<EosEvalOutput>, EosError>,
    F2: FnOnce() -> Result<Option<EosEvalOutput>, EosError>,
{
    let mut alfa = alfa_in;
    let mut d_alfa_dlog_t = d_alfa_dlog_t_in;
    let mut d_alfa_dlog_rho = d_alfa_dlog_rho_in;

    let out_1st: Option<EosEvalOutput> = if alfa < 1.0 {
        match eval_1st() {
            Ok(Some(out1)) => {
                if alfa == 0.0 {
                    return Ok(Some(out1));
                }
                Some(out1)
            }
            Ok(None) => {
                alfa = 1.0;
                d_alfa_dlog_t = 0.0;
                d_alfa_dlog_rho = 0.0;
                None
            }
            Err(e) => {
                if !should_convert_to_skip(&e, cfg) {
                    return Err(e);
                }
                alfa = 1.0;
                d_alfa_dlog_t = 0.0;
                d_alfa_dlog_rho = 0.0;
                None
            }
        }
    } else {
        None
    };

    if alfa == 1.0 {
        return match eval_2nd() {
            Ok(opt) => Ok(opt),
            Err(e) => {
                if !should_convert_to_skip(&e, cfg) {
                    return Err(e);
                }
                Ok(None)
            }
        };
    }

    let out_2nd = match eval_2nd() {
        Ok(Some(out2)) => out2,
        Ok(None) => return Ok(None),
        Err(e) => {
            if !should_convert_to_skip(&e, cfg) {
                return Err(e);
            }
            return Ok(None);
        }
    };
    // Upstream `eos/private/eosdt_eval.f90:1524-1580` leaves `res_2`,
    // `d_dlnd_2`, `d_dlnT_2`, and `d_dxa_2` uninitialized when `alfa > 1` or
    // `NaN`; reject missing 1st-component output loudly rather than passing
    // stack garbage into `Do_Blend` (#169, #1425).
    let out_1st = out_1st.ok_or_else(|| EosError::InvalidState {
        context: "combine_level_skippable",
        detail: String::from("missing 1st component output in blend"),
    })?;
    Ok(Some(blend_eos_results_zero_dxa(
        alfa,
        d_alfa_dlog_t,
        d_alfa_dlog_rho,
        // `eos/private/eosdt_eval.f90:1492`: `logical, parameter :: linear_blend = .false.`
        false,
        &out_2nd,
        &out_1st,
    )))
}

/// Evaluates `HELM` for `eosDT_get` with the given [`HelmTable`] and [`HelmConfig`]
/// (`Get_HELMEOS_Results` and `get_helm_for_eosdt` in
/// `eos/private/eos_helm_eval.f90:35-160`).
///
/// Returns `Ok(None)` when `helmeos2` sets `off_table` (`skip = .true.`)
/// without invoking `do_convert_helm_results`.
#[allow(clippy::too_many_arguments)]
fn eval_helm_component(
    ht: &HelmTable,
    z: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z_int: &[usize],
    a_baryon: &[f64],
    cfg: &HelmConfig,
) -> Result<Option<EosEvalOutput>, EosError> {
    let mut out = EosEvalOutput::zeros(0);
    let skip = get_helm_for_eosdt_into(
        ht, z, abar, zbar, rho, log_rho, t, log_t, xa, z_int, a_baryon, cfg,
        &mut out,
    )?;
    if skip {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

#[allow(clippy::too_many_arguments)]
fn eos_dt_get_from_weights_with_tables_impl<'a, 'b>(
    ht: &HelmTable,
    dt_tables: &EosDtTableSet,
    cms_tables: &CmsTableSet,
    x: f64,
    z: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    abar: f64,
    zbar: f64,
    chem_id: Option<&[usize]>,
    xa: &[f64],
    z_int: &[usize],
    azion: &[f64],
    acmi: &[f64],
    a_baryon: &[f64],
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    other: Option<&'a mut (dyn OtherEosHooks + 'b)>,
) -> Result<EosEvalOutput, EosError> {
    if !(rho > 0.0 && t > 0.0 && rho.is_finite() && t.is_finite()) {
        return Err(EosError::InvalidState {
            context: "eos_dt_get_from_weights_with_tables",
            detail: format!(
                "non-positive or non-finite state (rho={rho:e}, T={t:e})"
            ),
        });
    }
    let eval_lvl6 = || {
        // Upstream MESA 26.4.1 `eos/private/eosdt_eval.f90:728,749-750` passes
        // `(d_alfa_dlogRho, d_alfa_dlogT)` into `get_HELM_alfa(..., alfa,
        // d_alfa_dlogT, d_alfa_dlogRho, ierr)` and forwards `(alfa,
        // d_alfa_dlogT, d_alfa_dlogRho)` to `combine_for_eosdt` (#176).
        let (a, dr, dt) =
            get_helm_alfa(ht, log_rho, log_t, cfg.helm_blend_width);
        combine_level_skippable(
            a,
            dt,
            dr,
            cfg,
            || {
                eval_eosdt_component_from_weights(
                    EosComponent::Helm,
                    ht,
                    dt_tables,
                    cms_tables,
                    x,
                    z,
                    rho,
                    log_rho,
                    t,
                    log_t,
                    abar,
                    zbar,
                    xa,
                    z_int,
                    azion,
                    acmi,
                    a_baryon,
                    cfg,
                )
            },
            || {
                eval_eosdt_component_from_weights(
                    EosComponent::Ideal,
                    ht,
                    dt_tables,
                    cms_tables,
                    x,
                    z,
                    rho,
                    log_rho,
                    t,
                    log_t,
                    abar,
                    zbar,
                    xa,
                    z_int,
                    azion,
                    acmi,
                    a_baryon,
                    cfg,
                )
            },
        )
    };

    let eval_lvl5 = || {
        let (a, dr, dt) = if cfg.use_opal_scvh {
            get_opal_scvh_alfa_and_partials(&cfg.opal_scvh, log_t, log_rho, z)?
        } else {
            (1.0, 0.0, 0.0)
        };
        combine_level_skippable(
            a,
            dt,
            dr,
            cfg,
            || {
                eval_eosdt_component_from_weights(
                    EosComponent::OpalScvh,
                    ht,
                    dt_tables,
                    cms_tables,
                    x,
                    z,
                    rho,
                    log_rho,
                    t,
                    log_t,
                    abar,
                    zbar,
                    xa,
                    z_int,
                    azion,
                    acmi,
                    a_baryon,
                    cfg,
                )
            },
            eval_lvl6,
        )
    };

    let eval_lvl4 = || {
        let (a, dt, dr) = if cfg.use_free_eos {
            get_free_eos_alfa(&cfg.free_eos, log_rho, log_t, z)
        } else {
            (1.0, 0.0, 0.0)
        };
        combine_level_skippable(
            a,
            dt,
            dr,
            cfg,
            || {
                eval_eosdt_component_from_weights(
                    EosComponent::FreeEos,
                    ht,
                    dt_tables,
                    cms_tables,
                    x,
                    z,
                    rho,
                    log_rho,
                    t,
                    log_t,
                    abar,
                    zbar,
                    xa,
                    z_int,
                    azion,
                    acmi,
                    a_baryon,
                    cfg,
                )
            },
            eval_lvl5,
        )
    };

    let eval_lvl3 = || {
        let (a, dt, dr) = if cfg.use_pc {
            get_pc_alfa(&cfg.pc, log_rho, log_t, abar, zbar)
        } else {
            (1.0, 0.0, 0.0)
        };
        combine_level_skippable(
            a,
            dt,
            dr,
            cfg,
            || {
                eval_eosdt_component_from_weights(
                    EosComponent::Pc,
                    ht,
                    dt_tables,
                    cms_tables,
                    x,
                    z,
                    rho,
                    log_rho,
                    t,
                    log_t,
                    abar,
                    zbar,
                    xa,
                    z_int,
                    azion,
                    acmi,
                    a_baryon,
                    cfg,
                )
            },
            eval_lvl4,
        )
    };

    let eval_lvl2 = || {
        let (a, dt, dr) = if cfg.use_skye {
            if cfg.skye.use_simple_skye_blends {
                try_get_skye_alfa_simple(&cfg.skye, log_rho, log_t)?
            } else {
                get_skye_alfa(ht, log_rho, log_t, abar, zbar)
            }
        } else {
            (1.0, 0.0, 0.0)
        };
        combine_level_skippable(
            a,
            dt,
            dr,
            cfg,
            || {
                eval_eosdt_component_from_weights(
                    EosComponent::Skye,
                    ht,
                    dt_tables,
                    cms_tables,
                    x,
                    z,
                    rho,
                    log_rho,
                    t,
                    log_t,
                    abar,
                    zbar,
                    xa,
                    z_int,
                    azion,
                    acmi,
                    a_baryon,
                    cfg,
                )
            },
            eval_lvl3,
        )
    };

    let eval_lvl1 = || {
        let (a_cms, dt_cms, dr_cms) = if cfg.use_cms {
            get_cms_alfa(&cfg.cms, log_rho, log_t, z)
        } else {
            (1.0, 0.0, 0.0)
        };
        combine_level_skippable(
            a_cms,
            dt_cms,
            dr_cms,
            cfg,
            || {
                eval_eosdt_component_from_weights(
                    EosComponent::Cms,
                    ht,
                    dt_tables,
                    cms_tables,
                    x,
                    z,
                    rho,
                    log_rho,
                    t,
                    log_t,
                    abar,
                    zbar,
                    xa,
                    z_int,
                    azion,
                    acmi,
                    a_baryon,
                    cfg,
                )
            },
            eval_lvl2,
        )?
        .ok_or_else(|| EosError::OffTable {
            context: "eos_dt_get_from_weights_with_tables",
            detail: format!("all eosDT levels skipped at rho={rho:e}, T={t:e}"),
        })
    };

    let cids = chem_id.unwrap_or(&[]);
    let mut other_opt = other;
    let mut out = if use_other_eos_component {
        let hook_ref = other_opt.as_deref_mut();
        get_level0_for_eosdt(
            cfg,
            true,
            hook_ref,
            cids,
            xa,
            rho,
            log_rho,
            t,
            log_t,
            xa.len(),
            eval_lvl1,
        )?
    } else {
        eval_lvl1()?
    };

    if use_other_eos_results {
        let hook = other_opt.ok_or_else(|| EosError::InvalidState {
            context: "eos_dt_get_from_weights_with_tables",
            detail: String::from(
                "use_other_eos_results is true without OtherEosHooks",
            ),
        })?;
        hook.other_eos_results(cids, xa, rho, log_rho, t, log_t, &mut out)?;
    }

    if out.d_dxa.len() < xa.len() {
        out.d_dxa.resize(xa.len(), [0.0; NUM_EOS_D_DXA_RESULTS]);
    }
    Ok(out)
}

/// Evaluates the full 7-level `eosDT_get` cascade with explicit table sets and
/// optional [`OtherEosHooks`].
#[allow(clippy::too_many_arguments)]
pub fn eos_dt_get_from_weights_with_tables_and_hooks<'a, 'b>(
    ht: &HelmTable,
    dt_tables: &EosDtTableSet,
    cms_tables: &CmsTableSet,
    x: f64,
    z: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    abar: f64,
    zbar: f64,
    chem_id: Option<&[usize]>,
    xa: &[f64],
    z_int: &[usize],
    azion: &[f64],
    acmi: &[f64],
    a_baryon: &[f64],
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    other: Option<&'a mut (dyn OtherEosHooks + 'b)>,
) -> Result<EosEvalOutput, EosError> {
    eos_dt_get_from_weights_with_tables_impl(
        ht,
        dt_tables,
        cms_tables,
        x,
        z,
        rho,
        log_rho,
        t,
        log_t,
        abar,
        zbar,
        chem_id,
        xa,
        z_int,
        azion,
        acmi,
        a_baryon,
        cfg,
        use_other_eos_component,
        use_other_eos_results,
        other,
    )
}

/// Evaluates the full 7-level `eosDT_get` cascade with explicit table sets.
#[allow(clippy::too_many_arguments)]
pub fn eos_dt_get_from_weights_with_tables(
    ht: &HelmTable,
    dt_tables: &EosDtTableSet,
    cms_tables: &CmsTableSet,
    x: f64,
    z: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z_int: &[usize],
    azion: &[f64],
    acmi: &[f64],
    a_baryon: &[f64],
    cfg: &EosConfig,
) -> Result<EosEvalOutput, EosError> {
    eos_dt_get_from_weights_with_tables_and_hooks(
        ht, dt_tables, cms_tables, x, z, rho, log_rho, t, log_t, abar, zbar,
        None, xa, z_int, azion, acmi, a_baryon, cfg, false, false, None,
    )
}

/// Evaluates the hierarchical 7-level `eosDT_get` equation of state from precomputed atomic weights.
#[allow(clippy::too_many_arguments)]
pub fn eos_dt_get_from_weights(
    ht: &HelmTable,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z_int: &[usize],
    azion: &[f64],
    acmi: &[f64],
    a_baryon: &[f64],
    cfg: &EosConfig,
) -> Result<EosEvalOutput, EosError> {
    let (x, z) = compute_xz_from_weights(z_int, xa);
    eos_dt_get_from_weights_with_tables(
        ht,
        EosDtTableSet::builtin(),
        CmsTableSet::builtin(),
        x,
        z,
        rho,
        log_rho,
        t,
        log_t,
        abar,
        zbar,
        xa,
        z_int,
        azion,
        acmi,
        a_baryon,
        cfg,
    )
}

/// Evaluates `eosDT_get` for a single zone given `chem_id` and `xa`,
/// computing `log10(rho)` and `log10(T)` from the inputs.
pub fn eos_dt_get(
    ht: &HelmTable,
    rho: f64,
    t: f64,
    chem_id: &[usize],
    xa: &[f64],
    cfg: &EosConfig,
) -> Result<EosEvalOutput, EosError> {
    let log_rho = spyres_math::log10(rho);
    let log_t = spyres_math::log10(t);
    eos_dt_get_with_logs(ht, rho, log_rho, t, log_t, chem_id, xa, cfg)
}

/// Evaluates `eosDT_get` for a single zone with caller-supplied `logRho` and
/// `logT`, as upstream's `eosDT_get(eos_handle, species, chem_id, net_iso, xa,
/// Rho, logRho, T, logT, ...)` takes them (for example
/// `star/private/struct_burn_mix.f90:1138-1170`, called from
/// `net/private/net_burn_const_density.f90:398-401` with `lgT = y(nvar)/ln10`).
#[allow(clippy::too_many_arguments)]
pub fn eos_dt_get_with_logs(
    ht: &HelmTable,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    chem_id: &[usize],
    xa: &[f64],
    cfg: &EosConfig,
) -> Result<EosEvalOutput, EosError> {
    eos_dt_get_with_hooks(
        ht, rho, log_rho, t, log_t, chem_id, xa, cfg, false, false, None,
    )
}

/// Evaluates `eosDT_get` with optional `use_other_eos_component` (level 0)
/// and `use_other_eos_results` post-hook (`eos/private/eosdt_eval.f90:190-380`).
#[allow(clippy::too_many_arguments)]
pub fn eos_dt_get_with_hooks(
    ht: &HelmTable,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    chem_id: &[usize],
    xa: &[f64],
    cfg: &EosConfig,
    use_other_eos_component: bool,
    use_other_eos_results: bool,
    other: Option<&mut dyn OtherEosHooks>,
) -> Result<EosEvalOutput, EosError> {
    let catalog = NuclideCatalog::builtin_ref();
    let comp =
        get_composition_info(catalog, chem_id, xa, true).map_err(|e| {
            EosError::InvalidState {
                context: "eos_dt_get",
                detail: e.to_string(),
            }
        })?;
    let (z_int, azion, acmi, a_baryon) =
        extract_species_weights(catalog, chem_id, "eos_dt_get")?;
    eos_dt_get_from_weights_with_tables_impl(
        ht,
        EosDtTableSet::builtin(),
        CmsTableSet::builtin(),
        comp.xh,
        comp.xz,
        rho,
        log_rho,
        t,
        log_t,
        comp.abar,
        comp.zbar,
        Some(chem_id),
        xa,
        &z_int,
        &azion,
        &acmi,
        &a_baryon,
        cfg,
        use_other_eos_component,
        use_other_eos_results,
        other,
    )
}

/// Evaluates `eosDT_get` from a full [`EosControlsState`] and optional
/// [`OtherEosHooks`], honoring `use_other_eos_component` and
/// `use_other_eos_results` (`eos/private/eosdt_eval.f90:190-270`).
#[allow(clippy::too_many_arguments)]
pub fn eos_dt_get_from_controls(
    ht: &HelmTable,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    chem_id: &[usize],
    xa: &[f64],
    controls: &EosControlsState,
    other: Option<&mut dyn OtherEosHooks>,
) -> Result<EosEvalOutput, EosError> {
    controls.validate_bundled_table_controls()?;
    eos_dt_get_with_hooks(
        ht,
        rho,
        log_rho,
        t,
        log_t,
        chem_id,
        xa,
        &controls.config,
        controls.use_other_eos_component,
        controls.use_other_eos_results,
        other,
    )
}

/// Evaluates `eosDT_get` in parallel across `N` stellar zones using `rayon`
/// with explicit `log10(rho)` and `log10(T)` slices (`lnd / ln(10)` and
/// `lnT / ln(10)` in `star/private/micro.f90:326,349`).
pub fn eos_dt_get_zones_with_logs(
    ht: &HelmTable,
    rho_zones: &[f64],
    log_rho_zones: &[f64],
    t_zones: &[f64],
    log_t_zones: &[f64],
    chem_id: &[usize],
    xa_zones: &[f64],
    cfg: &EosConfig,
) -> Result<Vec<EosEvalOutput>, EosError> {
    let n_zones = rho_zones.len();
    let n_spec = chem_id.len();
    if log_rho_zones.len() != n_zones
        || t_zones.len() != n_zones
        || log_t_zones.len() != n_zones
        || xa_zones.len() != n_zones * n_spec
    {
        return Err(EosError::InvalidState {
            context: "eos_dt_get_zones_with_logs",
            detail: "zone slice length mismatch".to_string(),
        });
    }

    let catalog = NuclideCatalog::builtin_ref();
    let (z_int, azion, acmi, a_baryon) =
        extract_species_weights(catalog, chem_id, "eos_dt_get_zones")?;
    let dt_tables = EosDtTableSet::builtin();
    let cms_tables = CmsTableSet::builtin();

    (0..n_zones)
        .into_par_iter()
        .map(|iz| {
            let xa = &xa_zones[iz * n_spec..(iz + 1) * n_spec];
            let comp = get_composition_info(catalog, chem_id, xa, true)
                .map_err(|e| EosError::InvalidState {
                    context: "eos_dt_get_zones",
                    detail: e.to_string(),
                })?;
            eos_dt_get_from_weights_with_tables(
                ht,
                dt_tables,
                cms_tables,
                comp.xh,
                comp.xz,
                rho_zones[iz],
                log_rho_zones[iz],
                t_zones[iz],
                log_t_zones[iz],
                comp.abar,
                comp.zbar,
                xa,
                &z_int,
                &azion,
                &acmi,
                &a_baryon,
                cfg,
            )
        })
        .collect()
}

fn resolve_dt_pair(
    val: Option<f64>,
    log_val: Option<f64>,
    name: &'static str,
    context: &'static str,
) -> Result<(f64, f64), EosError> {
    let (v, lv) = match (val, log_val) {
        (None, None) => {
            return Err(EosError::InvalidState {
                context,
                detail: format!("both {name} and log10({name}) omitted"),
            });
        }
        (Some(v), Some(lv)) => (v, lv),
        (Some(v), None) => (v, spyres_math::log10(v)),
        (None, Some(lv)) => (spyres_math::exp10(lv), lv),
    };
    if !(v > 0.0 && v.is_finite()) {
        return Err(EosError::InvalidState {
            context,
            detail: format!("non-positive or non-finite {name}={v:e}"),
        });
    }
    Ok((v, lv))
}

#[allow(clippy::too_many_arguments)]
fn try_test_one_eosdt_component_resolved(
    ht: &HelmTable,
    which_eos: EosComponent,
    z: f64,
    x: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z_int: &[usize],
    azion: &[f64],
    acmi: &[f64],
    a_baryon: &[f64],
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    cfg: &EosConfig,
) -> Result<Option<EosEvalOutput>, EosError> {
    let Some(mut out) = eval_eosdt_component_from_weights(
        which_eos,
        ht,
        EosDtTableSet::builtin(),
        CmsTableSet::builtin(),
        x,
        z,
        rho,
        log_rho,
        t,
        log_t,
        abar,
        zbar,
        xa,
        z_int,
        azion,
        acmi,
        a_baryon,
        cfg,
    )?
    else {
        return Ok(None);
    };
    if out.d_dxa.len() < xa.len() {
        out.d_dxa.resize(xa.len(), [0.0; NUM_EOS_D_DXA_RESULTS]);
    }
    Ok(Some(out))
}

/// Evaluates a single EOS component directly from precomputed composition
/// weights (`Test_one_eosDT_component` in `eos/private/eosdt_eval.f90:75-187`),
/// returning `Ok(None)` when the component sets `skip = .true.` (such as `HELM`
/// off-table).
#[allow(clippy::too_many_arguments)]
pub fn try_test_one_eosdt_component(
    ht: &HelmTable,
    which_eos: EosComponent,
    z: f64,
    x: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z_int: &[usize],
    azion: &[f64],
    acmi: &[f64],
    a_baryon: &[f64],
    rho_in: Option<f64>,
    log_rho_in: Option<f64>,
    t_in: Option<f64>,
    log_t_in: Option<f64>,
    cfg: &EosConfig,
) -> Result<Option<EosEvalOutput>, EosError> {
    let (t, log_t) =
        resolve_dt_pair(t_in, log_t_in, "T", "test_one_eosdt_component")?;
    let (rho, log_rho) =
        resolve_dt_pair(rho_in, log_rho_in, "Rho", "test_one_eosdt_component")?;
    try_test_one_eosdt_component_resolved(
        ht, which_eos, z, x, abar, zbar, xa, z_int, azion, acmi, a_baryon, rho,
        log_rho, t, log_t, cfg,
    )
}

/// Evaluates a single EOS component directly from precomputed composition
/// weights (`Test_one_eosDT_component` in `eos/private/eosdt_eval.f90:75-187`),
/// mapping `skip = .true.` to `Err(EosError::OffTable)`.
#[allow(clippy::too_many_arguments)]
pub fn test_one_eosdt_component(
    ht: &HelmTable,
    which_eos: EosComponent,
    z: f64,
    x: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    z_int: &[usize],
    azion: &[f64],
    acmi: &[f64],
    a_baryon: &[f64],
    rho_in: Option<f64>,
    log_rho_in: Option<f64>,
    t_in: Option<f64>,
    log_t_in: Option<f64>,
    cfg: &EosConfig,
) -> Result<EosEvalOutput, EosError> {
    let (t, log_t) =
        resolve_dt_pair(t_in, log_t_in, "T", "test_one_eosdt_component")?;
    let (rho, log_rho) =
        resolve_dt_pair(rho_in, log_rho_in, "Rho", "test_one_eosdt_component")?;
    try_test_one_eosdt_component_resolved(
        ht, which_eos, z, x, abar, zbar, xa, z_int, azion, acmi, a_baryon, rho,
        log_rho, t, log_t, cfg,
    )?
    .ok_or_else(|| EosError::OffTable {
        context: "test_one_eosdt_component",
        detail: format!(
            "component {which_eos:?} skipped evaluation at rho={rho:e}, T={t:e}"
        ),
    })
}

/// Evaluates a single EOS component from composition `chem_id`/`xa`
/// (`eosDT_get_component` in `eos/public/eos_lib.f90:149-221`).
#[allow(clippy::too_many_arguments)]
pub fn eos_dt_get_component(
    ht: &HelmTable,
    which_eos: EosComponent,
    chem_id: &[usize],
    xa: &[f64],
    rho_in: Option<f64>,
    log_rho_in: Option<f64>,
    t_in: Option<f64>,
    log_t_in: Option<f64>,
    cfg: &EosConfig,
) -> Result<EosEvalOutput, EosError> {
    let catalog = NuclideCatalog::builtin_ref();
    let comp =
        get_composition_info(catalog, chem_id, xa, true).map_err(|e| {
            EosError::InvalidState {
                context: "eos_dt_get_component",
                detail: e.to_string(),
            }
        })?;
    let (z_int, azion, acmi, a_baryon) =
        extract_species_weights(catalog, chem_id, "eos_dt_get_component")?;
    try_test_one_eosdt_component(
        ht, which_eos, comp.xz, comp.xh, comp.abar, comp.zbar, xa, &z_int,
        &azion, &acmi, &a_baryon, rho_in, log_rho_in, t_in, log_t_in, cfg,
    )?
    .ok_or_else(|| EosError::OffTable {
        context: "eos_dt_get_component",
        detail: format!("component {which_eos:?} skipped evaluation"),
    })
}

#[cfg(test)]
mod tests {
    use super::{combine_level_skippable, compute_xz_from_weights, EosConfig};
    use crate::types::{EosError, EosEvalOutput, I_LN_PGAS};

    #[test]
    fn test_combine_level_skippable_and_xz_weights_match_upstream() {
        let mut out1 = EosEvalOutput::zeros(1);
        out1.res[I_LN_PGAS] = 10.0;
        let mut out2 = EosEvalOutput::zeros(1);
        out2.res[I_LN_PGAS] = 20.0;
        let cfg = EosConfig::default();

        // alfa == 0.0 short-circuits without invoking 2nd.
        let r_zero = combine_level_skippable(
            0.0,
            0.0,
            0.0,
            &cfg,
            || Ok(Some(out1.clone())),
            || panic!("eval_2nd must not run when alfa == 0.0 succeeds"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(r_zero.res[I_LN_PGAS], 10.0);

        // Any non-fatal EosError (including TableIo) converts to skip under
        // `okay_to_convert_ierr_to_skip`, while `EosError::Fatal` propagates.
        let r_skip = combine_level_skippable(
            0.5,
            0.0,
            0.0,
            &cfg,
            || {
                Err(EosError::OffTable {
                    context: "test",
                    detail: "off table".to_string(),
                })
            },
            || Ok(Some(out2.clone())),
        )
        .unwrap()
        .unwrap();
        assert_eq!(r_skip.res[I_LN_PGAS], 20.0);

        let r_skip_io = combine_level_skippable(
            0.5,
            0.0,
            0.0,
            &cfg,
            || {
                Err(EosError::TableIo {
                    context: "test",
                    detail: "missing table".to_string(),
                })
            },
            || Ok(Some(out2.clone())),
        )
        .unwrap()
        .unwrap();
        assert_eq!(r_skip_io.res[I_LN_PGAS], 20.0);

        let err_fatal = combine_level_skippable(
            0.5,
            0.0,
            0.0,
            &cfg,
            || {
                Err(EosError::Fatal {
                    context: "test",
                    detail: "mesa_error stop".to_string(),
                })
            },
            || Ok(Some(out2.clone())),
        )
        .unwrap_err();
        assert!(matches!(err_fatal, EosError::Fatal { .. }));

        // Negative alfa (< 0.0) runs both eval_1st and eval_2nd per
        // `combine_for_eosdt` (`eos/private/eosdt_eval.f90:1524-1579`) with
        // hardcoded `linear_blend = false` (`eos/private/eosdt_eval.f90:1492`).
        let called_2nd = std::cell::Cell::new(false);
        let r_neg = combine_level_skippable(
            -0.1,
            0.0,
            0.0,
            &EosConfig {
                linear_blend: true,
                ..cfg
            },
            || Ok(Some(out1.clone())),
            || {
                called_2nd.set(true);
                Ok(Some(out2.clone()))
            },
        )
        .unwrap()
        .unwrap();
        assert!(called_2nd.get());
        let expected_neg = crate::blend::blend_eos_results(
            -0.1, 0.0, 0.0, false, &out2, &out1,
        );
        assert_eq!(
            r_neg.res[I_LN_PGAS].to_bits(),
            expected_neg.res[I_LN_PGAS].to_bits()
        );
        assert_ne!(r_neg.res[I_LN_PGAS], 9.0);

        // NaN or > 1 alfa skips `eval_1st`, runs `eval_2nd`, and rejects unset 1st (#169, #1425).
        let err_nan_alfa = combine_level_skippable(
            f64::NAN,
            0.0,
            0.0,
            &cfg,
            || panic!("eval_1st must not run when alfa is NaN"),
            || Ok(Some(out2.clone())),
        )
        .unwrap_err();
        assert!(matches!(err_nan_alfa, EosError::InvalidState { .. }));

        // compute_xz_from_weights preserves un-clamped X and matches
        // `chem_lib.o:0x1ae9,0x1af5` (`NaN -> 1.0` for Z).
        let (x, z) = compute_xz_from_weights(&[1, 2], &[1.00005, 0.0]);
        assert!((x - 1.00005).abs() < 1e-15);
        assert_eq!(z, 0.0);
        let (_, z_nan) = compute_xz_from_weights(&[1, 2], &[f64::NAN, 0.2]);
        assert_eq!(z_nan, 1.0);
    }

    #[test]
    fn eos_dt_get_from_controls_rejects_custom_table_prefix_and_suffix() {
        let ht = crate::helm::HelmTable::builtin().expect("builtin helm");
        let catalog = spyres_chem::NuclideCatalog::builtin_ref();
        let chem_id = [
            catalog.get_by_name("h1").expect("h1").chem_id,
            catalog.get_by_name("he4").expect("he4").chem_id,
        ];
        let xa = [0.7, 0.3];

        let custom_prefix = crate::eos_ctrls_io::EosControlsState {
            eosdt_file_prefix: String::from("custom"),
            ..Default::default()
        };
        let err_p = super::eos_dt_get_from_controls(
            ht,
            1.0e-3,
            -3.0,
            1.0e5,
            5.0,
            &chem_id,
            &xa,
            &custom_prefix,
            None,
        )
        .expect_err("custom eosdt_file_prefix must fail");
        assert!(err_p.to_string().contains("eosDT_file_prefix"));

        let mut suffix = custom_prefix.suffix_for_free_eos_z.clone();
        suffix[0] = String::from("_ALT");
        let custom_suffix = crate::eos_ctrls_io::EosControlsState {
            suffix_for_free_eos_z: suffix,
            ..Default::default()
        };
        let err_s = super::eos_dt_get_from_controls(
            ht,
            1.0e-3,
            -3.0,
            1.0e5,
            5.0,
            &chem_id,
            &xa,
            &custom_suffix,
            None,
        )
        .expect_err("custom suffix_for_free_eos_z must fail");
        assert!(err_s.to_string().contains("suffix_for_FreeEOS_Z"));
    }
}
