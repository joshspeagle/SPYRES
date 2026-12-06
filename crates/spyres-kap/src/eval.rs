// SPDX-License-Identifier: GPL-3.0-or-later
//! Top-level opacity evaluation and regime blending (`kap_eval.f90` and `kap_lib.f90`).
//!
//! Mirrors `Get_kap_Results`, `combine_rad_with_conduction`, `kap_get`, and
//! `kap_get_zones`.

use crate::blend::quintic_smootherstep;
pub use crate::blend::{
    get_kap_high_t_results, get_kap_low_t_results,
    get_kap_low_t_results_with_hooks, get_kap_results_blend_t,
    get_kap_results_blend_t_with_hooks,
};
use crate::compton::compton_opacity;
use crate::conduction::do_electron_conduction;
use crate::loader::kap_tables;
use crate::types::{
    KapConfig, KapError, KapEvalOutput, KapHooks, I_FRAC_COMPTON,
    I_FRAC_HIGH_T, I_FRAC_LOW_T, I_FRAC_TYPE2, NUM_KAP_FRACS,
};
use rayon::prelude::*;
use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_math::{exp10, log10, safe_log10};
use spyres_utils::is_bad;

/// Evaluate full radiative, Compton, and electron-conduction opacity at explicit
/// composition moments (`Get_kap_Results` in `kap/private/kap_eval.f90`).
///
/// # Errors
/// Returns [`KapError`] if any underlying table evaluation fails.
pub fn get_kap_results(
    cfg: &KapConfig,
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
        cfg,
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
        None,
    )
}

/// Evaluate full radiative, Compton, and electron-conduction opacity at explicit
/// composition moments with optional [`KapHooks`] (`Get_kap_Results` in
/// `kap/private/kap_eval.f90`).
///
/// # Errors
/// Returns [`KapError`] if any underlying table or hook evaluation fails.
pub fn get_kap_results_with_hooks(
    cfg: &KapConfig,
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
    hooks: Option<&dyn KapHooks>,
) -> Result<KapEvalOutput, KapError> {
    let rho = exp10(log_rho);
    let t = exp10(log_t);

    let log_rho_ad = AutoDiffReal2VarOrder1 {
        val: log_rho,
        d1: [1.0, 0.0],
    };
    let log_t_ad = AutoDiffReal2VarOrder1 {
        val: log_t,
        d1: [0.0, 1.0],
    };
    let log_r_ad = log_rho_ad - log_t_ad * 3.0 + 18.0;

    let (log_t_compton_blend_hi, log_r_compton_blend_lo) =
        kap_tables()?.compton_blend_bounds(cfg)?;
    let log_t_compton_blend_lo = log_t_compton_blend_hi - 0.5;
    let log_r_compton_blend_hi = log_r_compton_blend_lo + 0.5;

    // `kap/private/kap_eval.f90:111-136`: return `1.0` directly when at/past
    // the high-T / low-R Compton blend threshold.
    let blend_log_t = if log_t_ad.val >= log_t_compton_blend_hi {
        AutoDiffReal2VarOrder1::from(1.0)
    } else if log_t_ad.val > log_t_compton_blend_lo {
        let u = (log_t_ad - log_t_compton_blend_lo)
            / (log_t_compton_blend_hi - log_t_compton_blend_lo);
        quintic_smootherstep(u)
    } else {
        AutoDiffReal2VarOrder1::from(0.0)
    };

    let blend_log_r = if log_r_ad.val <= log_r_compton_blend_lo {
        AutoDiffReal2VarOrder1::from(1.0)
    } else if log_r_ad.val <= log_r_compton_blend_hi {
        let u = (log_r_compton_blend_hi - log_r_ad)
            / (log_r_compton_blend_hi - log_r_compton_blend_lo);
        quintic_smootherstep(u)
    } else {
        AutoDiffReal2VarOrder1::from(0.0)
    };

    let one = AutoDiffReal2VarOrder1::from(1.0);
    let blend = one - (one - blend_log_t) * (one - blend_log_r);

    let mut kap_fracs = [0.0_f64; NUM_KAP_FRACS];
    kap_fracs[I_FRAC_COMPTON] = blend.val;

    let logkap_compton = if blend.val > 0.0 {
        let (kc, dlnkc_dr, dlnkc_dt) = if let Some(res) = hooks.and_then(|h| {
            h.other_compton_opacity(
                cfg,
                rho,
                t,
                lnfree_e,
                d_lnfree_e_dln_rho,
                d_lnfree_e_dln_t,
                eta,
                d_eta_dln_rho,
                d_eta_dln_t,
            )
        }) {
            res?
        } else {
            compton_opacity(
                rho,
                t,
                lnfree_e,
                d_lnfree_e_dln_rho,
                d_lnfree_e_dln_t,
                eta,
                d_eta_dln_rho,
                d_eta_dln_t,
            )
        };
        AutoDiffReal2VarOrder1 {
            val: log10(kc),
            d1: [dlnkc_dr, dlnkc_dt],
        }
    } else {
        // `kap/private/kap_eval.f90:161, 168`: `kap_compton = 1d-30`, `log10(kap_compton)`.
        AutoDiffReal2VarOrder1::from(log10(1.0e-30))
    };

    let logkap_rad_tbl = if blend.val < 1.0 {
        let (f_low, f_high, f_type2, kr, dlnkr_dr, dlnkr_dt) =
            if let Some(res) = hooks.and_then(|h| {
                h.other_radiative_opacity(
                    cfg, x, z, xc, xn, xo, xne, log_rho, log_t,
                )
            }) {
                res?
            } else {
                get_kap_results_blend_t_with_hooks(
                    cfg, x, z, xc, xn, xo, xne, log_rho, log_t, hooks,
                )?
            };
        kap_fracs[I_FRAC_LOW_T] = (1.0 - blend.val) * f_low;
        kap_fracs[I_FRAC_HIGH_T] = (1.0 - blend.val) * f_high;
        kap_fracs[I_FRAC_TYPE2] = f_type2;
        AutoDiffReal2VarOrder1 {
            val: log10(kr),
            d1: [dlnkr_dr, dlnkr_dt],
        }
    } else {
        kap_fracs[I_FRAC_LOW_T] = 0.0;
        kap_fracs[I_FRAC_HIGH_T] = 0.0;
        kap_fracs[I_FRAC_TYPE2] = 0.0;
        // `kap/private/kap_eval.f90:197, 204`: `kap_rad = 1d-30`, `log10(kap_rad)`.
        AutoDiffReal2VarOrder1::from(log10(1.0e-30))
    };

    let logkap_rad = blend * logkap_compton + (one - blend) * logkap_rad_tbl;
    let kap_rad = exp10(logkap_rad.val);
    let dlnkap_rad_dln_rho = logkap_rad.d1[0];
    let dlnkap_rad_dln_t = logkap_rad.d1[1];

    let (kap, dlnkap_dln_rho, dlnkap_dln_t) =
        combine_rad_with_conduction_with_hooks(
            cfg,
            log_rho,
            log_t,
            zbar,
            kap_rad,
            dlnkap_rad_dln_rho,
            dlnkap_rad_dln_t,
            hooks,
        )?;

    Ok(KapEvalOutput {
        kap,
        log10_kap: safe_log10(kap),
        dlnkap_dln_rho,
        dlnkap_dln_t,
        kap_fracs,
    })
}

/// Combine radiative opacity $\kappa_{\mathrm{rad}}$ with conductive opacity
/// $\kappa_{\mathrm{ec}}$ in harmonic parallel (`combine_rad_with_conduction`).
///
/// # Errors
/// Returns [`KapError`] if electron conduction evaluation fails.
pub(crate) enum CombineRawError {
    ElectronCond(KapError),
    BadKapEc,
}

pub(crate) fn combine_rad_with_conduction_raw(
    cfg: &KapConfig,
    log_rho: f64,
    log_t: f64,
    zbar: f64,
    kap_rad: f64,
    dlnkap_rad_dln_rho: f64,
    dlnkap_rad_dln_t: f64,
    hooks: Option<&dyn KapHooks>,
) -> Result<(f64, f64, f64), CombineRawError> {
    if !cfg.include_electron_conduction {
        return Ok((kap_rad, dlnkap_rad_dln_rho, dlnkap_rad_dln_t));
    }
    let (kap_ec, dlnkap_ec_dln_rho, dlnkap_ec_dln_t) = if let Some(res) = hooks
        .and_then(|h| h.other_elect_cond_opacity(cfg, zbar, log_rho, log_t))
    {
        res.map_err(CombineRawError::ElectronCond)?
    } else {
        do_electron_conduction(cfg, zbar, log_rho, log_t)
            .map_err(CombineRawError::ElectronCond)?
    };
    if is_bad(kap_ec) {
        return Err(CombineRawError::BadKapEc);
    }
    let kap = 1.0 / (1.0 / kap_rad + 1.0 / kap_ec);
    let dlnkap_dln_rho = (kap / kap_rad) * dlnkap_rad_dln_rho
        + (kap / kap_ec) * dlnkap_ec_dln_rho;
    let dlnkap_dln_t =
        (kap / kap_rad) * dlnkap_rad_dln_t + (kap / kap_ec) * dlnkap_ec_dln_t;
    Ok((kap, dlnkap_dln_rho, dlnkap_dln_t))
}

/// Combine radiative opacity $\kappa_{\mathrm{rad}}$ with conductive opacity
/// $\kappa_{\mathrm{ec}}$ in harmonic parallel (`combine_rad_with_conduction`).
///
/// # Errors
/// Returns [`KapError`] if electron conduction evaluation fails or produces a
/// non-finite `kap_ec`, `kap`, or logarithmic derivative (`kap_eval.f90:737-783`).
pub fn combine_rad_with_conduction(
    cfg: &KapConfig,
    log_rho: f64,
    log_t: f64,
    zbar: f64,
    kap_rad: f64,
    dlnkap_rad_dln_rho: f64,
    dlnkap_rad_dln_t: f64,
) -> Result<(f64, f64, f64), KapError> {
    combine_rad_with_conduction_with_hooks(
        cfg,
        log_rho,
        log_t,
        zbar,
        kap_rad,
        dlnkap_rad_dln_rho,
        dlnkap_rad_dln_t,
        None,
    )
}

/// Combine radiative opacity $\kappa_{\mathrm{rad}}$ with conductive opacity
/// $\kappa_{\mathrm{ec}}$ in harmonic parallel with optional [`KapHooks`]
/// (`combine_rad_with_conduction` in `kap/private/kap_eval.f90`).
///
/// # Errors
/// Returns [`KapError`] if electron conduction evaluation fails or produces a
/// non-finite `kap_ec`, `kap`, or logarithmic derivative.
pub fn combine_rad_with_conduction_with_hooks(
    cfg: &KapConfig,
    log_rho: f64,
    log_t: f64,
    zbar: f64,
    kap_rad: f64,
    dlnkap_rad_dln_rho: f64,
    dlnkap_rad_dln_t: f64,
    hooks: Option<&dyn KapHooks>,
) -> Result<(f64, f64, f64), KapError> {
    let (kap, dlnkap_dln_rho, dlnkap_dln_t) = combine_rad_with_conduction_raw(
        cfg,
        log_rho,
        log_t,
        zbar,
        kap_rad,
        dlnkap_rad_dln_rho,
        dlnkap_rad_dln_t,
        hooks,
    )
    .map_err(|e| match e {
        CombineRawError::ElectronCond(kap_err) => kap_err,
        CombineRawError::BadKapEc => KapError::NumericalFailure(
            "non-finite kap_ec in combine_rad_with_conduction",
        ),
    })?;
    if cfg.include_electron_conduction {
        if is_bad(kap) {
            return Err(KapError::NumericalFailure(
                "non-finite kap in combine_rad_with_conduction",
            ));
        }
        if is_bad(dlnkap_dln_rho) {
            return Err(KapError::NumericalFailure(
                "non-finite dlnkap_dlnRho in combine_rad_with_conduction",
            ));
        }
        if is_bad(dlnkap_dln_t) {
            return Err(KapError::NumericalFailure(
                "non-finite dlnkap_dlnT in combine_rad_with_conduction",
            ));
        }
    }
    Ok((kap, dlnkap_dln_rho, dlnkap_dln_t))
}

/// Evaluate electron conduction opacity (`kap_get_elect_cond_opacity` in `kap_lib.f90`).
///
/// # Errors
/// Returns [`KapError`] if electron conduction evaluation fails.
pub fn kap_get_elect_cond_opacity(
    cfg: &KapConfig,
    zbar: f64,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64), KapError> {
    do_electron_conduction(cfg, zbar, log_rho, log_t)
}

/// Evaluate electron conduction opacity with optional [`KapHooks`]
/// (`kap_get_elect_cond_opacity` in `kap_lib.f90`).
///
/// # Errors
/// Returns [`KapError`] if electron conduction or hook evaluation fails.
pub fn kap_get_elect_cond_opacity_with_hooks(
    cfg: &KapConfig,
    zbar: f64,
    log_rho: f64,
    log_t: f64,
    hooks: Option<&dyn KapHooks>,
) -> Result<(f64, f64, f64), KapError> {
    if let Some(res) = hooks
        .and_then(|h| h.other_elect_cond_opacity(cfg, zbar, log_rho, log_t))
    {
        return res;
    }
    kap_get_elect_cond_opacity(cfg, zbar, log_rho, log_t)
}

/// Evaluate Compton scattering opacity (`kap_get_compton_opacity` in `kap_lib.f90`).
///
/// # Errors
/// Returns [`KapError`] only when invoked through hooks; built-in Compton
/// scattering is infallible.
pub fn kap_get_compton_opacity(
    _cfg: &KapConfig,
    rho: f64,
    t: f64,
    lnfree_e: f64,
    d_lnfree_e_dln_rho: f64,
    d_lnfree_e_dln_t: f64,
    eta: f64,
    d_eta_dln_rho: f64,
    d_eta_dln_t: f64,
) -> Result<(f64, f64, f64), KapError> {
    Ok(compton_opacity(
        rho,
        t,
        lnfree_e,
        d_lnfree_e_dln_rho,
        d_lnfree_e_dln_t,
        eta,
        d_eta_dln_rho,
        d_eta_dln_t,
    ))
}

/// Evaluate Compton scattering opacity with optional [`KapHooks`]
/// (`kap_get_compton_opacity` in `kap_lib.f90`).
///
/// # Errors
/// Returns [`KapError`] if a hook callback returns an error.
pub fn kap_get_compton_opacity_with_hooks(
    cfg: &KapConfig,
    rho: f64,
    t: f64,
    lnfree_e: f64,
    d_lnfree_e_dln_rho: f64,
    d_lnfree_e_dln_t: f64,
    eta: f64,
    d_eta_dln_rho: f64,
    d_eta_dln_t: f64,
    hooks: Option<&dyn KapHooks>,
) -> Result<(f64, f64, f64), KapError> {
    if let Some(res) = hooks.and_then(|h| {
        h.other_compton_opacity(
            cfg,
            rho,
            t,
            lnfree_e,
            d_lnfree_e_dln_rho,
            d_lnfree_e_dln_t,
            eta,
            d_eta_dln_rho,
            d_eta_dln_t,
        )
    }) {
        return res;
    }
    kap_get_compton_opacity(
        cfg,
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

/// Evaluate blended radiative opacity without Compton or conduction
/// (`kap_get_radiative_opacity` in `kap_lib.f90`).
///
/// Returns `(frac_low_t, frac_high_t, frac_type2, kap, dlnkap_dln_rho, dlnkap_dln_t)`.
///
/// # Errors
/// Returns [`KapError`] if radiative table evaluation fails.
pub fn kap_get_radiative_opacity(
    cfg: &KapConfig,
    x: f64,
    z: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    xne: f64,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64, f64, f64, f64), KapError> {
    get_kap_results_blend_t(cfg, x, z, xc, xn, xo, xne, log_rho, log_t)
}

/// Evaluate blended radiative opacity with optional [`KapHooks`]
/// (`kap_get_radiative_opacity` in `kap_lib.f90`).
///
/// # Errors
/// Returns [`KapError`] if radiative table or hook evaluation fails.
pub fn kap_get_radiative_opacity_with_hooks(
    cfg: &KapConfig,
    x: f64,
    z: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    xne: f64,
    log_rho: f64,
    log_t: f64,
    hooks: Option<&dyn KapHooks>,
) -> Result<(f64, f64, f64, f64, f64, f64), KapError> {
    if let Some(res) = hooks.and_then(|h| {
        h.other_radiative_opacity(cfg, x, z, xc, xn, xo, xne, log_rho, log_t)
    }) {
        return res;
    }
    get_kap_results_blend_t_with_hooks(
        cfg, x, z, xc, xn, xo, xne, log_rho, log_t, hooks,
    )
}

/// Evaluate total opacity from a nuclear species list `(chem_id, xa)` (`kap_get` in `kap_lib.f90`).
///
/// `chem_id` contains 1-based MESA nuclide indices (`ih1 = 2`, `ihe4 = 7`, etc.).
///
/// # Errors
/// Returns [`KapError`] if `chem_id.len() != xa.len()` or table evaluation fails.
pub fn kap_get(
    cfg: &KapConfig,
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
        cfg,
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
        None,
    )
}

/// Evaluate total opacity from a nuclear species list `(chem_id, xa)` with
/// optional [`KapHooks`] (`kap_get` in `kap_lib.f90`).
///
/// # Errors
/// Returns [`KapError`] if `chem_id.len() != xa.len()`, any nuclide ID is
/// invalid, or table/hook evaluation fails.
pub fn kap_get_with_hooks(
    cfg: &KapConfig,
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
    hooks: Option<&dyn KapHooks>,
) -> Result<KapEvalOutput, KapError> {
    if chem_id.len() != xa.len() {
        return Err(KapError::InvalidComposition("chem_id.len() != xa.len()"));
    }
    let catalog = NuclideCatalog::builtin_ref();
    let comp =
        get_composition_info(catalog, chem_id, xa, true).map_err(|_| {
            KapError::InvalidComposition("invalid chem_id in kap_get")
        })?;
    let mut xc = 0.0_f64;
    let mut xn = 0.0_f64;
    let mut xo = 0.0_f64;
    let mut xne = 0.0_f64;
    for (&cid, &x_i) in chem_id.iter().zip(xa.iter()) {
        if let Some(iso) = catalog.get_by_id(cid) {
            match iso.z {
                6 => xc += x_i,
                7 => xn += x_i,
                8 => xo += x_i,
                10 => xne += x_i,
                _ => {}
            }
        }
    }
    get_kap_results_with_hooks(
        cfg,
        comp.zbar,
        comp.xh,
        comp.xz,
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
        hooks,
    )
}

/// Evaluate `get_kap_results` across `N` stellar zones in parallel using `rayon`.
///
/// # Errors
/// Returns the first [`KapError`] encountered across the zone batch.
pub fn kap_get_zones(
    cfg: &KapConfig,
    zbar: &[f64],
    x: &[f64],
    z: &[f64],
    xc: &[f64],
    xn: &[f64],
    xo: &[f64],
    xne: &[f64],
    log_rho: &[f64],
    log_t: &[f64],
    lnfree_e: &[f64],
    d_lnfree_e_dln_rho: &[f64],
    d_lnfree_e_dln_t: &[f64],
    eta: &[f64],
    d_eta_dln_rho: &[f64],
    d_eta_dln_t: &[f64],
) -> Result<Vec<KapEvalOutput>, KapError> {
    let n = log_rho.len();
    if zbar.len() != n
        || x.len() != n
        || z.len() != n
        || xc.len() != n
        || xn.len() != n
        || xo.len() != n
        || xne.len() != n
        || log_t.len() != n
        || lnfree_e.len() != n
        || d_lnfree_e_dln_rho.len() != n
        || d_lnfree_e_dln_t.len() != n
        || eta.len() != n
        || d_eta_dln_rho.len() != n
        || d_eta_dln_t.len() != n
    {
        return Err(KapError::InvalidComposition(
            "mismatched zone slice lengths in kap_get_zones",
        ));
    }
    (0..n)
        .into_par_iter()
        .map(|k| {
            get_kap_results(
                cfg,
                zbar[k],
                x[k],
                z[k],
                xc[k],
                xn[k],
                xo[k],
                xne[k],
                log_rho[k],
                log_t[k],
                lnfree_e[k],
                d_lnfree_e_dln_rho[k],
                d_lnfree_e_dln_t[k],
                eta[k],
                d_eta_dln_rho[k],
                d_eta_dln_t[k],
            )
        })
        .collect()
}
