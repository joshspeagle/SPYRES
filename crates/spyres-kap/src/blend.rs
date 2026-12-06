// SPDX-License-Identifier: GPL-3.0-or-later
//! Radiative opacity regime blending (`Get_kap_Results_blend_T`,
//! `Get_kap_highT_Results`, `Get_kap_lowT_Results` in `kap/private/kap_eval.f90`).

use crate::aesopus_h5::resolve_aesopus_data;
use crate::co::get1_kap_co_results;
use crate::fixed::get1_kap_fixed_metal_results;
use crate::loader::kap_tables;
use crate::low_t::{aesopus_get_with_data, kapcn_get};
use crate::types::{KapConfig, KapError, KapHooks, KapLowTOption};
use spyres_autodiff::{f_max_mesa, f_min_mesa, AutoDiffReal2VarOrder1};
use spyres_const::LN10;
use spyres_math::{exp10, log10};
use spyres_utils::is_bad;

const KAP_MIN_LOG_RHO: f64 = -40.0;
const KAP_CN_ZC: f64 = 0.1644;
const KAP_CN_ZN: f64 = 0.0532;

/// Quintic smootherstep $S_2(u) = 6u^5 - 15u^4 + 10u^3$ over `AutoDiffReal2VarOrder1`.
pub(crate) fn quintic_smootherstep(
    u: AutoDiffReal2VarOrder1,
) -> AutoDiffReal2VarOrder1 {
    let u2 = u * u;
    let u3 = u2 * u;
    -(u3 * ((u * (u * (-6.0) + 15.0)) - 10.0))
}

/// Evaluate radiative opacity across the low-$T$ to high-$T$ blend
/// (`Get_kap_Results_blend_T` in `kap/private/kap_eval.f90`).
///
/// Returns `(frac_lowT, frac_highT, frac_Type2, kap, dlnkap_dln_rho, dlnkap_dln_t)`.
///
/// # Errors
/// Returns [`KapError`] if the underlying high-$T$ or low-$T$ evaluation fails.
pub fn get_kap_results_blend_t(
    cfg: &KapConfig,
    x: f64,
    z: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    xne: f64,
    log_rho_in: f64,
    log_t: f64,
) -> Result<(f64, f64, f64, f64, f64, f64), KapError> {
    get_kap_results_blend_t_with_hooks(
        cfg, x, z, xc, xn, xo, xne, log_rho_in, log_t, None,
    )
}

/// Evaluate radiative opacity across the low-$T$ to high-$T$ blend with optional
/// [`KapHooks`] (`Get_kap_Results_blend_T` in `kap/private/kap_eval.f90`).
///
/// # Errors
/// Returns [`KapError`] if the underlying high-$T$, low-$T$, or hook evaluation fails.
pub fn get_kap_results_blend_t_with_hooks(
    cfg: &KapConfig,
    x: f64,
    z: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    xne: f64,
    log_rho_in: f64,
    log_t: f64,
    hooks: Option<&dyn KapHooks>,
) -> Result<(f64, f64, f64, f64, f64, f64), KapError> {
    let (log_rho, clipped_rho) = if log_rho_in < KAP_MIN_LOG_RHO {
        (KAP_MIN_LOG_RHO, true)
    } else {
        (log_rho_in, false)
    };

    let (high_t_min, low_t_max) = kap_tables()?.temp_blend_bounds(cfg)?;
    let lower_bdy = f_max_mesa(high_t_min, cfg.kap_blend_log_t_lower_bdy);
    let upper_bdy = f_min_mesa(low_t_max, cfg.kap_blend_log_t_upper_bdy);

    let (
        frac_low_t,
        frac_high_t,
        frac_type2,
        kap,
        dlnkap_dln_rho,
        dlnkap_dln_t,
    ) = if log_t <= lower_bdy {
        let (k_lt, mut dk_lt_dr, dk_lt_dt) = get_kap_low_t_results_with_hooks(
            cfg, x, z, xc, xn, xo, log_rho, log_t, hooks,
        )?;
        if clipped_rho {
            dk_lt_dr = 0.0;
        }
        (1.0, 0.0, 0.0, k_lt, dk_lt_dr, dk_lt_dt)
    } else if log_t >= upper_bdy {
        let (f_t2, k_ht, mut dk_ht_dr, dk_ht_dt) =
            get_kap_high_t_results(cfg, x, z, xc, xn, xo, xne, log_rho, log_t)?;
        if clipped_rho {
            dk_ht_dr = 0.0;
        }
        (0.0, 1.0, f_t2, k_ht, dk_ht_dr, dk_ht_dt)
    } else {
        let (kap2, mut dlnkap2_dr, dlnkap2_dt) =
            get_kap_low_t_results_with_hooks(
                cfg, x, z, xc, xn, xo, log_rho, log_t, hooks,
            )?;
        if clipped_rho {
            dlnkap2_dr = 0.0;
        }
        let (f_t2, kap1, mut dlnkap1_dr, dlnkap1_dt) =
            get_kap_high_t_results(cfg, x, z, xc, xn, xo, xne, log_rho, log_t)?;
        if clipped_rho {
            dlnkap1_dr = 0.0;
        }

        // Match `kap/private/kap_eval.f90:345-364`: plain `f64` blend factor
        // and quintic smootherstep (direct IEEE-754 division rather than
        // `DualOrder1::div(f64)`, which multiplies by `1.0 / denom`).
        let alfa0 = (log_t - lower_bdy) / (upper_bdy - lower_bdy);
        let d_alfa0_dln_t = 1.0 / (upper_bdy - lower_bdy) / LN10;

        let alfa =
            -alfa0 * alfa0 * alfa0 * (-10.0 + alfa0 * (15.0 - 6.0 * alfa0));
        let d_alfa_dln_t = 30.0
            * (alfa0 - 1.0)
            * (alfa0 - 1.0)
            * alfa0
            * alfa0
            * d_alfa0_dln_t;

        let beta = 1.0 - alfa;
        let d_beta_dln_t = -d_alfa_dln_t;

        let log_kap1 = log10(kap1);
        let log_kap2 = log10(kap2);

        let log_kap = alfa * log_kap1 + beta * log_kap2;
        let dlnkap_dr = alfa * dlnkap1_dr + beta * dlnkap2_dr;
        let dlnkap_dt = alfa * dlnkap1_dt
            + beta * dlnkap2_dt
            + d_alfa_dln_t * log_kap1 * LN10
            + d_beta_dln_t * log_kap2 * LN10;
        let kap_blend = exp10(log_kap);
        (beta, alfa, f_t2, kap_blend, dlnkap_dr, dlnkap_dt)
    };

    Ok((
        frac_low_t,
        frac_high_t,
        frac_type2,
        kap,
        dlnkap_dln_rho,
        dlnkap_dln_t,
    ))
}

/// Evaluate high-temperature radiative opacity across Type 1 and Type 2 tables
/// (`Get_kap_highT_Results` in `kap/private/kap_eval.f90`).
///
/// Returns `(frac_Type2, kap, dlnkap_dln_rho, dlnkap_dln_t)`.
///
/// # Errors
/// Returns [`KapError`] if table evaluation fails or `zbase < 0` when required.
pub fn get_kap_high_t_results(
    cfg: &KapConfig,
    x: f64,
    z: f64,
    xc: f64,
    _xn: f64,
    xo: f64,
    _xne: f64,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64, f64), KapError> {
    let (frac_type2, z_type1, zbase, dxc, dxo) = if cfg.use_type2_opacities {
        let zbase = cfg.zbase;
        if zbase < 0.0 {
            return Err(KapError::InvalidComposition(
                "must supply zbase for Type 2 opacities",
            ));
        }
        let z_type1 = if cfg.use_zbase_for_type1 {
            f_min_mesa(zbase, z)
        } else {
            z
        };
        let mut frac_t2 = 1.0_f64;
        let mut dxc = 0.0_f64;
        let mut dxo = 0.0_f64;

        let tables = kap_tables()?;
        let co_prefix = cfg.kap_co_option.prefix();
        if let Some(co_table0) = tables
            .co_sets
            .iter()
            .find(|s| s.prefix == co_prefix)
            .and_then(|s| s.z_tables.first())
        {
            let (fc, fo) = (co_table0.zfrac_c, co_table0.zfrac_o);
            dxc = f_max_mesa(xc - fc * zbase, 0.0);
            dxo = f_max_mesa(xo - fo * zbase, 0.0);

            let frac_x = if x >= cfg.kap_type2_full_off_x {
                0.0
            } else if x <= cfg.kap_type2_full_on_x {
                1.0
            } else {
                (cfg.kap_type2_full_off_x - x)
                    / (cfg.kap_type2_full_off_x - cfg.kap_type2_full_on_x)
            };

            // `kap/private/kap_eval.f90:577-588`: compute `frac_dZ` before
            // multiplying by `frac_X`.
            let dz = z - zbase;
            let frac_dz = if dz <= cfg.kap_type2_full_off_dz {
                0.0
            } else if dz >= cfg.kap_type2_full_on_dz {
                1.0
            } else {
                (cfg.kap_type2_full_off_dz - dz)
                    / (cfg.kap_type2_full_off_dz - cfg.kap_type2_full_on_dz)
            };
            frac_t2 *= frac_x * frac_dz;
            if frac_t2 == 0.0 {
                dxc = 0.0;
                dxo = 0.0;
            }
            if is_bad(dxc) || is_bad(dxo) {
                return Err(KapError::NumericalFailure(
                    "non-finite dXC/dXO in get_kap_high_t_results",
                ));
            }
        }
        (frac_t2, z_type1, zbase, dxc, dxo)
    } else {
        (0.0, z, 0.0, 0.0, 0.0)
    };

    let alfa = frac_type2;
    let beta = 1.0 - alfa;

    let (kap_beta, dlnkap_beta_dr, dlnkap_beta_dt) = if beta > 0.0 {
        let (lk, dr, dt) = get1_kap_fixed_metal_results(
            cfg,
            cfg.kap_option.prefix(),
            z_type1,
            x,
            log_rho,
            log_t,
        )?;
        (exp10(lk), dr, dt)
    } else {
        (0.0, 0.0, 0.0)
    };

    let (kap_alfa, dlnkap_alfa_dr, dlnkap_alfa_dt) = if alfa > 0.0 {
        let (lk, dr, dt) =
            get1_kap_co_results(cfg, zbase, x, dxc, dxo, log_rho, log_t)?;
        (exp10(lk), dr, dt)
    } else {
        (0.0, 0.0, 0.0)
    };

    // Always execute `kap_eval.f90:679-695`'s weighted normalization even when
    // `alfa == 0.0` or `beta == 0.0`: `(kap_i * d) / kap_i` differs by 1 ULP
    // from bare `d`, which preserves bitwise derivative parity with `libkap.a`.
    let kap = alfa * kap_alfa + beta * kap_beta;
    if kap < 1.0e-30 {
        return Ok((frac_type2, 1.0e-30, 0.0, 0.0));
    }
    let dlnkap_dln_rho = (alfa * kap_alfa * dlnkap_alfa_dr
        + beta * kap_beta * dlnkap_beta_dr)
        / kap;
    let dlnkap_dln_t = (alfa * kap_alfa * dlnkap_alfa_dt
        + beta * kap_beta * dlnkap_beta_dt)
        / kap;
    Ok((frac_type2, kap, dlnkap_dln_rho, dlnkap_dln_t))
}

/// Evaluate low-temperature radiative opacity (`Get_kap_lowT_Results` in `kap_eval.f90`).
///
/// Returns `(kap, dlnkap_dln_rho, dlnkap_dln_t)`.
///
/// # Errors
/// Returns [`KapError`] if the underlying low-$T$ table evaluation fails or `zbase < 0`
/// for `kapCN` / `AESOPUS`.
pub fn get_kap_low_t_results(
    cfg: &KapConfig,
    x: f64,
    z: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64), KapError> {
    get_kap_low_t_results_with_hooks(
        cfg, x, z, xc, xn, xo, log_rho, log_t, None,
    )
}

/// Evaluate low-temperature radiative opacity with optional [`KapHooks`]
/// (`Get_kap_lowT_Results` in `kap_eval.f90`).
///
/// # Errors
/// Returns [`KapError`] if the underlying low-$T$ table or hook evaluation fails, or
/// if `zbase < 0` for `kapCN` / `AESOPUS`.
pub fn get_kap_low_t_results_with_hooks(
    cfg: &KapConfig,
    x: f64,
    z: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    log_rho: f64,
    log_t: f64,
    hooks: Option<&dyn KapHooks>,
) -> Result<(f64, f64, f64), KapError> {
    if let Some(res) = hooks.and_then(|h| {
        h.other_low_t_opacity(cfg, x, z, xc, xn, xo, log_rho, log_t)
    }) {
        return res;
    }
    match cfg.kap_low_t_option {
        KapLowTOption::KapCn => {
            if cfg.zbase < 0.0 {
                return Err(KapError::InvalidComposition(
                    "must supply zbase >= 0 for kapCN lowT opacities",
                ));
            }
            let zbase = cfg.zbase;
            // `kap/private/kap_eval.f90:439-440`: evaluate directly in IEEE-754
            // floating point so `0/0 -> NaN` and `±x/0 -> ±Inf` flow into
            // `kapCN_get`'s x86 `minsd`/`maxsd` bounds verbatim (#1164).
            let fc = xc / (KAP_CN_ZC * zbase);
            let fn_val = xn / (KAP_CN_ZN * zbase);
            kapcn_get(zbase, x, fc, fn_val, log_rho, log_t)
        }
        KapLowTOption::Aesopus => {
            if cfg.zbase < 0.0 {
                return Err(KapError::InvalidComposition(
                    "must supply zbase >= 0 for AESOPUS lowT opacities",
                ));
            }
            let ka = resolve_aesopus_data(&cfg.aesopus_filename)?;
            aesopus_get_with_data(&ka, cfg.zbase, x, xc, xn, xo, log_rho, log_t)
        }
        _ => {
            let (lk, dlk_dr, dlk_dt) = get1_kap_fixed_metal_results(
                cfg,
                cfg.kap_low_t_option.prefix(),
                z,
                x,
                log_rho,
                log_t,
            )?;
            Ok((exp10(lk), dlk_dr, dlk_dt))
        }
    }
}
