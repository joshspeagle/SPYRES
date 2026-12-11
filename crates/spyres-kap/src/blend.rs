// SPDX-License-Identifier: GPL-3.0-or-later
//! Radiative opacity regime blending (`Get_kap_Results_blend_T`,
//! `Get_kap_highT_Results`, `Get_kap_lowT_Results` in `kap/private/kap_eval.f90`).

use crate::aesopus_h5::resolve_aesopus_data;
use crate::co::get1_kap_co_results;
use crate::fixed::get1_kap_fixed_metal_results;
use crate::loader::kap_tables;
use crate::low_t::{aesopus_get_with_data, kapcn_get};
use crate::types::{KapConfig, KapError, KapLowTOption};
use spyres_autodiff::{
    f_add_mesa, f_div_mesa, f_max_mesa, f_min_mesa, f_mul_mesa, f_sub_mesa,
    AutoDiffReal2VarOrder1,
};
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
        let (k_lt, mut dk_lt_dr, dk_lt_dt) =
            get_kap_low_t_results(cfg, x, z, xc, xn, xo, log_rho, log_t)?;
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
            get_kap_low_t_results(cfg, x, z, xc, xn, xo, log_rho, log_t)?;
        if clipped_rho {
            dlnkap2_dr = 0.0;
        }
        let (f_t2, kap1, mut dlnkap1_dr, dlnkap1_dt) =
            get_kap_high_t_results(cfg, x, z, xc, xn, xo, xne, log_rho, log_t)?;
        if clipped_rho {
            dlnkap1_dr = 0.0;
        }

        // `kap/private/kap_eval.f90:345-364` in the operand order of
        // `kap_eval.o` (`get_kap_results_blend_t`), every operation through
        // the SSE helpers so NaN bits match `x86_64` on every host (`#165`):
        // `subsd` with `logT` and `upper_bdy` in the destination, `divsd`
        // with the numerator in the destination (`+0x1ca4..0x1cbf`).
        let span = f_sub_mesa(upper_bdy, lower_bdy);
        let alfa0 = f_div_mesa(f_sub_mesa(log_t, lower_bdy), span);
        // `1d0/span/ln10` (`+0x1d2f..0x1d37`).
        let d_alfa0_dln_t = f_div_mesa(f_div_mesa(1.0, span), LN10);

        // `+0x1ccf..0x1cf7`: `6*alfa0` (`6` in the destination),
        // `15 - .`, `. * alfa0`, `. - 10`, then times `alfa0**3`
        // (`(alfa0*alfa0)*alfa0`) with the polynomial in the destination.
        // `+0x1d07..0x1d16`: gfortran computes `alfa = -alfa_term` (`xorpd`)
        // and folds `1d0 - (-alfa_term)` into `beta = alfa_term + 1`.
        let poly = f_sub_mesa(
            f_mul_mesa(f_sub_mesa(15.0, f_mul_mesa(6.0, alfa0)), alfa0),
            10.0,
        );
        let alfa0_cubed = f_mul_mesa(f_mul_mesa(alfa0, alfa0), alfa0);
        let alfa_term = f_mul_mesa(poly, alfa0_cubed);
        let alfa = -alfa_term;
        // `+0x1cd3..0x1d3f`: `((30*(alfa0-1))*(alfa0-1))*alfa0`, then
        // `alfa0 * .` (`alfa0` in the destination), then `* d_alfa0_dlnT`.
        let alfa0_m1 = f_sub_mesa(alfa0, 1.0);
        let t =
            f_mul_mesa(f_mul_mesa(f_mul_mesa(30.0, alfa0_m1), alfa0_m1), alfa0);
        let d_alfa_dln_t = f_mul_mesa(f_mul_mesa(alfa0, t), d_alfa0_dln_t);

        let beta = f_add_mesa(alfa_term, 1.0);
        let d_beta_dln_t = -d_alfa_dln_t;

        let log_kap1 = log10(kap1);
        let log_kap2 = log10(kap2);

        // `+0x1d93..0x1e0e`: `alfa*logKap1 + beta*logKap2` (`#1148`);
        // `dlnkap1_dlnRho*alfa + dlnkap2_dlnRho*beta` with the partials in
        // the destination; `alfa*dlnkap1_dlnT + beta*dlnkap2_dlnT`, then
        // `+ (logKap1*d_alfa_dlnT)*ln10`, then `+ (d_beta_dlnT*logKap2)*ln10`.
        let log_kap =
            f_add_mesa(f_mul_mesa(alfa, log_kap1), f_mul_mesa(beta, log_kap2));
        let dlnkap_dr = f_add_mesa(
            f_mul_mesa(dlnkap1_dr, alfa),
            f_mul_mesa(dlnkap2_dr, beta),
        );
        let dlnkap_dt = f_add_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(alfa, dlnkap1_dt),
                    f_mul_mesa(beta, dlnkap2_dt),
                ),
                f_mul_mesa(f_mul_mesa(log_kap1, d_alfa_dln_t), LN10),
            ),
            f_mul_mesa(f_mul_mesa(d_beta_dln_t, log_kap2), LN10),
        );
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
            // `kap_eval.o`, `get_kap_hight_results+0x4da..0x504`:
            // `fC*Zbase` (`fC` in the destination), `XC - .`, `maxsd`.
            dxc = f_max_mesa(f_sub_mesa(xc, f_mul_mesa(fc, zbase)), 0.0);
            dxo = f_max_mesa(f_sub_mesa(xo, f_mul_mesa(fo, zbase)), 0.0);

            let frac_x = if x >= cfg.kap_type2_full_off_x {
                0.0
            } else if x <= cfg.kap_type2_full_on_x {
                1.0
            } else {
                // `+0x531..0x53d`.
                f_div_mesa(
                    f_sub_mesa(cfg.kap_type2_full_off_x, x),
                    f_sub_mesa(
                        cfg.kap_type2_full_off_x,
                        cfg.kap_type2_full_on_x,
                    ),
                )
            };

            // `kap/private/kap_eval.f90:577-588`: compute `frac_dZ` before
            // multiplying by `frac_X`.
            let dz = f_sub_mesa(z, zbase);
            let frac_dz = if dz <= cfg.kap_type2_full_off_dz {
                0.0
            } else if dz >= cfg.kap_type2_full_on_dz {
                1.0
            } else {
                // `+0x57f..0x58b`.
                f_div_mesa(
                    f_sub_mesa(cfg.kap_type2_full_off_dz, dz),
                    f_sub_mesa(
                        cfg.kap_type2_full_off_dz,
                        cfg.kap_type2_full_on_dz,
                    ),
                )
            };
            // `max_frac_Type2 = 1` is folded: `frac_X * frac_dZ` with
            // `frac_X` in the destination (`+0x58f`, `+0x924`).
            frac_t2 = f_mul_mesa(f_mul_mesa(frac_t2, frac_x), frac_dz);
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
    // `+0x619`: `1d0 - frac_Type2`.
    let beta = f_sub_mesa(1.0, alfa);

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
    // `+0x7b8..0x7da`: `kap_alfa*alfa` (`kap_alfa` in the destination) plus
    // `beta*kap_beta`; `+0x830..0x85c`: the partials of `rho` in the
    // destination of their products, the products in the destination for
    // `T`, numerators in the destination of `divsd` (`#165`).
    let a_k = f_mul_mesa(kap_alfa, alfa);
    let b_k = f_mul_mesa(beta, kap_beta);
    let kap = f_add_mesa(a_k, b_k);
    if kap < 1.0e-30 {
        return Ok((frac_type2, 1.0e-30, 0.0, 0.0));
    }
    let dlnkap_dln_rho = f_div_mesa(
        f_add_mesa(
            f_mul_mesa(dlnkap_alfa_dr, a_k),
            f_mul_mesa(dlnkap_beta_dr, b_k),
        ),
        kap,
    );
    let dlnkap_dln_t = f_div_mesa(
        f_add_mesa(
            f_mul_mesa(a_k, dlnkap_alfa_dt),
            f_mul_mesa(b_k, dlnkap_beta_dt),
        ),
        kap,
    );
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
            let fc = f_div_mesa(xc, f_mul_mesa(KAP_CN_ZC, zbase));
            let fn_val = f_div_mesa(xn, f_mul_mesa(KAP_CN_ZN, zbase));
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
