// SPDX-License-Identifier: GPL-3.0-or-later
//! Tabulated stellar and white dwarf atmosphere evaluation (`table_atm.f90` and `atm_table.f90`).
//!
//! Unpacks `crates/spyres-atm/data/atm_tables.bin` (`FATM0001`), fits the 2D
//! not-a-knot bicubic splines in $(\log g, T_{\mathrm{eff}})$ and 1D Steffen
//! spline for $\log_{10} E_2(x)$, and implements `get_table_values`,
//! `eval_table`, `get_table_alfa_beta`, and `get_table_base`.

use crate::types::{
    AtmError, AtmEvalOutput, ATM_TABLE_DB_WD_TAU_25, ATM_TABLE_PHOTOSPHERE,
    ATM_TABLE_TAU_1, ATM_TABLE_TAU_10, ATM_TABLE_TAU_100, ATM_TABLE_TAU_1M1,
    ATM_TABLE_WD_TAU_25,
};
use crate::utils::radiation_pressure;
use spyres_autodiff::f_min_mesa;
use spyres_const::LN10;
use spyres_interp1d::{interp_pm, interp_value};
use spyres_interp2d::interp_evbicub_prevalidated_db;
use spyres_math::safe_log10;
use spyres_utils::is_bad;
use std::path::Path;

/// Grevesse & Noels (1993) solar metallicity (`GN93_zsol = 0.0179` in `chem_def.f90`).
pub const GN93_ZSOL: f64 = 0.0179;

/// Single atmosphere table set (`Atm_Info` in `atm_def.f90`).
#[derive(Debug, Clone)]
pub struct AtmTableInfo {
    /// Table identifier (`ATM_TABLE_*`).
    pub id: i32,
    /// Number of metallicity slices $n_Z$.
    pub nz: usize,
    /// Number of effective temperature grid points $n_T$.
    pub nt: usize,
    /// Number of surface gravity grid points $n_g$.
    pub ng: usize,
    /// Whether this table includes tabulated $T(\log g, T_{\mathrm{eff}})$ (`false` for `ATM_TABLE_PHOTOSPHERE`).
    pub has_temp: bool,
    /// Uniform grid flag along $\log g$.
    pub iling: bool,
    /// Uniform grid flag along $T_{\mathrm{eff}}$.
    pub ilint: bool,
    /// Metallicity grid $\log_{10}(Z / Z_{\odot,\mathrm{GN93}})$ of length `nz`.
    pub log_z: Vec<f64>,
    /// $[\alpha/\mathrm{Fe}]$ enhancement of length `nz`.
    pub alpha_fe: Vec<f64>,
    /// Effective temperature grid $T_{\mathrm{eff}}$ ($\mathrm{K}$) of length `nt`.
    pub teff_array: Vec<f64>,
    /// Surface gravity grid $\log_{10}(g / \mathrm{cm\,s^{-2}})$ of length `ng`.
    pub logg_array: Vec<f64>,
    /// Maximum valid $T_{\mathrm{eff}}$ ($\mathrm{K}$) at each $\log g$ index of length `ng`.
    pub teff_bound: Vec<f64>,
    /// Precomputed 2D bicubic spline coefficients `[f, f_xx, f_yy, f_xxyy]` for $P_{\mathrm{gas}}$ per $Z$ slice.
    pub pgas_splines: Vec<Vec<[f64; 4]>>,
    /// Precomputed 2D bicubic spline coefficients for $T$ per $Z$ slice (empty when `has_temp == false`).
    pub temp_splines: Vec<Vec<[f64; 4]>>,
}

/// Embedded atmosphere tables and $E_2(x)$ Steffen spline coefficients.
pub struct AtmTables {
    /// 571 $x$ nodes for $E_2(x)$ (`[0.0, 30.0]`).
    pub e2_x: Vec<f64>,
    /// Fitted 1D Steffen cubic spline coefficients for $\log_{10} E_2(x)$.
    pub e2_f: Vec<[f64; 4]>,
    /// Seven atmosphere table sets (`ATM_TABLE_PHOTOSPHERE`, `TAU_100`, `TAU_10`, `TAU_1`, `TAU_1M1`, `WD_TAU_25`, `DB_WD_TAU_25`).
    pub sets: Vec<AtmTableInfo>,
}

impl AtmTables {
    /// Returns a reference to the lazily initialized built-in atmosphere tables.
    #[must_use]
    pub fn builtin() -> &'static Self {
        crate::table_parse::builtin_atm_tables()
    }

    /// Loads all 7 atmosphere tables directly from an upstream MESA
    /// `atm_data` ASCII directory (`table_atm_init`, `load_table_summary`, and
    /// `load_atm_table` in `atm/private/table_atm.f90`) together with
    /// [`create_e2_interpolant`](crate::utils::create_e2_interpolant).
    ///
    /// # Errors
    /// Returns [`AtmError`] if any summary or `.tbl` file is missing or invalid.
    pub fn from_data_dir(
        atm_data_dir: &Path,
        use_cache: bool,
    ) -> Result<Self, AtmError> {
        crate::table_parse::load_atm_tables_from_data_dir(
            atm_data_dir,
            use_cache,
        )
    }

    /// Finds the [`AtmTableInfo`] for `id`.
    ///
    /// # Errors
    /// Returns [`AtmError::UnknownId`] if `id` is not one of the 7 `ATM_TABLE_*` IDs.
    pub fn get_info(&self, id: i32) -> Result<&AtmTableInfo, AtmError> {
        self.sets
            .iter()
            .find(|s| s.id == id)
            .ok_or(AtmError::UnknownId {
                context: "AtmTables::get_info",
                id,
            })
    }
}

/// Interpolates `(Pgas, dPgas_dTeff, dPgas_dlogg, T, dT_dTeff, dT_dlogg)` in
/// $(Z, \log g, T_{\mathrm{eff}})$ (`get_table_values` in `table_atm.f90`).
///
/// # Errors
/// Returns [`AtmError`] if `id` is unknown or spline interpolation fails.
pub fn get_table_values(
    id: i32,
    new_z: f64,
    new_logg_in: f64,
    new_teff_in: f64,
) -> Result<(f64, f64, f64, f64, f64, f64), AtmError> {
    let ai = AtmTables::builtin().get_info(id)?;
    get_table_values_from(ai, new_z, new_logg_in, new_teff_in)
}

/// Interpolates `(Pgas, dPgas_dTeff, dPgas_dlogg, T, dT_dTeff, dT_dlogg)` from
/// an explicit [`AtmTableInfo`] (`get_table_values` in `table_atm.f90`).
///
/// # Errors
/// Returns [`AtmError`] if spline interpolation fails.
pub fn get_table_values_from(
    ai: &AtmTableInfo,
    new_z: f64,
    new_logg_in: f64,
    new_teff_in: f64,
) -> Result<(f64, f64, f64, f64, f64, f64), AtmError> {
    let nz = ai.nz;
    let nt = ai.nt;
    let ng = ai.ng;

    let mut new_log_z = safe_log10(new_z / GN93_ZSOL);
    if new_log_z < ai.log_z[0] {
        new_log_z = ai.log_z[0];
    } else if new_log_z > ai.log_z[nz - 1] {
        new_log_z = ai.log_z[nz - 1];
    }

    let (new_teff, clip_teff) = if new_teff_in < ai.teff_array[0] {
        (ai.teff_array[0], true)
    } else if new_teff_in > ai.teff_array[nt - 1] {
        (ai.teff_array[nt - 1], true)
    } else {
        (new_teff_in, false)
    };

    let (new_logg, clip_logg) = if new_logg_in < ai.logg_array[0] {
        (ai.logg_array[0], true)
    } else if new_logg_in > ai.logg_array[ng - 1] {
        (ai.logg_array[ng - 1], true)
    } else {
        (new_logg_in, false)
    };

    let z_index = if new_log_z <= ai.log_z[0] {
        1
    } else if new_log_z >= ai.log_z[nz - 1] {
        nz
    } else {
        let mut idx = nz;
        for j in 1..nz {
            if ai.log_z[j - 1] <= new_log_z {
                idx = j;
            }
        }
        idx
    };

    // `atm/private/table_atm.f90:320-326`: unconditionally form the up-to-4-slice
    // Z window (`num_zs == 1` only when `nz == 1`, e.g. `WD_tau_25` / `DB_WD_tau_25`).
    let mut zlo = z_index.saturating_sub(1).max(1);
    let mut zhi = (z_index + 2).min(nz);
    if zhi - zlo != 3 {
        zlo = zlo.saturating_sub(1).max(1);
    }
    if zhi - zlo != 3 {
        zhi = (zhi + 1).min(nz);
    }
    let num_zs = zhi - zlo + 1;

    let do_interp =
        |splines: &[Vec<[f64; 4]>]| -> Result<(f64, f64, f64), AtmError> {
            let mut vals = [0.0_f64; 4];
            let mut d_dlogg = [0.0_f64; 4];
            let mut d_dteff = [0.0_f64; 4];

            for (k, iz) in ((zlo - 1)..zhi).enumerate() {
                let ev = interp_evbicub_prevalidated_db(
                    new_logg,
                    new_teff,
                    &ai.logg_array,
                    &ai.teff_array,
                    ai.iling,
                    ai.ilint,
                    &splines[iz],
                )
                .map_err(|e| AtmError::CallbackError {
                    context: "get_table_values::interp_evbicub_db",
                    detail: e.to_string(),
                })?;
                vals[k] = ev.f;
                d_dlogg[k] = ev.df_dx;
                d_dteff[k] = ev.df_dy;
            }

            if num_zs == 1 {
                Ok((vals[0], d_dlogg[0], d_dteff[0]))
            } else {
                let z_sub = &ai.log_z[(zlo - 1)..zhi];
                let interp_z = |ys: &[f64]| -> Result<f64, AtmError> {
                    let f = interp_pm(z_sub, ys).map_err(|e| {
                        AtmError::CallbackError {
                            context: "get_table_values::interp_pm",
                            detail: e.to_string(),
                        }
                    })?;
                    interp_value(z_sub, &f, new_log_z).map_err(|e| {
                        AtmError::CallbackError {
                            context: "get_table_values::interp_value",
                            detail: e.to_string(),
                        }
                    })
                };
                Ok((
                    interp_z(&vals[..num_zs])?,
                    interp_z(&d_dlogg[..num_zs])?,
                    interp_z(&d_dteff[..num_zs])?,
                ))
            }
        };

    let (new_pgas, mut dpgas_dlogg, mut dpgas_dteff) =
        do_interp(&ai.pgas_splines)?;
    if clip_logg {
        dpgas_dlogg = 0.0;
    }
    if clip_teff {
        dpgas_dteff = 0.0;
    }

    if ai.id == ATM_TABLE_PHOTOSPHERE {
        let new_t = new_teff;
        let dt_dteff = if clip_teff { 0.0 } else { 1.0 };
        let dt_dlogg = 0.0;
        return Ok((
            new_pgas,
            dpgas_dteff,
            dpgas_dlogg,
            new_t,
            dt_dteff,
            dt_dlogg,
        ));
    }

    let (new_t, mut dt_dlogg, mut dt_dteff) = do_interp(&ai.temp_splines)?;
    if clip_logg {
        dt_dlogg = 0.0;
    }
    if clip_teff {
        dt_dteff = 0.0;
    }

    if is_bad(new_pgas) || is_bad(new_t) {
        return Err(AtmError::CallbackError {
            context: "get_table_values",
            detail: "NaN or infinite Pgas or T from table interpolation"
                .to_string(),
        });
    }

    Ok((
        new_pgas,
        dpgas_dteff,
        dpgas_dlogg,
        new_t,
        dt_dteff,
        dt_dlogg,
    ))
}

/// Evaluates surface $(\ln T, \ln P)$ and partial derivatives from a tabulated
/// model atmosphere (`eval_table` in `atm_table.f90`).
///
/// # Errors
/// Returns [`AtmError`] if $L, R, M \le 0$ or table interpolation fails.
#[allow(clippy::too_many_arguments)]
pub fn eval_table(
    l: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    id: i32,
    z: f64,
    skip_partials: bool,
    teff: f64,
) -> Result<AtmEvalOutput, AtmError> {
    if l <= 0.0 || r <= 0.0 || m <= 0.0 {
        return Err(AtmError::InvalidArgument {
            context: "eval_table",
            detail: format!("require L, R, M > 0, got L={l}, R={r}, M={m}"),
        });
    }
    let g = cgrav * m / (r * r);
    let logg = spyres_math::log10(g);

    let (pgas, dpgas_dteff, dpgas_dlogg, t, dt_dteff, dt_dlogg) =
        get_table_values(id, z, logg, teff)?;

    let ln_t = spyres_math::log(t);
    let prad = radiation_pressure(t);
    let p = pgas + prad;
    let ln_p = spyres_math::log(p);

    if skip_partials {
        if is_bad(ln_p) || is_bad(ln_t) {
            return Err(AtmError::CallbackError {
                context: "eval_table",
                detail: "non-finite lnP or lnT".to_string(),
            });
        }
        return Ok(AtmEvalOutput {
            ln_t,
            dln_t_dl: 0.0,
            dln_t_dln_r: 0.0,
            dln_t_dln_m: 0.0,
            dln_t_dln_kap: 0.0,
            ln_p,
            dln_p_dl: 0.0,
            dln_p_dln_r: 0.0,
            dln_p_dln_m: 0.0,
            dln_p_dln_kap: 0.0,
            kap: 0.0,
        });
    }

    let dln_teff_dln_r = -0.5;
    let dln_teff_dl = 0.25 / l;
    let dteff_dln_r = teff * dln_teff_dln_r;

    let dlogg_dln_r = -2.0 / LN10;
    let dlogg_dln_m = 1.0 / LN10;

    let dpgas_dln_r = dpgas_dlogg * dlogg_dln_r + dpgas_dteff * dteff_dln_r;
    let dpgas_dln_m = dpgas_dlogg * dlogg_dln_m;
    let dpgas_dln_teff = dpgas_dteff * teff;

    let dprad_dln_teff = 4.0 * prad * dt_dteff * teff / t;

    let dln_p_dl = (dpgas_dln_teff + dprad_dln_teff) * dln_teff_dl / p;
    let dln_p_dln_r = (dpgas_dln_r + dprad_dln_teff * dln_teff_dln_r) / p;
    let dln_p_dln_m = dpgas_dln_m / p;

    let dt_dln_teff = dt_dteff * teff;
    let dt_dln_r = dt_dlogg * dlogg_dln_r + dt_dln_teff * dln_teff_dln_r;
    let dt_dln_m = dt_dlogg * dlogg_dln_m;

    let dln_t_dl = dt_dln_teff * dln_teff_dl / t;
    let dln_t_dln_r = dt_dln_r / t;
    let dln_t_dln_m = dt_dln_m / t;

    if is_bad(ln_p) || is_bad(ln_t) {
        return Err(AtmError::CallbackError {
            context: "eval_table",
            detail: "non-finite lnP or lnT".to_string(),
        });
    }

    Ok(AtmEvalOutput {
        ln_t,
        dln_t_dl,
        dln_t_dln_r,
        dln_t_dln_m,
        dln_t_dln_kap: 0.0,
        ln_p,
        dln_p_dl,
        dln_p_dln_r,
        dln_p_dln_m,
        dln_p_dln_kap: 0.0,
        kap: 0.0,
    })
}

/// Evaluates blending weights $(\alpha, \beta)$ between grey ($1, 0$) and table ($0, 1$)
/// atmospheres near table boundaries (`get_table_alfa_beta` in `atm_table.f90`).
///
/// # Errors
/// Returns [`AtmError`] if $L, R, M \le 0$ or `id` is unknown.
pub fn get_table_alfa_beta(
    l: f64,
    teff: f64,
    r: f64,
    m: f64,
    cgrav: f64,
    id: i32,
) -> Result<(f64, f64), AtmError> {
    if l <= 0.0 || r <= 0.0 || m <= 0.0 {
        return Err(AtmError::InvalidArgument {
            context: "get_table_alfa_beta",
            detail: format!("require L, R, M > 0, got L={l}, R={r}, M={m}"),
        });
    }
    let g = cgrav * m / (r * r);
    let log_teff = spyres_math::log10(teff);
    let logg = spyres_math::log10(g);
    let ai = AtmTables::builtin().get_info(id)?;

    let ng = ai.ng;
    let logg_max = ai.logg_array[ng - 1];
    let logg_min = ai.logg_array[0];

    let logg_index = if logg <= logg_min {
        1
    } else if logg >= logg_max {
        ng
    } else {
        let mut idx = ng;
        for j in 1..ng {
            if ai.logg_array[j - 1] <= logg {
                idx = j;
            }
        }
        idx
    };

    let teff_max = ai.teff_bound[logg_index - 1];
    let teff_min = ai.teff_array[0];
    let log_teff_max = spyres_math::log10(teff_max);
    let log_teff_min = spyres_math::log10(teff_min);

    let logg1 = logg_max;
    let logg2 = logg_max - 0.01;
    let logg3 = logg_min + 0.5;
    let logg4 = logg_min;
    let log_teff1 = log_teff_max;
    let log_teff2 = log_teff_max - 0.01;
    let log_teff3 = log_teff_min;

    // `atm/private/atm_table.f90:345-400`: `log_teff3 == log_teff4 == log_teff_min`
    // and non-finite `log_teff` falls through the `else` branch to `pure_grey` (`1.0`).
    // `atm_table.o:0x3c8` uses `minsd %xmm1(=1.0), %xmm0(=sqrt)` -> `f_min_mesa(sqrt, 1.0)`.
    let alfa = if logg < logg4 || logg > logg1 || log_teff > log_teff1 {
        1.0
    } else if log_teff > log_teff2 {
        let c_dy = (log_teff - log_teff2) / (log_teff1 - log_teff2);
        if logg > logg2 {
            let c_dx = (logg - logg2) / (logg1 - logg2);
            f_min_mesa((c_dx * c_dx + c_dy * c_dy).sqrt(), 1.0)
        } else if logg > logg3 {
            c_dy
        } else {
            let c_dx = (logg - logg3) / (logg4 - logg3);
            f_min_mesa((c_dx * c_dx + c_dy * c_dy).sqrt(), 1.0)
        }
    } else if log_teff >= log_teff3 {
        if logg > logg2 {
            (logg - logg2) / (logg1 - logg2)
        } else if logg > logg3 {
            0.0
        } else {
            (logg - logg3) / (logg4 - logg3)
        }
    } else {
        1.0
    };

    Ok((alfa, 1.0 - alfa))
}

/// Returns the base optical depth $\tau_{\mathrm{base}}$ of atmosphere table `id` (`get_table_base` in `atm_table.f90`).
///
/// # Errors
/// Returns [`AtmError::UnknownId`] if `id` is not one of the 7 `ATM_TABLE_*` IDs.
pub fn get_table_base(id: i32) -> Result<f64, AtmError> {
    match id {
        ATM_TABLE_PHOTOSPHERE => Ok(2.0 / 3.0),
        ATM_TABLE_TAU_100 => Ok(100.0),
        ATM_TABLE_TAU_10 => Ok(10.0),
        ATM_TABLE_TAU_1 => Ok(1.0),
        ATM_TABLE_TAU_1M1 => Ok(0.1),
        ATM_TABLE_WD_TAU_25 => Ok(25.1188),
        ATM_TABLE_DB_WD_TAU_25 => Ok(25.0),
        _ => Err(AtmError::UnknownId {
            context: "get_table_base",
            id,
        }),
    }
}
