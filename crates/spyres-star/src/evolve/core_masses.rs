// SPDX-License-Identifier: GPL-3.0-or-later
//! Evolutionary phase classification, core/ejecta/remnant/shock diagnostics, and
//! core-infall checks (`star/private/star_utils.f90:1328-1485, 1918-1966,
//! 2910-2969`).

use spyres_chem::NuclideCatalog;
use spyres_const::{LN10, M_SUN};
use spyres_turb::MixingType;

use super::termination::species_col_index;
use crate::controls::StarError;
use crate::io::report::{center_avg_x_slot, center_value, StepReportContext};
use crate::state::core_boundaries::{compute_core_masses, CoreMasses};
use crate::state::model::StarModel;

/// Evolutionary phase integer codes (`star_data/public/star_data_def.inc:26-40`).
pub const PHASE_RELAX: i32 = -1;
/// Initial/unclassified starting phase (`phase_starting = 1`).
pub const PHASE_STARTING: i32 = 1;
/// Pre-main-sequence contraction (`phase_PreMS = 2`).
pub const PHASE_PREMS: i32 = 2;
/// Zero-age main sequence (`phase_ZAMS = 3`).
pub const PHASE_ZAMS: i32 = 3;
/// Intermediate-age main sequence (`phase_IAMS = 4`).
pub const PHASE_IAMS: i32 = 4;
/// Terminal-age main sequence (`phase_TAMS = 5`).
pub const PHASE_TAMS: i32 = 5;
/// Helium burning (`phase_He_Burn = 6`).
pub const PHASE_HE_BURN: i32 = 6;
/// Zero-age core helium burning (`phase_ZACHeB = 7`).
pub const PHASE_ZACHEB: i32 = 7;
/// Terminal-age core helium burning (`phase_TACHeB = 8`).
pub const PHASE_TACHEB: i32 = 8;
/// Thermally pulsing AGB (`phase_TP_AGB = 9`).
pub const PHASE_TP_AGB: i32 = 9;
/// Carbon burning (`phase_C_Burn = 10`).
pub const PHASE_C_BURN: i32 = 10;
/// Neon burning (`phase_Ne_Burn = 11`).
pub const PHASE_NE_BURN: i32 = 11;
/// Oxygen burning (`phase_O_Burn = 12`).
pub const PHASE_O_BURN: i32 = 12;
/// Silicon burning (`phase_Si_Burn = 13`).
pub const PHASE_SI_BURN: i32 = 13;
/// White-dwarf cooling sequence (`phase_WDCS = 14`).
pub const PHASE_WDCS: i32 = 14;

/// 0-based indices into `eps_nuc_categories` / `L_by_category` matching
/// `chem/public/chem_def.f90:414-435` and `spyres_chem::CATEGORY_NAME`.
const CAT_3ALF: usize = 2;
const CAT_BURN_NE: usize = 6;
const CAT_BURN_SI: usize = 9;
const CAT_CC: usize = 16;
const CAT_CO: usize = 17;
const CAT_OO: usize = 18;

/// Computes `(he_core_mass, co_core_mass, one_core_mass)` in solar masses
/// ($M_\odot$) via [`compute_core_masses`] (`report.f90:1029-1259`).
#[must_use]
pub fn compute_core_masses_msun(model: &StarModel) -> (f64, f64, f64) {
    let cores = compute_core_masses(model);
    (cores.he_core_mass, cores.co_core_mass, cores.one_core_mass)
}

// `find0` (`num/public/num_lib.f90:517-534`).
use spyres_num::search::find0;

/// Evaluates unbound ejecta mass in grams matching `get_ejecta_mass` in
/// `star/private/star_utils.f90:1924-1966`: the mass outside the first cell,
/// counting from the surface, where `v/vesc` falls below 1, with the
/// crossing located by `find0` inside the previous cell.
///
/// # Panics
/// When the interpolated `dm` is negative, where upstream stops with
/// `mesa_error` (`star_utils.f90:1952-1957`).
#[must_use]
pub fn get_ejecta_mass(model: &StarModel) -> f64 {
    if !(model.controls.u_flag || model.controls.v_flag) {
        return 0.0;
    }
    let mut v_div_vesc_prev = 0.0_f64;
    for k in 0..model.nz {
        let v = if model.controls.u_flag {
            // `u_face` cannot be used here; the approximate value is the
            // cell average (`star_utils.f90:1936-1942`).
            if k == 0 {
                model.u[0]
            } else {
                0.5 * (model.u[k - 1] + model.u[k])
            }
        } else {
            model.v[k]
        };
        let vesc = (2.0 * model.cgrav[k] * model.m[k] / model.r[k]).sqrt();
        let v_div_vesc = v / vesc;
        if v_div_vesc < 1.0 {
            if k == 0 {
                return 0.0;
            }
            let dm = find0(
                0.0,
                v_div_vesc_prev - 1.0,
                model.dm[k - 1],
                v_div_vesc - 1.0,
            );
            assert!(
                dm >= 0.0 || dm.is_nan(),
                "mesa_error: get_ejecta_mass dm = {dm} at k = {} \
                 (star/private/star_utils.f90:1957)",
                k + 1
            );
            return if k == 1 {
                dm
            } else {
                model.dm[..(k - 1)].iter().sum::<f64>() + dm
            };
        }
        v_div_vesc_prev = v_div_vesc;
    }
    0.0
}

/// Evaluates bound remnant mass in grams (`m(1) - get_ejecta_mass(s)`) matching
/// `get_remnant_mass` in `star/private/star_utils.f90:1918-1921`.
#[must_use]
pub fn get_remnant_mass(model: &StarModel) -> f64 {
    model.m[0] - get_ejecta_mass(model)
}

/// Evaluates shock mass coordinate in $M_\odot$ matching `get_shock_info` and
/// `get_shock_location_info` in `star/private/star_utils.f90:1328-1485`.
#[must_use]
pub fn get_shock_mass_msun(model: &StarModel) -> f64 {
    let nz = model.nz;
    if nz < 3 || !(model.controls.u_flag || model.controls.v_flag) {
        return 0.0;
    }
    let v = if model.controls.u_flag {
        &model.u
    } else {
        &model.v
    };
    if v.len() < nz || model.csound.len() < nz {
        return 0.0;
    }
    let mut shock_radius = -1.0_f64;
    let mut k_shock = 0_usize;
    let mut v_div_cs_00 = if model.csound[0] == 0.0 {
        0.0
    } else {
        v[0] / model.csound[0]
    };
    for k in 1..(nz - 1) {
        let v_div_cs_m1 = v_div_cs_00;
        v_div_cs_00 = if model.csound[k] == 0.0 {
            0.0
        } else {
            v[k] / model.csound[k]
        };
        let v_div_cs_max =
            spyres_autodiff::f_max_mesa(v_div_cs_00, v_div_cs_m1);
        let v_div_cs_min =
            spyres_autodiff::f_min_mesa(v_div_cs_00, v_div_cs_m1);
        if v_div_cs_max >= 1.0
            && v_div_cs_min < 1.0
            && v[k + 1] > model.csound[k + 1]
        {
            shock_radius = find0(
                model.r[k],
                v_div_cs_00 - 1.0,
                model.r[k - 1],
                v_div_cs_m1 - 1.0,
            );
            k_shock = k - 1;
            break;
        }
        if v_div_cs_min <= -1.0
            && v_div_cs_max > -1.0
            && v[k + 1] < -model.csound[k + 1]
        {
            shock_radius = find0(
                model.r[k],
                v_div_cs_00 + 1.0,
                model.r[k - 1],
                v_div_cs_m1 + 1.0,
            );
            k_shock = k - 1;
            break;
        }
    }
    if shock_radius <= 0.0
        || shock_radius < model.r_center
        || shock_radius > model.r[0]
    {
        return 0.0;
    }
    if k_shock + 1 < nz {
        let denom = model.r[k_shock + 1] - model.r[k_shock];
        if denom == 0.0 {
            return model.m[k_shock] / M_SUN;
        }
        let alfa = (shock_radius - model.r[k_shock]) / denom;
        let beta = 1.0 - alfa;
        (alfa * model.m[k_shock + 1] + beta * model.m[k_shock]) / M_SUN
    } else {
        model.m[k_shock] / M_SUN
    }
}

/// Evaluates `s% min_gamma1` matching `set_min_gamma1` in
/// `star/private/report.f90:35-51`.
#[must_use]
pub fn eval_min_gamma1(model: &StarModel) -> f64 {
    let nz = model.nz;
    let o = &model.controls.output;
    let mut min_g1 = 1.0e99_f64;
    for k in (0..nz).rev() {
        if model.q[k] > o.gamma1_limit_max_q {
            break;
        }
        let vesc = if model.r[k] > 0.0 {
            spyres_autodiff::f_max_mesa(
                2.0 * model.cgrav[k] * model.m[k] / model.r[k],
                0.0,
            )
            .sqrt()
        } else {
            0.0
        };
        if model.controls.u_flag {
            if model.u[k] > vesc * o.gamma1_limit_max_v_div_vesc {
                break;
            }
        } else if model.controls.v_flag
            && model.v[k] > vesc * o.gamma1_limit_max_v_div_vesc
        {
            break;
        }
        if model.gamma1[k] < min_g1 {
            min_g1 = model.gamma1[k];
        }
    }
    min_g1
}

/// Evaluates `(fe_core_infall, non_fe_core_infall, non_fe_core_rebound)` in
/// $\mathrm{cm\,s^{-1}}$ matching `star/private/report.f90:378-441`.
#[must_use]
pub fn eval_core_infall_and_rebound_cms(
    model: &StarModel,
    cores: &CoreMasses,
) -> (f64, f64, f64) {
    let nz = model.nz;
    let has_vel = model.controls.u_flag || model.controls.v_flag;
    if !has_vel || nz < 2 {
        return (0.0, 0.0, 0.0);
    }
    let vel = if model.controls.u_flag {
        &model.u
    } else {
        &model.v
    };
    if vel.len() < nz {
        return (0.0, 0.0, 0.0);
    }
    let ts = &model.controls.ts_stop;
    let k_min = (0..nz)
        .min_by(|&a, &b| vel[a].total_cmp(&vel[b]))
        .unwrap_or(0);

    let mut fe_infall = 0.0_f64;
    if cores.fe_core_mass > 0.0 {
        let mut mass_sum = 0.0_f64;
        let mut k = nz - 1;
        while k > 0 {
            if model.m[k] > M_SUN * cores.fe_core_mass {
                break;
            }
            if -vel[k] > fe_infall {
                mass_sum += model.dm[k];
            }
            k -= 1;
        }
        let k_fe = k;
        if mass_sum > ts.fe_core_infall_mass * M_SUN {
            if model.controls.output.report_max_infall_inside_fe_core {
                // Reproduces `report.f90:412` (`s% v(k_fe:nz)` even when `u_flag`).
                let min_v = if model.controls.v_flag && model.v.len() >= nz {
                    super::timestep::minval_mesa(&model.v[k_fe..nz])
                } else {
                    0.0
                };
                fe_infall = -min_v;
            } else {
                fe_infall = -vel[k_min];
            }
        }
    }

    let mut non_fe_infall = 0.0_f64;
    let mut non_fe_rebound = 0.0_f64;
    if cores.he_core_mass > 0.0 {
        let mut mass_sum = 0.0_f64;
        for k in 0..nz {
            if model.m[k] > M_SUN * cores.he_core_mass {
                continue;
            }
            if model.m[k] < M_SUN * cores.fe_core_mass {
                break;
            }
            if -vel[k] > non_fe_infall {
                mass_sum += model.dm[k];
            }
        }
        if mass_sum > ts.non_fe_core_infall_mass * M_SUN
            && model.m[k_min] <= cores.he_core_mass * M_SUN
        {
            non_fe_infall = -vel[k_min];
        }
        // `report.f90:436`: `maxval(velocity(s% he_core_k : s% fe_core_k))`.
        // In Fortran, an empty slice (`he_core_k > fe_core_k` or `fe_core_k == 0`)
        // evaluates to `-huge(1d0)`. `he_core_mass > 0` implies
        // `he_core_k >= 1` (`set_core_info` through `get_info_at_q`,
        // `:1253-1257`), so a missing Fe core (`fe_core_k = 0`) is an empty
        // slice.
        if cores.fe_core_k.is_none() {
            non_fe_rebound = -f64::MAX;
        } else if let (Some(k_he), Some(k_fe)) =
            (cores.he_core_k, cores.fe_core_k)
        {
            let k_lo = k_he.min(nz - 1);
            let k_hi = k_fe.min(nz - 1);
            if k_lo <= k_hi {
                non_fe_rebound =
                    super::timestep::maxval_mesa(&vel[k_lo..=k_hi]);
            } else {
                non_fe_rebound = -f64::MAX;
            }
        } else {
            non_fe_rebound = -f64::MAX;
        }
    }

    (fe_infall, non_fe_infall, non_fe_rebound)
}

/// Checks whether any convective region qualifies as a He-burning convective
/// region (`burn_he_conv_region` in `star/private/mix_info.f90:702-736`).
fn has_burn_he_conv_region(model: &StarModel) -> bool {
    let nz = model.nz;
    if nz == 0 || model.mixing_type.len() < nz {
        return false;
    }
    let mw = &model.controls.mix_wind;
    let mut k = 0_usize;
    while k < nz {
        if model.mixing_type[k] != MixingType::ConvectiveMixing {
            k += 1;
            continue;
        }
        let k_top = k;
        while k + 1 < nz
            && model.mixing_type[k + 1] == MixingType::ConvectiveMixing
        {
            k += 1;
        }
        let k_bot = k;
        let kk_end = (k_bot + 1).min(nz - 1);
        let mut max_log_t = -1.0e99_f64;
        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        for kk in k_top..=kk_end {
            let log_t = model.ln_t[kk] / LN10;
            if log_t > max_log_t {
                max_log_t = log_t;
            }
            let x_k = model.xh_mass.get(kk).copied().unwrap_or(0.0);
            let y_k = model.yhe_mass.get(kk).copied().unwrap_or(0.0);
            if x_k > max_x {
                max_x = x_k;
            }
            if y_k > max_y {
                max_y = y_k;
            }
        }
        let is_burn_z = max_log_t > mw.burn_z_mix_region_logt
            && max_y < mw.max_y_for_burn_z_mix_region;
        if !is_burn_z
            && max_log_t > mw.burn_he_mix_region_logt
            && max_x < mw.max_x_for_burn_he_mix_region
        {
            return true;
        }
        k += 1;
    }
    false
}

pub(crate) fn eval_phase_of_evolution_checked(
    model: &StarModel,
    ctx: &StepReportContext,
    doing_first_model_of_run: bool,
) -> Result<i32, StarError> {
    if model.nz == 0 || doing_first_model_of_run {
        return Ok(PHASE_STARTING);
    }
    let catalog = NuclideCatalog::builtin_ref();
    let center_h1 = match species_col_index(model, catalog, "h1") {
        Some(j) => center_avg_x_slot(model, Some(j))?,
        None => 1.0e99,
    };
    let center_he4 = match species_col_index(model, catalog, "he4") {
        Some(j) => center_avg_x_slot(model, Some(j))?,
        None => 1.0e99,
    };

    let log_center_t = center_value(model, &model.ln_t)? / LN10;
    Ok(if model.aux.doing_relax {
        PHASE_RELAX
    } else if ctx.phot.logg > 6.0 {
        PHASE_WDCS
    } else if ctx.cat_lum_lsun[CAT_BURN_SI] > 1.0e2 {
        PHASE_SI_BURN
    } else if (ctx.cat_lum_lsun[CAT_OO] + ctx.cat_lum_lsun[CAT_CO]) > 1.0e2
        && center_he4 < 1.0e-4
    {
        PHASE_O_BURN
    } else if ctx.cat_lum_lsun[CAT_BURN_NE] > 1.0e2 && center_he4 < 1.0e-4 {
        PHASE_NE_BURN
    } else if ctx.cat_lum_lsun[CAT_CC] > 1.0e2 && center_he4 < 1.0e-4 {
        PHASE_C_BURN
    } else if center_he4 < 1.0e-4
        && (ctx.cores.he_core_mass - ctx.cores.co_core_mass) <= 0.1
        && has_burn_he_conv_region(model)
    {
        PHASE_TP_AGB
    } else if center_he4 <= 1.0e-4 {
        PHASE_TACHEB
    } else if ctx.center_eps_burn[CAT_3ALF] > 1.0e2 {
        PHASE_ZACHEB
    } else if ctx.cat_lum_lsun[CAT_3ALF] > 1.0e2 {
        PHASE_HE_BURN
    } else if center_h1 <= 1.0e-6 {
        PHASE_TAMS
    } else if center_h1 <= 0.3 {
        PHASE_IAMS
    } else if ctx.powers.power_nuc_burn
        >= ctx.phot.l_lsun * model.controls.lnuc_div_l_zams_limit
    {
        PHASE_ZAMS
    } else if log_center_t > 5.0 {
        PHASE_PREMS
    } else {
        PHASE_STARTING
    })
}

/// Evaluates `phase_of_evolution` matching `set_phase_of_evolution` in
/// `star/private/star_utils.f90:2910-2969`.
#[must_use]
pub fn eval_phase_of_evolution(
    model: &StarModel,
    ctx: &StepReportContext,
    doing_first_model_of_run: bool,
) -> i32 {
    eval_phase_of_evolution_checked(model, ctx, doing_first_model_of_run)
        .expect("eval_phase_of_evolution: invalid model array lengths")
}

/// Evaluates and stores `model.aux.step_hist.phase_of_evolution` matching
/// `set_phase_of_evolution` in `star/private/star_utils.f90:2910-2969`,
/// propagating `StepReportContext::compute_checked` errors.
///
/// # Errors
/// Returns [`StarError`] when [`StepReportContext::compute_checked`] rejects
/// an unmeasured `RSP` `burn_zone_mass` read (`#169`, `#991`) or when
/// model array lengths are invalid.
pub fn set_phase_of_evolution_checked(
    model: &mut StarModel,
    doing_first_model_of_run: bool,
) -> Result<i32, StarError> {
    let ctx = StepReportContext::compute_checked(model)?;
    let phase =
        eval_phase_of_evolution_checked(model, &ctx, doing_first_model_of_run)?;
    model.aux.step_hist.phase_of_evolution = phase;
    Ok(phase)
}

/// Evaluates and stores `model.aux.step_hist.phase_of_evolution` matching
/// `set_phase_of_evolution` in `star/private/star_utils.f90:2910-2969`.
pub fn set_phase_of_evolution(
    model: &mut StarModel,
    doing_first_model_of_run: bool,
) -> i32 {
    set_phase_of_evolution_checked(model, doing_first_model_of_run)
        .expect("set_phase_of_evolution: invalid model state")
}
