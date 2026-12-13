// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream `do_check_limits` (`star/private/do_one_utils.f90:565-1465`) and
//! `check_termination_limits` compatibility wrappers.

use spyres_chem::NuclideCatalog;
use spyres_const::{AMU, CLIGHT, KERG, LN10, M_SUN, R_SUN, SECDAY};

use super::core_masses::{
    eval_min_gamma1, eval_phase_of_evolution_checked, get_ejecta_mass,
    get_remnant_mass, get_shock_mass_msun, PHASE_C_BURN, PHASE_HE_BURN,
    PHASE_IAMS, PHASE_NE_BURN, PHASE_O_BURN, PHASE_PREMS, PHASE_SI_BURN,
    PHASE_TACHEB, PHASE_TAMS, PHASE_TP_AGB, PHASE_WDCS, PHASE_ZACHEB,
    PHASE_ZAMS,
};
use crate::controls::StarError;
use crate::io::history_cols_legacy::HistoryRow;
use crate::io::report::{
    center_avg_x_slot, center_value, csound_face_at,
    eval_astero_report_scalars, eval_upstream_omega_crit, iso_slot_for_chem_id,
    safe_log10, surface_avg_x_slot, StepReportContext,
};
use crate::state::model::StarModel;

/// Outcome returned by [`do_check_limits`] (`star_data_def.inc:17-23`).
#[derive(Debug, Clone, PartialEq)]
pub enum LimitCheckOutcome {
    /// Continue evolution normally (`keep_going`).
    KeepGoing,
    /// Repeat the current step from start-of-step state with reduced `dt_new`
    /// to land closer to a stopping target (`redo`, `when_to_stop_rtol`/`atol`).
    Redo {
        /// Halved timestep in seconds (`0.5 * s% dt`).
        dt_new: f64,
        /// Human-readable description of the target that triggered `redo`.
        reason: String,
    },
    /// Repeat the current step through the retry cascade (`retry`, e.g.
    /// `retry_for_v_above_clight`).
    Retry {
        /// Human-readable description of the retry trigger.
        reason: String,
    },
    /// Terminate evolution cleanly with upstream MESA `termination_code_str`.
    Terminate {
        /// Canonical MESA `termination_code_str` (`star_private_def.f90:85-210`).
        code: String,
        /// Human-readable description of the stopping condition.
        reason: String,
    },
}

pub(super) fn species_col_index(
    model: &StarModel,
    catalog: &NuclideCatalog,
    iso_name: &str,
) -> Option<usize> {
    let trimmed = iso_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let cid = catalog.get_nuclide_index(trimmed)?;
    iso_slot_for_chem_id(model, cid)
}

fn get_species_mass_msun(
    model: &StarModel,
    catalog: &NuclideCatalog,
    iso_name: &str,
) -> f64 {
    let Some(j) = species_col_index(model, catalog, iso_name) else {
        return -1.0;
    };
    let mut iso_mass_g = 0.0_f64;
    for k in 0..model.nz {
        iso_mass_g += model.dm[k] * model.cell_xa(k)[j];
    }
    iso_mass_g / M_SUN
}

/// Quiet NaN that gfortran's inline `maxval` returns when every element is
/// NaN (`.LC96 = 0x7FF8000000000000` loaded at `do_one_utils.o`
/// `do_check_limits+0x3120`).
const MAXVAL_ALL_NAN: u64 = 0x7FF8_0000_0000_0000;

/// gfortran inline `maxval(f(1:n))` as compiled in `do_check_limits`
/// (`star/private/do_one_utils.f90:610,613`; `do_one_utils.o`
/// `do_check_limits+0x328f-0x331f`): the first element `>= -inf` seeds the
/// accumulator, later elements fold through `maxsd %acc,%elem`
/// (`f_max_mesa(elem, acc)`), and an all-NaN array returns quiet NaN.
pub(crate) fn maxval_do_one_utils(n: usize, f: impl Fn(usize) -> f64) -> f64 {
    let mut k = 0;
    while k < n {
        let x = f(k);
        k += 1;
        if x >= f64::NEG_INFINITY {
            let mut acc = x;
            while k < n {
                acc = spyres_autodiff::f_max_mesa(f(k), acc);
                k += 1;
            }
            return acc;
        }
    }
    f64::from_bits(MAXVAL_ALL_NAN)
}

/// gfortran inline `maxloc(f(1:n), dim=1)` as compiled in `do_check_limits`
/// (`star/private/do_one_utils.f90:623,626,673`; `do_one_utils.o`
/// `do_check_limits+0x3410-0x3462, 0x37b0-0x37fe`): the first element
/// `>= -inf` seeds the search, a later element replaces it only when strictly
/// greater (`comisd; cmova`), and an all-NaN array of positive size returns
/// position 1 (`+0x61b0`). Returns a 0-based index.
pub(crate) fn maxloc_do_one_utils(n: usize, f: impl Fn(usize) -> f64) -> usize {
    let mut k = 0;
    while k < n {
        let x = f(k);
        if x >= f64::NEG_INFINITY {
            let mut pos = k;
            let mut best = x;
            for j in (k + 1)..n {
                let y = f(j);
                if y > best {
                    pos = j;
                }
                best = spyres_autodiff::f_max_mesa(y, best);
            }
            return pos;
        }
        k += 1;
    }
    0
}

/// `compare_to_target` (`star/private/do_one_utils.f90:1427-1447`). On
/// `redo` upstream halves `s% dt` in place (`:1437`), so `dt` carries the
/// halved value into any later call in the same `do_check_limits`.
#[inline]
fn compare_to_target(
    model: &StarModel,
    dt: &mut f64,
    desc: &str,
    value: f64,
    target_value: f64,
    code: &str,
) -> LimitCheckOutcome {
    let ts = &model.controls.ts_stop;
    let denom = ts.when_to_stop_atol
        + ts.when_to_stop_rtol
            * spyres_autodiff::f_max_mesa(value.abs(), target_value.abs());
    let err = (value - target_value).abs() / denom;
    if err > 1.0 {
        *dt *= 0.5;
        LimitCheckOutcome::Redo {
            dt_new: *dt,
            reason: format!(
                "redo with smaller timestep to get closer to stopping target {desc} (value={value:.6e}, target={target_value:.6e})"
            ),
        }
    } else {
        LimitCheckOutcome::Terminate {
            code: code.to_owned(),
            reason: desc.to_owned(),
        }
    }
}

/// Which average an abundance-limit loop compares
/// (`star/private/do_one_utils.f90:1269-1422`).
#[derive(Clone, Copy)]
enum XaRegion {
    /// `center_avg_x(s, i)`.
    Central,
    /// `surface_avg_x(s, i)`.
    Surface,
    /// `dot_product(s% dq(1:nz), s% xa(i,1:nz))`.
    Average,
}

/// One `xa_*_limit` loop of `do_check_limits`.
struct XaLimitBlock<'a> {
    species: &'a [String],
    limits: &'a [f64],
    is_upper: bool,
    region: XaRegion,
    code: &'static str,
}

/// One abundance-limit loop (`star/private/do_one_utils.f90:1269-1422`).
/// The control arrays hold `num_xa_*_limits` entries upstream, with a limit
/// of 0 and a blank species name past those the inlist sets; both make the
/// loop `cycle`, so stopping at the shorter stored vector is equivalent.
fn check_xa_limits_block(
    model: &StarModel,
    catalog: &NuclideCatalog,
    block: &XaLimitBlock<'_>,
    dt: &mut f64,
) -> Result<Option<LimitCheckOutcome>, StarError> {
    let n = block.species.len().min(block.limits.len());
    for j in 0..n {
        let lim = block.limits[j];
        if lim <= 0.0 {
            continue;
        }
        if block.is_upper && lim >= 1.0 {
            continue;
        }
        let name = block.species[j].trim();
        if name.is_empty() {
            continue;
        }
        // `cid <= 0`: upstream writes a message and returns `terminate`
        // without setting a termination code.
        let Some(cid) = catalog.get_nuclide_index(name) else {
            return Ok(Some(LimitCheckOutcome::Terminate {
                code: String::new(),
                reason: format!("invalid species '{name}' for {}", block.code),
            }));
        };
        let Some(i) = iso_slot_for_chem_id(model, cid) else {
            continue;
        };
        let (avg_x, region) = match block.region {
            XaRegion::Central => {
                (center_avg_x_slot(model, Some(i))?, "central")
            }
            XaRegion::Surface => {
                (surface_avg_x_slot(model, Some(i)), "surface")
            }
            XaRegion::Average => {
                // gfortran `dot_product`: a 0-seeded left-to-right sum.
                let mut sum = 0.0_f64;
                for k in 0..model.nz {
                    sum += model.dq[k] * model.cell_xa(k)[i];
                }
                (sum, "average")
            }
        };
        let hit = if block.is_upper {
            avg_x > lim
        } else {
            avg_x < lim
        };
        if hit {
            let desc = if block.is_upper {
                format!("have risen above {region} upper limit for {name}")
            } else {
                format!("have dropped below {region} lower limit for {name}")
            };
            return Ok(Some(compare_to_target(
                model, dt, &desc, avg_x, lim, block.code,
            )));
        }
    }
    Ok(None)
}

fn eval_check_limits_core(
    model: &StarModel,
    ctx: &StepReportContext,
    phase: i32,
) -> Result<(LimitCheckOutcome, f64), StarError> {
    let c = &model.controls;
    let ts = &c.ts_stop;
    let nz = model.nz;
    let catalog = NuclideCatalog::builtin_ref();
    // `s% dt`, halved in place by each `compare_to_target` redo
    // (`star/private/do_one_utils.f90:1437`).
    let mut dt = model.dt;

    // `star/private/do_one_utils.f90:591-599`.
    let (max_period_number, period_number, grekm_avg_abs) = if c.rsp_flag {
        (
            c.rsp_max_num_periods,
            model.aux.rsp.num_periods as isize,
            model.aux.rsp.grekm_avg_abs,
        )
    } else {
        (0_isize, -1_isize, 1.0e99)
    };

    // `star/private/do_one_utils.f90:604-605`.
    let species_mass_for_min_limit = get_species_mass_msun(
        model,
        catalog,
        &c.star_species_mass_min_limit_iso,
    );
    let species_mass_for_max_limit = get_species_mass_msun(
        model,
        catalog,
        &c.star_species_mass_max_limit_iso,
    );

    // `star/private/do_one_utils.f90:607-617`.
    let csound_surf = csound_face_at(model, 0);
    let (v_surf, v_div_csound_max) = if c.u_flag {
        (
            model.u[0],
            maxval_do_one_utils(nz, |k| (model.u[k] / model.csound[k]).abs()),
        )
    } else if c.v_flag {
        (
            model.v[0],
            maxval_do_one_utils(nz, |k| {
                (model.v[k] / csound_face_at(model, k)).abs()
            }),
        )
    } else {
        (0.0, 0.0)
    };

    // `star/private/do_one_utils.f90:619-620`.
    let remnant_mass = get_remnant_mass(model) / M_SUN;
    let ejecta_mass = get_ejecta_mass(model) / M_SUN;

    // `star/private/do_one_utils.f90:622-631`: `max_abs_vel = u(maxloc(abs(u)))`.
    let max_abs_vel = if c.u_flag {
        model.u[maxloc_do_one_utils(nz, |k| model.u[k].abs())]
    } else if c.v_flag {
        model.v[maxloc_do_one_utils(nz, |k| model.v[k].abs())]
    } else {
        0.0
    };

    // `star/private/do_one_utils.f90:634-644`.
    let (v_surf_div_v_kh, v_surf_div_v_esc) = if ctx.phot.r_rsun > 0.0 {
        // Reproduces `star/private/do_one_utils.f90:635` verbatim (`#265` under `#169`):
        // mixed units `abs(v_surf) [cm/s] * kh_timescale [yr] / photosphere_r [Rsun]`.
        let v_kh = v_surf.abs() * ctx.kh_timescale_yr / ctx.phot.r_rsun;
        let v_esc = if model.cgrav[0] <= 0.0 {
            0.0
        } else {
            v_surf
                / (2.0 * model.cgrav[0] * model.m[0]
                    / (ctx.phot.r_rsun * R_SUN))
                    .sqrt()
        };
        (v_kh, v_esc)
    } else {
        (0.0, 0.0)
    };

    // `star/private/do_one_utils.f90:646-649`.
    let log_surface_gravity = safe_log10(model.grav[0]);
    let log_surface_temperature = model.ln_t[0] / LN10;
    let log_surface_density = model.lnd[0] / LN10;
    let log_surface_pressure = model.ln_peos[0] / LN10;
    // `s%` report scalars read by the cascade, evaluated as `do_report`
    // sets them: `log_surface_radius = log10(r(1)/Rsun)`
    // (`star/private/report.f90:170-171`) and `log_surface_luminosity =
    // log10(max(1d-99, L(1)/Lsun))` (`star/private/star_utils.f90:1119`).
    let log_surface_radius = spyres_math::log10(model.r[0] / R_SUN);
    let log_surface_luminosity = safe_log10(model.surface_l_lsun());

    // `star/private/do_one_utils.f90:651`.
    let center_gamma = center_value(model, &model.gam)?;
    // `star/private/report.f90:177`, read by `do_one_utils.f90:822`.
    let center_degeneracy = model.aux.center_degeneracy.ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "do_check_limits: `center_degeneracy` is unset; no do_report \
             has populated s% center_degeneracy \
             (star/private/report.f90:177, do_one_utils.f90:822)",
        ))
    })?;
    let center_ye = center_value(model, &model.ye)?;
    let log_center_temperature = center_value(model, &model.ln_t)? / LN10;
    let log_center_density = center_value(model, &model.lnd)? / LN10;
    let center_entropy = ctx.center_entropy(model)?;
    let max_lns = super::timestep::maxval_mesa(&model.ln_s[..nz]);
    let max_entropy = spyres_math::exp(max_lns) * AMU / KERG;
    let log_max_temperature =
        super::timestep::maxval_mesa(&model.ln_t[..nz]) / LN10;

    // `star/private/report.f90:259, 263`: `center_avg_x(s, net_iso(i))`,
    // which is 0 for a species not in the net (`star_utils.f90:3637-3640`).
    let center_h1 =
        center_avg_x_slot(model, species_col_index(model, catalog, "h1"))?;
    let center_he4 =
        center_avg_x_slot(model, species_col_index(model, catalog, "he4"))?;

    // `star/private/do_one_utils.f90:653-656`.
    let power_nuc_burn = ctx.powers.power_nuc_burn;
    let power_h_burn = ctx.powers.power_h_burn;
    let power_he_burn = ctx.powers.power_he_burn;
    let power_z_burn = ctx.powers.power_z_burn;
    // `star/private/do_one_utils.f90:657`.
    let log_teff = safe_log10(model.teff);
    // `star/private/do_one_utils.f90:658-670`: `Lnuc_div_L =
    // L_nuc_burn_total / L_phot`, and `L_nuc_burn_total = power_nuc_burn`
    // (`star/private/report.f90:112`). `delta_nu` is read only by the
    // `delta_nu_*_limit` checks (`:966-972`), so the acoustic radius is
    // evaluated only when one of them is enabled.
    let l_phot = ctx.phot.l_lsun;
    let (lnuc_div_l, delta_nu) = if l_phot > 0.0 {
        let o = &c.output;
        let delta_nu =
            if ts.delta_nu_lower_limit > 0.0 || ts.delta_nu_upper_limit > 0.0 {
                if o.get_delta_nu_from_scaled_solar {
                    o.delta_nu_sun
                        * (model.mstar / M_SUN).sqrt()
                        * spyres_math::pow3(model.teff / o.astero_teff_sun)
                        / spyres_math::pow(l_phot, 0.75)
                } else {
                    let (photosphere_acoustic_r, _, _, _) =
                        eval_astero_report_scalars(model, &ctx.phot);
                    1.0e6 / (2.0 * photosphere_acoustic_r)
                }
            } else {
                0.0
            };
        (power_nuc_burn / l_phot, delta_nu)
    } else {
        (0.0, 0.0)
    };
    // `s% delta_Pg` (`star/private/report.f90:357-363`).
    let delta_pg =
        if ts.delta_pg_lower_limit > 0.0 || ts.delta_pg_upper_limit > 0.0 {
            eval_astero_report_scalars(model, &ctx.phot).3
        } else {
            0.0
        };

    // `star/private/do_one_utils.f90:672-677`.
    let peak_burn_vconv_div_cs = if c.dxdt_nuc_factor > 0.0 {
        let k = maxloc_do_one_utils(nz, |k| model.eps_nuc[k]);
        model.conv_vel[k] / model.csound[k]
    } else {
        0.0
    };

    // `star/private/do_one_utils.f90:679-684`.
    let star_mass = model.mstar / M_SUN;
    let envelope_fraction_left = if c.initial_mass > ctx.cores.he_core_mass {
        (star_mass - ctx.cores.he_core_mass)
            / (c.initial_mass - ctx.cores.he_core_mass)
    } else {
        1.0
    };

    // `max_logQ`/`min_logQ` (`star/private/do_one_utils.f90:686-694`) are
    // computed but never read.

    // `star/private/do_one_utils.f90:696-700`.
    let mut min_pgas_div_p = 1.0e99_f64;
    for k in (0..nz).rev() {
        if model.q[k] > ts.pgas_div_p_limit_max_q {
            break;
        }
        if model.pgas[k] / model.peos[k] < min_pgas_div_p {
            min_pgas_div_p = model.pgas[k] / model.peos[k];
        }
    }

    // `s% min_gamma1` (`set_min_gamma1`, `star/private/report.f90:35-51`).
    let min_gamma1 = eval_min_gamma1(model);

    // `star/private/do_one_utils.f90:702-711`.
    let mut max_omega_div_omega_crit = 0.0_f64;
    if c.rotation_flag && ts.omega_div_omega_crit_limit > 0.0 {
        for k in 0..nz {
            let omega_div_omega_crit =
                model.omega[k].abs() / eval_upstream_omega_crit(model, k);
            if omega_div_omega_crit > max_omega_div_omega_crit {
                max_omega_div_omega_crit = omega_div_omega_crit;
            }
        }
    }

    // `s% fe_core_infall`, `s% non_fe_core_infall`, `s% non_fe_core_rebound`
    // as `do_report` stored them (`star/private/report.f90:376-436`).
    let (fe_core_infall, non_fe_core_infall, non_fe_core_rebound) =
        model.aux.step_hist.core_infall_rebound_cms;

    // `star/private/do_one_utils.f90:713-724`.
    if ts.max_abs_rel_run_e_err > 0.0
        && (model.aux.cumulative_energy_error / model.aux.total_energy).abs()
            > ts.max_abs_rel_run_e_err
        && !model.aux.doing_relax
    {
        return Ok((
            LimitCheckOutcome::Terminate {
                code: String::from("exceeded max abs rel_run_E_err"),
                reason: String::from(
                    "abs rel_run_E_err exceeds max_abs_rel_run_E_err",
                ),
            },
            dt,
        ));
    }

    // `star/private/do_one_utils.f90:726-736`: signed `max_abs_vel > clight`;
    // without `retry_for_v_above_clight` upstream only writes a warning.
    if max_abs_vel > CLIGHT && ts.retry_for_v_above_clight {
        return Ok((
            LimitCheckOutcome::Retry {
                reason: format!(
                    "maximum velocity ({max_abs_vel:.3e} cm/s) exceeds speed of light"
                ),
            },
            dt,
        ));
    }

    // Reproduces `star/private/do_one_utils.f90:738-745` verbatim (`#264` under `#169`):
    // upstream aborts via `mesa_error` at `0.75 * peak_burn_vconv_div_cs_limit`
    // before the clean `>= limit` stop at line 790 can be reached.
    if peak_burn_vconv_div_cs > 0.75 * ts.peak_burn_vconv_div_cs_limit {
        return Err(StarError::InvalidInput(format!(
            "peak_burn_vconv_div_cs ({peak_burn_vconv_div_cs:.6e}) > 0.75 * peak_burn_vconv_div_cs_limit ({:.6e}) (`do_one_utils.f90:738-745`, #264)",
            ts.peak_burn_vconv_div_cs_limit
        )));
    }

    // `s% time` in seconds (`star/private/do_one_utils.f90:773-779`).
    let time_sec = model.time_sec;

    // Controls stored as `Option` hold MESA's `controls.defaults` value when
    // unset (`star/defaults/controls.defaults:1035-1891`), so every
    // comparison runs as upstream's does on the default.
    let eta_center_limit = ts.eta_center_limit.unwrap_or(1.0e99);
    let log_center_temp_lower_limit =
        c.log_center_temp_lower_limit.unwrap_or(-1.0e99);
    let log_center_density_lower_limit =
        c.log_center_density_lower_limit.unwrap_or(-1.0e99);
    let gamma_center_limit = c.gamma_center_limit.unwrap_or(1.0e99);
    let he_core_mass_limit = c.he_core_mass_limit.unwrap_or(1.0e99);
    let co_core_mass_limit = c.co_core_mass_limit.unwrap_or(1.0e99);
    let one_core_mass_limit = c.one_core_mass_limit.unwrap_or(1.0e99);
    let teff_lower_limit = c.teff_lower_limit.unwrap_or(-1.0e99);
    let teff_upper_limit = c.teff_upper_limit.unwrap_or(1.0e99);
    let log_teff_lower_limit = c.log_teff_lower_limit.unwrap_or(-1.0e99);
    let log_teff_upper_limit = c.log_teff_upper_limit.unwrap_or(1.0e99);
    let log_rsurf_upper_limit = c.log_rsurf_upper_limit.unwrap_or(1.0e99);
    let log_psurf_upper_limit = c.log_psurf_upper_limit.unwrap_or(1.0e99);
    let log_l_lower_limit = c.log_l_lower_limit.unwrap_or(-1.0e99);
    let log_l_upper_limit = c.log_l_upper_limit.unwrap_or(1.0e99);
    let log_g_lower_limit = c.log_g_lower_limit.unwrap_or(-1.0e99);
    let log_g_upper_limit = c.log_g_upper_limit.unwrap_or(1.0e99);
    let power_nuc_burn_upper_limit =
        c.power_nuc_burn_upper_limit.unwrap_or(1.0e99);
    let power_h_burn_upper_limit =
        ts.power_h_burn_upper_limit.unwrap_or(1.0e99);
    let power_he_burn_upper_limit =
        c.power_he_burn_upper_limit.unwrap_or(1.0e99);
    let power_z_burn_upper_limit =
        ts.power_z_burn_upper_limit.unwrap_or(1.0e99);
    let power_nuc_burn_lower_limit =
        c.power_nuc_burn_lower_limit.unwrap_or(-1.0e99);
    let power_h_burn_lower_limit =
        ts.power_h_burn_lower_limit.unwrap_or(-1.0e99);
    let power_he_burn_lower_limit =
        ts.power_he_burn_lower_limit.unwrap_or(-1.0e99);
    let power_z_burn_lower_limit =
        ts.power_z_burn_lower_limit.unwrap_or(-1.0e99);
    let center_r_lower_limit = c.center_r_lower_limit.unwrap_or(-1.0);
    let non_fe_core_infall_limit =
        ts.non_fe_core_infall_limit.unwrap_or(1.0e99);
    let v_surf_div_v_kh_upper_limit =
        c.v_surf_div_v_kh_upper_limit.unwrap_or(1.0e99);
    let v_surf_div_v_esc_limit = c.v_surf_div_v_esc_limit.unwrap_or(1.0e99);

    // --- Main `if / else if` stopping cascade (`do_one_utils.f90:769-1258`) ---
    let mut outcome = LimitCheckOutcome::KeepGoing;
    macro_rules! ctt {
        ($desc:expr, $value:expr, $target:expr, $code:expr) => {
            compare_to_target(model, &mut dt, $desc, $value, $target, $code)
        };
    }
    let terminate = |code: &str, reason: &str| LimitCheckOutcome::Terminate {
        code: code.to_owned(),
        reason: reason.to_owned(),
    };
    let he_core_mass = ctx.cores.he_core_mass;
    let co_core_mass = ctx.cores.co_core_mass;
    let photosphere_m = ctx.phot.m_msun;
    let photosphere_r = ctx.phot.r_rsun;
    let max_age_in_seconds = c.max_age_in_seconds.unwrap_or(-1.0);

    if model.star_age >= c.max_age && c.max_age > 0.0 {
        outcome =
            ctt!("star_age >= max_age", model.star_age, c.max_age, "max_age");
    } else if time_sec >= ts.max_age_in_days * SECDAY
        && ts.max_age_in_days > 0.0
    {
        outcome = ctt!(
            "time >= max_age_in_days",
            time_sec / SECDAY,
            ts.max_age_in_days,
            "max_age"
        );
    } else if time_sec >= max_age_in_seconds && max_age_in_seconds > 0.0 {
        outcome = ctt!(
            "time >= max_age_in_seconds",
            time_sec,
            max_age_in_seconds,
            "max_age"
        );
    } else if max_omega_div_omega_crit >= ts.omega_div_omega_crit_limit
        && ts.omega_div_omega_crit_limit > 0.0
    {
        outcome = terminate(
            "max_omega_div_omega_crit",
            "max_omega_div_omega_crit >= omega_div_omega_crit_limit",
        );
    } else if peak_burn_vconv_div_cs >= ts.peak_burn_vconv_div_cs_limit {
        outcome = terminate(
            "peak_burn_vconv_div_cs_limit",
            "peak_burn_vconv_div_cs >= peak_burn_vconv_div_cs_limit",
        );
    } else if c
        .max_model_number
        .is_some_and(|max_mod| model.model_number >= max_mod)
    {
        // `max_model_number < 0` (MESA's `-1` default) is stored as `None`.
        outcome =
            terminate("max_model_number", "model_number >= max_model_number");
    } else if period_number >= max_period_number && max_period_number >= 0 {
        outcome = terminate(
            "reached max number of periods",
            "period_number >= max_period_number",
        );
    } else if grekm_avg_abs < c.rsp.grekm_avg_abs_limit
        && c.rsp.grekm_avg_abs_limit >= 0.0
        && period_number >= 10
    {
        // `s% termination_code = 0` (`star/private/do_one_utils.f90:819`):
        // no termination code string.
        outcome = terminate("", "GREKM_avg_abs < RSP_GREKM_avg_abs_limit");
    } else if center_degeneracy >= eta_center_limit {
        outcome = ctt!(
            "center_degeneracy >= eta_center_limit",
            center_degeneracy,
            eta_center_limit,
            "eta_center_limit"
        );
    } else if log_center_temperature >= c.log_center_temp_upper_limit {
        outcome = ctt!(
            "log_center_temperature >= log_center_temp_upper_limit",
            log_center_temperature,
            c.log_center_temp_upper_limit,
            "log_center_temp_upper_limit"
        );
    } else if log_center_temperature <= log_center_temp_lower_limit {
        outcome = ctt!(
            "log_center_temperature <= log_center_temp_lower_limit",
            log_center_temperature,
            log_center_temp_lower_limit,
            "log_center_temp_lower_limit"
        );
    } else if max_entropy >= ts.max_entropy_upper_limit {
        outcome = ctt!(
            "max_entropy >= max_entropy_upper_limit",
            max_entropy,
            ts.max_entropy_upper_limit,
            "max_entropy_upper_limit"
        );
    } else if max_entropy <= ts.max_entropy_lower_limit {
        outcome = ctt!(
            "max_entropy <= max_entropy_lower_limit",
            max_entropy,
            ts.max_entropy_lower_limit,
            "max_entropy_lower_limit"
        );
    } else if center_entropy >= ts.center_entropy_upper_limit {
        outcome = ctt!(
            "center_entropy >= center_entropy_upper_limit",
            center_entropy,
            ts.center_entropy_upper_limit,
            "center_entropy_upper_limit"
        );
    } else if center_entropy <= ts.center_entropy_lower_limit {
        outcome = ctt!(
            "center_entropy <= center_entropy_lower_limit",
            center_entropy,
            ts.center_entropy_lower_limit,
            "center_entropy_lower_limit"
        );
    } else if log_center_density <= log_center_density_lower_limit {
        outcome = ctt!(
            "log_center_density <= log_center_density_lower_limit",
            log_center_density,
            log_center_density_lower_limit,
            "log_center_density_lower_limit"
        );
    } else if log_center_density >= c.log_center_density_upper_limit {
        outcome = ctt!(
            "log_center_density >= log_center_density_upper_limit",
            log_center_density,
            c.log_center_density_upper_limit,
            "log_center_density_upper_limit"
        );
    } else if center_gamma > gamma_center_limit {
        outcome = ctt!(
            "center_gamma > gamma_center_limit",
            center_gamma,
            gamma_center_limit,
            "gamma_center_limit"
        );
    } else if log_max_temperature >= c.log_max_temp_upper_limit {
        outcome = ctt!(
            "log_max_temperature >= log_max_temp_upper_limit",
            log_max_temperature,
            c.log_max_temp_upper_limit,
            "log_max_temp_upper_limit"
        );
    } else if log_max_temperature <= ts.log_max_temp_lower_limit {
        outcome = ctt!(
            "log_max_temperature <= log_max_temp_lower_limit",
            log_max_temperature,
            ts.log_max_temp_lower_limit,
            "log_max_temp_lower_limit"
        );
    } else if center_he4 < ts.hb_limit && center_h1 < 1.0e-4 {
        outcome =
            ctt!("center he4 < HB_limit", center_he4, ts.hb_limit, "HB_limit");
    } else if c.star_mass_min_limit > 0.0 && star_mass <= c.star_mass_min_limit
    {
        outcome = ctt!(
            "star_mass <= star_mass_min_limit",
            star_mass,
            c.star_mass_min_limit,
            "star_mass_min_limit"
        );
    } else if c.star_mass_max_limit > 0.0 && star_mass >= c.star_mass_max_limit
    {
        outcome = ctt!(
            "star_mass >= star_mass_max_limit",
            star_mass,
            c.star_mass_max_limit,
            "star_mass_max_limit"
        );
    } else if c.remnant_mass_min_limit > 0.0
        && remnant_mass <= c.remnant_mass_min_limit
    {
        outcome = ctt!(
            "remnant_mass <= remnant_mass_min_limit",
            remnant_mass,
            c.remnant_mass_min_limit,
            "remnant_mass_min_limit"
        );
    } else if ts.ejecta_mass_max_limit > 0.0
        && ejecta_mass >= ts.ejecta_mass_max_limit
    {
        outcome = ctt!(
            "ejecta_mass >= ejecta_mass_max_limit",
            ejecta_mass,
            ts.ejecta_mass_max_limit,
            "ejecta_mass_max_limit"
        );
    } else if species_mass_for_min_limit >= 0.0
        && species_mass_for_min_limit <= c.star_species_mass_min_limit
    {
        outcome = ctt!(
            &format!(
                "{} total mass <= star_species_mass_min_limit",
                c.star_species_mass_min_limit_iso.trim_end()
            ),
            species_mass_for_min_limit,
            c.star_species_mass_min_limit,
            "star_species_mass_min_limit"
        );
    } else if species_mass_for_max_limit >= c.star_species_mass_max_limit {
        // `star/private/do_one_utils.f90:899` has no `>= 0` test on the
        // species mass (unlike the minimum limit at `:893`).
        outcome = ctt!(
            &format!(
                "{} total mass >= star_species_mass_max_limit",
                c.star_species_mass_max_limit_iso.trim_end()
            ),
            species_mass_for_max_limit,
            c.star_species_mass_max_limit,
            "star_species_mass_max_limit"
        );
    } else if ts.xmstar_min_limit > 0.0 && model.xmstar <= ts.xmstar_min_limit {
        outcome = ctt!(
            "xmstar <= xmstar_min_limit",
            model.xmstar,
            ts.xmstar_min_limit,
            "xmstar_min_limit"
        );
    } else if ts.xmstar_max_limit > 0.0 && model.xmstar >= ts.xmstar_max_limit {
        outcome = ctt!(
            "xmstar >= xmstar_max_limit",
            model.xmstar,
            ts.xmstar_max_limit,
            "xmstar_max_limit"
        );
    } else if star_mass - he_core_mass < c.envelope_mass_limit {
        outcome = ctt!(
            "envelope mass < envelope_mass_limit",
            star_mass - he_core_mass,
            c.envelope_mass_limit,
            "envelope_mass_limit"
        );
    } else if envelope_fraction_left < ts.envelope_fraction_left_limit {
        outcome = ctt!(
            "envelope_fraction_left < limit",
            envelope_fraction_left,
            ts.envelope_fraction_left_limit,
            "envelope_fraction_left_limit"
        );
    } else if he_core_mass >= he_core_mass_limit {
        outcome = ctt!(
            "he_core_mass >= he_core_mass_limit",
            he_core_mass,
            he_core_mass_limit,
            "he_core_mass_limit"
        );
    } else if co_core_mass >= co_core_mass_limit {
        outcome = ctt!(
            "co_core_mass >= co_core_mass_limit",
            co_core_mass,
            co_core_mass_limit,
            "co_core_mass_limit"
        );
    } else if ctx.cores.one_core_mass >= one_core_mass_limit {
        outcome = ctt!(
            "one_core_mass >= one_core_mass_limit",
            ctx.cores.one_core_mass,
            one_core_mass_limit,
            "one_core_mass_limit"
        );
    } else if ctx.cores.fe_core_mass >= ts.fe_core_mass_limit {
        outcome = ctt!(
            "fe_core_mass >= fe_core_mass_limit",
            ctx.cores.fe_core_mass,
            ts.fe_core_mass_limit,
            "fe_core_mass_limit"
        );
    } else if ctx.cores.neutron_rich_core_mass
        >= ts.neutron_rich_core_mass_limit
    {
        outcome = ctt!(
            "neutron_rich_core_mass >= neutron_rich_core_mass_limit",
            ctx.cores.neutron_rich_core_mass,
            ts.neutron_rich_core_mass_limit,
            "neutron_rich_core_mass_limit"
        );
    } else if he_core_mass >= co_core_mass
        && co_core_mass > 0.0
        && center_he4 < 1.0e-4
        && he_core_mass - co_core_mass < c.he_layer_mass_lower_limit
    {
        outcome = ctt!(
            "he layer mass < he_layer_mass_lower_limit",
            he_core_mass - co_core_mass,
            c.he_layer_mass_lower_limit,
            "he_layer_mass_lower_limit"
        );
    } else if (safe_log10(power_h_burn) - log_surface_luminosity).abs()
        <= ts.abs_diff_lg_lh_lg_ls_limit
        && ts.abs_diff_lg_lh_lg_ls_limit > 0.0
    {
        outcome = ctt!(
            "abs(lg_LH - lg_Ls) <= limit",
            (safe_log10(power_h_burn) - log_surface_luminosity).abs(),
            ts.abs_diff_lg_lh_lg_ls_limit,
            "abs_diff_lg_LH_lg_Ls_limit"
        );
    } else if model.teff <= teff_lower_limit {
        outcome = ctt!(
            "Teff <= Teff_lower_limit",
            model.teff,
            teff_lower_limit,
            "Teff_lower_limit"
        );
    } else if model.teff >= teff_upper_limit {
        outcome = ctt!(
            "Teff >= Teff_upper_limit",
            model.teff,
            teff_upper_limit,
            "Teff_upper_limit"
        );
    } else if delta_nu <= ts.delta_nu_lower_limit
        && ts.delta_nu_lower_limit > 0.0
    {
        outcome = ctt!(
            "delta_nu <= delta_nu_lower_limit",
            delta_nu,
            ts.delta_nu_lower_limit,
            "delta_nu_lower_limit"
        );
    } else if delta_nu >= ts.delta_nu_upper_limit
        && ts.delta_nu_upper_limit > 0.0
    {
        outcome = ctt!(
            "delta_nu >= delta_nu_upper_limit",
            delta_nu,
            ts.delta_nu_upper_limit,
            "delta_nu_upper_limit"
        );
    } else if delta_pg <= ts.delta_pg_lower_limit
        && ts.delta_pg_lower_limit > 0.0
    {
        outcome = ctt!(
            "delta_Pg <= delta_Pg_lower_limit",
            delta_pg,
            ts.delta_pg_lower_limit,
            "delta_Pg_lower_limit"
        );
    } else if delta_pg >= ts.delta_pg_upper_limit
        && ts.delta_pg_upper_limit > 0.0
    {
        outcome = ctt!(
            "delta_Pg >= delta_Pg_upper_limit",
            delta_pg,
            ts.delta_pg_upper_limit,
            "delta_Pg_upper_limit"
        );
    } else if photosphere_m - model.m_center / M_SUN
        <= ts.photosphere_m_sub_m_center_limit
    {
        outcome = ctt!(
            "photosphere_m - M_center/Msun <= photosphere_m_sub_M_center_limit",
            photosphere_m - model.m_center / M_SUN,
            ts.photosphere_m_sub_m_center_limit,
            "photosphere_m_sub_M_center_limit"
        );
    } else if photosphere_m <= ts.photosphere_m_lower_limit {
        outcome = ctt!(
            "photosphere_m <= photosphere_m_lower_limit",
            photosphere_m,
            ts.photosphere_m_lower_limit,
            "photosphere_m_lower_limit"
        );
    } else if photosphere_m >= ts.photosphere_m_upper_limit {
        outcome = ctt!(
            "photosphere_m >= photosphere_m_upper_limit",
            photosphere_m,
            ts.photosphere_m_upper_limit,
            "photosphere_m_upper_limit"
        );
    } else if photosphere_r <= ts.photosphere_r_lower_limit {
        outcome = ctt!(
            "photosphere_r <= photosphere_r_lower_limit",
            photosphere_r,
            ts.photosphere_r_lower_limit,
            "photosphere_r_lower_limit"
        );
    } else if photosphere_r >= ts.photosphere_r_upper_limit {
        outcome = ctt!(
            "photosphere_r >= photosphere_r_upper_limit",
            photosphere_r,
            ts.photosphere_r_upper_limit,
            "photosphere_r_upper_limit"
        );
    } else if log_teff <= log_teff_lower_limit {
        outcome = ctt!(
            "log_Teff <= log_Teff_lower_limit",
            log_teff,
            log_teff_lower_limit,
            "log_Teff_lower_limit"
        );
    } else if log_teff >= log_teff_upper_limit {
        outcome = ctt!(
            "log_Teff >= log_Teff_upper_limit",
            log_teff,
            log_teff_upper_limit,
            "log_Teff_upper_limit"
        );
    } else if log_surface_temperature <= ts.log_tsurf_lower_limit {
        outcome = ctt!(
            "log_surface_temperature <= log_Tsurf_lower_limit",
            log_surface_temperature,
            ts.log_tsurf_lower_limit,
            "log_Tsurf_lower_limit"
        );
    } else if log_surface_temperature >= ts.log_tsurf_upper_limit {
        outcome = ctt!(
            "log_surface_temperature >= log_Tsurf_upper_limit",
            log_surface_temperature,
            ts.log_tsurf_upper_limit,
            "log_Tsurf_upper_limit"
        );
    } else if log_surface_radius <= ts.log_rsurf_lower_limit {
        outcome = ctt!(
            "log_surface_radius <= log_Rsurf_lower_limit",
            log_surface_radius,
            ts.log_rsurf_lower_limit,
            "log_Rsurf_lower_limit"
        );
    } else if log_surface_radius >= log_rsurf_upper_limit {
        outcome = ctt!(
            "log_surface_radius >= log_Rsurf_upper_limit",
            log_surface_radius,
            log_rsurf_upper_limit,
            "log_Rsurf_upper_limit"
        );
    } else if log_surface_pressure <= ts.log_psurf_lower_limit {
        outcome = ctt!(
            "log_surface_pressure <= log_Psurf_lower_limit",
            log_surface_pressure,
            ts.log_psurf_lower_limit,
            "log_Psurf_lower_limit"
        );
    } else if log_surface_pressure >= log_psurf_upper_limit {
        outcome = ctt!(
            "log_surface_pressure >= log_Psurf_upper_limit",
            log_surface_pressure,
            log_psurf_upper_limit,
            "log_Psurf_upper_limit"
        );
    } else if log_surface_density <= ts.log_dsurf_lower_limit {
        outcome = ctt!(
            "log_surface_density <= log_Dsurf_lower_limit",
            log_surface_density,
            ts.log_dsurf_lower_limit,
            "log_Dsurf_lower_limit"
        );
    } else if log_surface_density >= ts.log_dsurf_upper_limit {
        outcome = ctt!(
            "log_surface_density >= log_Dsurf_upper_limit",
            log_surface_density,
            ts.log_dsurf_upper_limit,
            "log_Dsurf_upper_limit"
        );
    } else if log_surface_luminosity <= log_l_lower_limit {
        outcome = ctt!(
            "log_surface_luminosity <= log_L_lower_limit",
            log_surface_luminosity,
            log_l_lower_limit,
            "log_L_lower_limit"
        );
    } else if log_surface_luminosity >= log_l_upper_limit {
        outcome = ctt!(
            "log_surface_luminosity >= log_L_upper_limit",
            log_surface_luminosity,
            log_l_upper_limit,
            "log_L_upper_limit"
        );
    } else if log_surface_gravity <= log_g_lower_limit {
        outcome = ctt!(
            "log_surface_gravity <= log_g_lower_limit",
            log_surface_gravity,
            log_g_lower_limit,
            "log_g_lower_limit"
        );
    } else if log_surface_gravity >= log_g_upper_limit {
        outcome = ctt!(
            "log_surface_gravity >= log_g_upper_limit",
            log_surface_gravity,
            log_g_upper_limit,
            "log_g_upper_limit"
        );
    } else if power_nuc_burn >= power_nuc_burn_upper_limit {
        outcome = ctt!(
            "power_nuc_burn >= power_nuc_burn_upper_limit",
            power_nuc_burn,
            power_nuc_burn_upper_limit,
            "power_nuc_burn_upper_limit"
        );
    } else if power_h_burn >= power_h_burn_upper_limit {
        outcome = ctt!(
            "power_h_burn >= power_h_burn_upper_limit",
            power_h_burn,
            power_h_burn_upper_limit,
            "power_h_burn_upper_limit"
        );
    } else if power_he_burn >= power_he_burn_upper_limit {
        outcome = ctt!(
            "power_he_burn >= power_he_burn_upper_limit",
            power_he_burn,
            power_he_burn_upper_limit,
            "power_he_burn_upper_limit"
        );
    } else if power_z_burn >= power_z_burn_upper_limit {
        outcome = ctt!(
            "power_z_burn >= power_z_burn_upper_limit",
            power_z_burn,
            power_z_burn_upper_limit,
            "power_z_burn_upper_limit"
        );
    } else if power_nuc_burn < power_nuc_burn_lower_limit {
        outcome = ctt!(
            "power_nuc_burn < power_nuc_burn_lower_limit",
            power_nuc_burn,
            power_nuc_burn_lower_limit,
            "power_nuc_burn_lower_limit"
        );
    } else if power_h_burn < power_h_burn_lower_limit {
        outcome = ctt!(
            "power_h_burn < power_h_burn_lower_limit",
            power_h_burn,
            power_h_burn_lower_limit,
            "power_h_burn_lower_limit"
        );
    } else if power_he_burn < power_he_burn_lower_limit {
        outcome = ctt!(
            "power_he_burn < power_he_burn_lower_limit",
            power_he_burn,
            power_he_burn_lower_limit,
            "power_he_burn_lower_limit"
        );
    } else if power_z_burn < power_z_burn_lower_limit {
        outcome = ctt!(
            "power_z_burn < power_z_burn_lower_limit",
            power_z_burn,
            power_z_burn_lower_limit,
            "power_z_burn_lower_limit"
        );
    } else if center_ye < ts.center_ye_lower_limit {
        outcome = ctt!(
            "center_Ye < center_Ye_lower_limit",
            center_ye,
            ts.center_ye_lower_limit,
            "center_Ye_lower_limit"
        );
    } else if model.r_center < center_r_lower_limit {
        outcome = ctt!(
            "R_center < center_R_lower_limit",
            model.r_center,
            center_r_lower_limit,
            "center_R_lower_limit"
        );
    } else if fe_core_infall > c.fe_core_infall_limit {
        // `star/private/do_one_utils.f90:1101-1114`: terminate only when
        // `abs(error_in_energy_conservation/total_energy_end)` is below the
        // hard limit; otherwise upstream writes a message and keeps going.
        let sh = &model.aux.step_hist;
        if (sh.error_in_energy_conservation / sh.total_energy_end).abs()
            < ts.hard_limit_for_rel_error_in_energy_conservation
        {
            outcome = terminate(
                "fe_core_infall_limit",
                "fe_core_infall > fe_core_infall_limit",
            );
        }
    } else if non_fe_core_infall > non_fe_core_infall_limit {
        outcome = ctt!(
            "non_fe_core_infall > non_fe_core_infall_limit",
            non_fe_core_infall,
            non_fe_core_infall_limit,
            "non_fe_core_infall_limit"
        );
    } else if non_fe_core_rebound > ts.non_fe_core_rebound_limit {
        outcome = ctt!(
            "non_fe_core_rebound > non_fe_core_rebound_limit",
            non_fe_core_rebound,
            ts.non_fe_core_rebound_limit,
            "non_fe_core_rebound_limit"
        );
    } else if v_surf / csound_surf > ts.v_div_csound_surf_limit {
        outcome = ctt!(
            "v_surf/csound_surf > v_div_csound_surf_limit",
            v_surf / csound_surf,
            ts.v_div_csound_surf_limit,
            "v_div_csound_surf_limit"
        );
    } else if v_div_csound_max > ts.v_div_csound_max_limit {
        outcome = ctt!(
            "v_div_csound_max > v_div_csound_max_limit",
            v_div_csound_max,
            ts.v_div_csound_max_limit,
            "v_div_csound_max_limit"
        );
    } else if min_gamma1 < ts.gamma1_limit {
        outcome = ctt!(
            "min_gamma1 < gamma1_limit",
            min_gamma1,
            ts.gamma1_limit,
            "gamma1_limit"
        );
    } else if min_pgas_div_p < ts.pgas_div_p_limit {
        outcome = ctt!(
            "min_pgas_div_p < Pgas_div_P_limit",
            min_pgas_div_p,
            ts.pgas_div_p_limit,
            "Pgas_div_P_limit"
        );
    } else if lnuc_div_l <= ts.lnuc_div_l_lower_limit {
        outcome = ctt!(
            "Lnuc_div_L <= Lnuc_div_L_lower_limit",
            lnuc_div_l,
            ts.lnuc_div_l_lower_limit,
            "Lnuc_div_L_lower_limit"
        );
    } else if lnuc_div_l >= ts.lnuc_div_l_upper_limit {
        outcome = ctt!(
            "Lnuc_div_L >= Lnuc_div_L_upper_limit",
            lnuc_div_l,
            ts.lnuc_div_l_upper_limit,
            "Lnuc_div_L_upper_limit"
        );
    } else if v_surf_div_v_kh <= ts.v_surf_div_v_kh_lower_limit {
        outcome = ctt!(
            "v_surf_div_v_kh <= v_surf_div_v_kh_lower_limit",
            v_surf_div_v_kh,
            ts.v_surf_div_v_kh_lower_limit,
            "v_surf_div_v_kh_lower_limit"
        );
    } else if v_surf_div_v_kh >= v_surf_div_v_kh_upper_limit {
        outcome = ctt!(
            "v_surf_div_v_kh >= v_surf_div_v_kh_upper_limit",
            v_surf_div_v_kh,
            v_surf_div_v_kh_upper_limit,
            "v_surf_div_v_kh_upper_limit"
        );
    } else if v_surf_div_v_esc >= v_surf_div_v_esc_limit {
        outcome = ctt!(
            "v_surf_div_v_esc >= v_surf_div_v_esc_limit",
            v_surf_div_v_esc,
            v_surf_div_v_esc_limit,
            "v_surf_div_v_esc_limit"
        );
    } else if v_surf * 1.0e-5 >= ts.v_surf_kms_limit {
        outcome = ctt!(
            "v_surf_kms >= v_surf_kms_limit",
            v_surf * 1.0e-5,
            ts.v_surf_kms_limit,
            "v_surf_kms_limit"
        );
    } else if model.aux.step_hist.cumulative_extra_heating
        >= ts.stop_when_reach_this_cumulative_extra_heating
        && ts.stop_when_reach_this_cumulative_extra_heating > 0.0
    {
        outcome = ctt!(
            "cumulative_extra_heating >= limit",
            model.aux.step_hist.cumulative_extra_heating,
            ts.stop_when_reach_this_cumulative_extra_heating,
            "cumulative extra heating"
        );
    } else if c.stop_near_zams && lnuc_div_l >= c.lnuc_div_l_zams_limit {
        outcome = terminate(
            "Lnuc_div_L_zams_limit",
            "Lnuc_div_L >= Lnuc_div_L_zams_limit",
        );
    } else if let Some(phase_code) = match_stop_at_phase(model, phase) {
        outcome = terminate(
            phase_code,
            &format!("phase_of_evolution == {phase_code}"),
        );
    }

    // `star/private/do_one_utils.f90:1260-1265` runs after the cascade's
    // `end if`, so a hit replaces its outcome (and halves `s% dt` again
    // after a cascade redo).
    if c.u_flag || c.v_flag {
        let shock_mass = get_shock_mass_msun(model);
        if shock_mass >= ts.shock_mass_upper_limit
            && ts.shock_mass_upper_limit > 0.0
        {
            outcome = ctt!(
                "shock_mass >= shock_mass_upper_limit",
                shock_mass,
                ts.shock_mass_upper_limit,
                "shock_mass_upper_limit"
            );
        }
    }

    if outcome != LimitCheckOutcome::KeepGoing {
        return Ok((outcome, dt));
    }

    // Abundance limits (`star/private/do_one_utils.f90:1269-1422`).
    let blocks: [XaLimitBlock<'_>; 6] = [
        XaLimitBlock {
            species: &c.xa_central_lower_limit_species,
            limits: &c.xa_central_lower_limit,
            is_upper: false,
            region: XaRegion::Central,
            code: "xa_central_lower_limit",
        },
        XaLimitBlock {
            species: &c.xa_central_upper_limit_species,
            limits: &c.xa_central_upper_limit,
            is_upper: true,
            region: XaRegion::Central,
            code: "xa_central_upper_limit",
        },
        XaLimitBlock {
            species: &ts.xa_surface_lower_limit_species,
            limits: &ts.xa_surface_lower_limit,
            is_upper: false,
            region: XaRegion::Surface,
            code: "xa_surface_lower_limit",
        },
        XaLimitBlock {
            species: &ts.xa_surface_upper_limit_species,
            limits: &ts.xa_surface_upper_limit,
            is_upper: true,
            region: XaRegion::Surface,
            code: "xa_surface_upper_limit",
        },
        XaLimitBlock {
            species: &ts.xa_average_lower_limit_species,
            limits: &ts.xa_average_lower_limit,
            is_upper: false,
            region: XaRegion::Average,
            code: "xa_average_lower_limit",
        },
        XaLimitBlock {
            species: &ts.xa_average_upper_limit_species,
            limits: &ts.xa_average_upper_limit,
            is_upper: true,
            region: XaRegion::Average,
            code: "xa_average_upper_limit",
        },
    ];
    for block in &blocks {
        if let Some(res) =
            check_xa_limits_block(model, catalog, block, &mut dt)?
        {
            return Ok((res, dt));
        }
    }

    Ok((LimitCheckOutcome::KeepGoing, dt))
}

fn match_stop_at_phase(model: &StarModel, phase: i32) -> Option<&'static str> {
    let c = &model.controls;
    let ts = &c.ts_stop;
    if ts.stop_at_phase_prems && phase == PHASE_PREMS {
        Some("phase_PreMS")
    } else if ts.stop_at_phase_zams && phase == PHASE_ZAMS {
        Some("phase_ZAMS")
    } else if ts.stop_at_phase_iams && phase == PHASE_IAMS {
        Some("phase_IAMS")
    } else if ts.stop_at_phase_tams && phase == PHASE_TAMS {
        Some("phase_TAMS")
    } else if ts.stop_at_phase_he_burn && phase == PHASE_HE_BURN {
        Some("phase_He_Burn")
    } else if ts.stop_at_phase_zacheb && phase == PHASE_ZACHEB {
        Some("phase_ZACHeB")
    } else if ts.stop_at_phase_tacheb && phase == PHASE_TACHEB {
        Some("phase_TACHeB")
    } else if c.stop_at_phase_tp_agb && phase == PHASE_TP_AGB {
        Some("phase_TP_AGB")
    } else if c.stop_at_phase_c_burn && phase == PHASE_C_BURN {
        Some("phase_C_Burn")
    } else if c.stop_at_phase_ne_burn && phase == PHASE_NE_BURN {
        Some("phase_Ne_Burn")
    } else if c.stop_at_phase_o_burn && phase == PHASE_O_BURN {
        Some("phase_O_Burn")
    } else if ts.stop_at_phase_si_burn && phase == PHASE_SI_BURN {
        Some("phase_Si_Burn")
    } else if ts.stop_at_phase_wdcs && phase == PHASE_WDCS {
        Some("phase_WDCS")
    } else {
        None
    }
}

/// Evaluates all MESA `26.4.1` stopping limits, target-hitting redos, velocity
/// retries, and evolutionary phase stops matching `do_check_limits` in
/// `star/private/do_one_utils.f90:565-1465`, updating
/// `model.aux.step_hist.phase_of_evolution`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `peak_burn_vconv_div_cs` exceeds
/// `0.75 * peak_burn_vconv_div_cs_limit` (reproducing upstream `mesa_error` at
/// `do_one_utils.f90:738-745`, `#264`).
pub fn do_check_limits(
    model: &mut StarModel,
    ctx: Option<&StepReportContext>,
    doing_first_model_of_run: bool,
) -> Result<LimitCheckOutcome, StarError> {
    let owned_ctx;
    let report_ctx = if let Some(existing) = ctx {
        existing
    } else {
        owned_ctx = StepReportContext::compute_checked(model)?;
        &owned_ctx
    };
    let phase = eval_phase_of_evolution_checked(
        model,
        report_ctx,
        doing_first_model_of_run,
    )?;
    model.aux.step_hist.phase_of_evolution = phase;
    let (outcome, dt) = eval_check_limits_core(model, report_ctx, phase)?;
    // `compare_to_target` halves `s% dt` in place on every redo
    // (`star/private/do_one_utils.f90:1437`), whatever the final result.
    model.dt = dt;
    Ok(outcome)
}

/// Evaluates all built-in `&controls` stopping limits on `model`
/// (`star/private/do_one_utils.f90:565-1465`), returning the full
/// [`LimitCheckOutcome`] (`KeepGoing`, `Redo`, `Retry`, or `Terminate`) without
/// suppressing non-terminating outcomes.
///
/// # Errors
/// Returns [`StarError`] if a fatal upstream condition triggers (such as
/// `peak_burn_vconv_div_cs > 0.75 * peak_burn_vconv_div_cs_limit`, `#264`).
pub fn check_termination_limits(
    model: &StarModel,
) -> Result<LimitCheckOutcome, StarError> {
    check_termination_limits_with_history(model, None)
}

/// Evaluates all built-in `&controls` stopping limits on `model`, delegating to
/// the canonical `do_check_limits` cascade and preserving `Redo`, `Retry`,
/// `Terminate`, and error outcomes verbatim (`star/private/do_one_utils.f90`).
///
/// # Errors
/// Returns [`StarError`] if a fatal upstream condition triggers (such as
/// `peak_burn_vconv_div_cs > 0.75 * peak_burn_vconv_div_cs_limit`, `#264`).
pub fn check_termination_limits_with_history(
    model: &StarModel,
    _cached_hr: Option<&HistoryRow>,
) -> Result<LimitCheckOutcome, StarError> {
    let ctx = StepReportContext::compute_checked(model)?;
    let phase = eval_phase_of_evolution_checked(model, &ctx, false)?;
    Ok(eval_check_limits_core(model, &ctx, phase)?.0)
}
