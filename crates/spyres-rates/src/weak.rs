// SPDX-License-Identifier: GPL-3.0-or-later
//! Tabulated weak reaction evaluation (`weakreactions.tables`,
//! `S13_r_be7_wk_li7.h5`, and `Suzuki2016.h5`) ported from
//! `rates/private/eval_weak.f90`, `weaklib_tables.f90`, and `suzuki_tables.f90`.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use spyres_chem::NuclideCatalog;
use spyres_const::LN10;
use spyres_utils::is_bad;

use crate::loader::{RatesCatalog, SuzukiTable, WeakTable};
use crate::types::{RatesError, ReactionInfo, WeakRateEval};
use crate::user_tables::ActiveWeakTables;

/// Low-temperature blending controls for tabulated weak reaction rates
/// (`rates/public/rates_def.f90:177-187`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeaklibBlendControls {
    /// Temperature in `10^9` K below which only `weak_lowT_rate` is used for
    /// `Z < weaklib_blend_hi_z` (`T9_weaklib_full_off`).
    pub t9_weaklib_full_off: f64,
    /// Temperature in `10^9` K above which only weaklib tables are used for
    /// `Z < weaklib_blend_hi_z` (`T9_weaklib_full_on`).
    pub t9_weaklib_full_on: f64,
    /// Atomic number threshold selecting high-`Z` weaklib blend bounds
    /// (`weaklib_blend_hi_Z`).
    pub weaklib_blend_hi_z: usize,
    /// High-`Z` full-off blend temperature in `10^9` K
    /// (`T9_weaklib_full_off_hi_Z`).
    pub t9_weaklib_full_off_hi_z: f64,
    /// High-`Z` full-on blend temperature in `10^9` K
    /// (`T9_weaklib_full_on_hi_Z`).
    pub t9_weaklib_full_on_hi_z: f64,
}

impl Default for WeaklibBlendControls {
    fn default() -> Self {
        Self {
            t9_weaklib_full_off: 0.01,
            t9_weaklib_full_on: 0.02,
            weaklib_blend_hi_z: 26,
            t9_weaklib_full_off_hi_z: 0.063,
            t9_weaklib_full_on_hi_z: 0.073,
        }
    }
}

// The `rates_def` module variables `T9_weaklib_full_off`,
// `T9_weaklib_full_on`, `weaklib_blend_hi_Z`, `T9_weaklib_full_off_hi_Z` and
// `T9_weaklib_full_on_hi_Z` (`rates/public/rates_def.f90:175-187`). They are
// process-wide upstream: `do_star_job_controls_after` assigns them
// (`star/job/run_star_support.f90:2027-2049`) and every later weak-rate
// evaluation in the process reads them.
static T9_WEAKLIB_FULL_OFF: AtomicU64 = AtomicU64::new(0.01_f64.to_bits());
static T9_WEAKLIB_FULL_ON: AtomicU64 = AtomicU64::new(0.02_f64.to_bits());
static WEAKLIB_BLEND_HI_Z: AtomicUsize = AtomicUsize::new(26);
static T9_WEAKLIB_FULL_OFF_HI_Z: AtomicU64 =
    AtomicU64::new(0.063_f64.to_bits());
static T9_WEAKLIB_FULL_ON_HI_Z: AtomicU64 =
    AtomicU64::new(0.073_f64.to_bits());

/// The process-wide weaklib blend settings (`rates/public/rates_def.f90:
/// 175-187`), at their `rates_def` initial values until
/// [`set_weaklib_blend`] changes them.
#[must_use]
pub fn weaklib_blend() -> WeaklibBlendControls {
    WeaklibBlendControls {
        t9_weaklib_full_off: f64::from_bits(
            T9_WEAKLIB_FULL_OFF.load(Ordering::Relaxed),
        ),
        t9_weaklib_full_on: f64::from_bits(
            T9_WEAKLIB_FULL_ON.load(Ordering::Relaxed),
        ),
        weaklib_blend_hi_z: WEAKLIB_BLEND_HI_Z.load(Ordering::Relaxed),
        t9_weaklib_full_off_hi_z: f64::from_bits(
            T9_WEAKLIB_FULL_OFF_HI_Z.load(Ordering::Relaxed),
        ),
        t9_weaklib_full_on_hi_z: f64::from_bits(
            T9_WEAKLIB_FULL_ON_HI_Z.load(Ordering::Relaxed),
        ),
    }
}

/// Assigns the process-wide weaklib blend settings, as
/// `do_star_job_controls_after` assigns the `rates_def` module variables
/// (`star/job/run_star_support.f90:2027-2049`).
pub fn set_weaklib_blend(b: &WeaklibBlendControls) {
    T9_WEAKLIB_FULL_OFF.store(b.t9_weaklib_full_off.to_bits(), Ordering::Relaxed);
    T9_WEAKLIB_FULL_ON.store(b.t9_weaklib_full_on.to_bits(), Ordering::Relaxed);
    WEAKLIB_BLEND_HI_Z.store(b.weaklib_blend_hi_z, Ordering::Relaxed);
    T9_WEAKLIB_FULL_OFF_HI_Z
        .store(b.t9_weaklib_full_off_hi_z.to_bits(), Ordering::Relaxed);
    T9_WEAKLIB_FULL_ON_HI_Z
        .store(b.t9_weaklib_full_on_hi_z.to_bits(), Ordering::Relaxed);
}

#[inline]
fn weaklib_blend_factor(t9: f64, t9_off: f64, t9_on: f64) -> (f64, f64) {
    if t9 >= t9_on {
        (1.0, 0.0)
    } else if t9 > t9_off {
        let span = t9_on - t9_off;
        ((t9 - t9_off) / span, t9 / span)
    } else {
        (0.0, 0.0)
    }
}

#[inline]
fn clamp_table_axis(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
fn find_location(xs: &[f64], x: f64) -> usize {
    // Matches `find_location` in `rates/private/weaklib_tables.f90:272-286`
    // and `rates/private/suzuki_tables.f90:256-270`: exact interior grid points
    // `x == xs[i]` select cell `[xs[i - 1], xs[i]]` (`ix = i - 1`).
    let nx = xs.len();
    for (i, &xi) in xs.iter().enumerate().take(nx - 1).skip(1) {
        if x <= xi {
            return i - 1;
        }
    }
    nx - 2
}

struct LinearCell {
    ix: usize,
    iy: usize,
    nx: usize,
    ny: usize,
    xa: f64,
    xb: f64,
    ya: f64,
    yb: f64,
    dx: f64,
    dy: f64,
    x_clamped: f64,
    y_clamped: f64,
}

fn setup_linear_cell(
    xs: &[f64],
    ys: &[f64],
    x_in: f64,
    y_in: f64,
    clamp_axes: bool,
) -> Result<LinearCell, RatesError> {
    let nx = xs.len();
    let ny = ys.len();
    if nx < 2 || ny < 2 {
        return Err(RatesError::InvalidTableData(format!(
            "weak table requires >= 2x2 grid (got {nx}x{ny})"
        )));
    }
    let (x, y) = if clamp_axes {
        (
            clamp_table_axis(x_in, xs[0], xs[nx - 1]),
            clamp_table_axis(y_in, ys[0], ys[ny - 1]),
        )
    } else {
        (x_in, y_in)
    };
    let ix = find_location(xs, x);
    let iy = find_location(ys, y);
    let (x0, x1) = (xs[ix], xs[ix + 1]);
    let (y0, y1) = (ys[iy], ys[iy + 1]);
    let dx = x1 - x0;
    let dy = y1 - y0;
    let xb = (x - x0) / dx;
    let xa = 1.0 - xb;
    if xa < 0.0 || xa > 1.0 {
        return Err(RatesError::InvalidTableData(format!(
            "weak table interpolation x_alfa={xa} outside [0, 1] \
             (x={x}, cell=[{x0}, {x1}])"
        )));
    }
    let yb = (y - y0) / dy;
    let ya = 1.0 - yb;
    Ok(LinearCell {
        ix,
        iy,
        nx,
        ny,
        xa,
        xb,
        ya,
        yb,
        dx,
        dy,
        x_clamped: x,
        y_clamped: y,
    })
}

fn interp_linear_cell(
    cell: &LinearCell,
    z_flat: &[f64],
) -> Result<(f64, f64, f64, bool), RatesError> {
    if z_flat.len() < cell.nx * cell.ny {
        return Err(RatesError::InvalidTableData(format!(
            "weak table matrix len={} smaller than {}x{}",
            z_flat.len(),
            cell.nx,
            cell.ny
        )));
    }
    let ny = cell.ny;
    let f00 = z_flat[cell.ix * ny + cell.iy];
    let f01 = z_flat[cell.ix * ny + cell.iy + 1];
    let f10 = z_flat[(cell.ix + 1) * ny + cell.iy];
    let f11 = z_flat[(cell.ix + 1) * ny + cell.iy + 1];

    let fx0 = cell.ya * f00 + cell.yb * f01;
    let fx1 = cell.ya * f10 + cell.yb * f11;
    let fy0 = cell.xa * f00 + cell.xb * f10;
    let fy1 = cell.xa * f01 + cell.xb * f11;

    let val = cell.xa * fx0 + cell.xb * fx1;
    let df_dx = (fx1 - fx0) / cell.dx;
    let df_dy = (fy1 - fy0) / cell.dy;
    Ok((val, df_dx, df_dy, is_bad(val)))
}

/// Performs 2D bilinear interpolation on a row-major `(nx, ny)` matrix `z_flat`
/// with axis clamping and exact partial derivatives `(f, df_dx, df_dy)` matching
/// `weaklib_tables.f90:409-493` and `suzuki_tables.f90:278-362`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the grid has `< 2` points along
/// either axis, `z_flat` is undersized, the normalized coordinate fraction
/// `x_alfa` falls outside `[0, 1]` (`weaklib_tables.f90:418`,
/// `suzuki_tables.f90:287`), or the interpolated value `fval` is non-finite
/// (`weaklib_tables.f90:478`, `suzuki_tables.f90:347`).
pub fn try_bilinear_interp_2d(
    xs: &[f64],
    ys: &[f64],
    z_flat: &[f64],
    x_in: f64,
    y_in: f64,
) -> Result<(f64, f64, f64), RatesError> {
    let cell = setup_linear_cell(xs, ys, x_in, y_in, true)?;
    let (val, df_dx, df_dy, bad) = interp_linear_cell(&cell, z_flat)?;
    if bad {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite weak table interpolant fval={val} at (x={}, y={})",
            cell.x_clamped, cell.y_clamped
        )));
    }
    Ok((val, df_dx, df_dy))
}

fn eval_weaklib_raw(
    tab: &WeakTable,
    t9_in: f64,
    l_ye_rho_in: f64,
) -> Result<(WeakRateEval, bool), RatesError> {
    // `eval_weak.f90:226-235` + `weaklib_tables.f90:185-265`:
    // clamp axes, run all 3 `do_linear_interp` calls resetting `ierr` per call,
    // and compute `(lambda, Qneu)` directly without short-circuiting.
    let cell =
        setup_linear_cell(&tab.t9s, &tab.lyerhos, t9_in, l_ye_rho_in, true)?;
    let t9 = cell.x_clamped;
    let (ldec, dldec_dt9, dldec_dly, _) =
        interp_linear_cell(&cell, &tab.ldecay)?;
    let (lcap, dlcap_dt9, dlcap_dly, _) =
        interp_linear_cell(&cell, &tab.lcapture)?;
    let (lneu, dlneu_dt9, dlneu_dly, last_ierr) =
        interp_linear_cell(&cell, &tab.lneutrino)?;

    let decay = spyres_math::exp10(ldec);
    let capture = spyres_math::exp10(lcap);
    let lambda = decay + capture;
    let dlambda_dln_t = LN10 * t9 * (decay * dldec_dt9 + capture * dlcap_dt9);
    let dlambda_dln_rho = decay * dldec_dly + capture * dlcap_dly;

    let qneu = spyres_math::f_div_mesa(spyres_math::exp10(lneu), lambda);
    let dqneu_dln_t = spyres_math::f_sub_mesa(
        spyres_math::f_mul_mesa(
            spyres_math::f_mul_mesa(spyres_math::f_mul_mesa(LN10, t9), qneu),
            dlneu_dt9,
        ),
        spyres_math::f_div_mesa(
            spyres_math::f_mul_mesa(dlambda_dln_t, qneu),
            lambda,
        ),
    );
    let dqneu_dln_rho = spyres_math::f_sub_mesa(
        spyres_math::f_mul_mesa(qneu, dlneu_dly),
        spyres_math::f_div_mesa(
            spyres_math::f_mul_mesa(dlambda_dln_rho, qneu),
            lambda,
        ),
    );

    Ok((
        WeakRateEval {
            lambda,
            dlambda_dln_t,
            dlambda_dln_rho,
            q: tab.q_tot,
            dq_dln_t: 0.0,
            dq_dln_rho: 0.0,
            qneu,
            dqneu_dln_t,
            dqneu_dln_rho,
        },
        last_ierr,
    ))
}

/// Evaluates a single [`WeakTable`] at `(t9, l_ye_rho)` with full upstream
/// error checking (`eval_weak.f90:226-297`, `weaklib_tables.f90:185-493`).
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the table axes are degenerate,
/// `x_alfa` is outside `[0, 1]`, the final `do_linear_interp` channel
/// (`lneutrino`) is non-finite (`weaklib_tables.f90:244,478`), or `qneu` is
/// non-finite (`eval_weak.f90:295`).
pub fn try_eval_weaklib_one(
    tab: &WeakTable,
    t9_in: f64,
    l_ye_rho_in: f64,
) -> Result<WeakRateEval, RatesError> {
    let (mut ev, last_ierr) = eval_weaklib_raw(tab, t9_in, l_ye_rho_in)?;
    if ev.lambda < 1.0e-30 {
        ev.qneu = 0.0;
        ev.dqneu_dln_t = 0.0;
        ev.dqneu_dln_rho = 0.0;
    }
    if last_ierr || is_bad(ev.qneu) {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite weaklib Qneu={} for '{} -> {}'",
            ev.qneu, tab.lhs_name, tab.rhs_name
        )));
    }
    Ok(ev)
}

enum SuzukiRawOutcome {
    OutOfBounds(f64, f64),
    Interpolated { eval: WeakRateEval, last_ierr: bool },
}

fn eval_suzuki_raw(
    tab: &SuzukiTable,
    t9: f64,
    l_ye_rho: f64,
) -> Result<SuzukiRawOutcome, RatesError> {
    if tab.logts.len() < 2 || tab.lyerhos.len() < 2 {
        return Err(RatesError::InvalidTableData(format!(
            "Suzuki table {} -> {} has insufficient grid points ({}x{})",
            tab.lhs_id,
            tab.rhs_id,
            tab.logts.len(),
            tab.lyerhos.len()
        )));
    }
    let log_t = spyres_math::log10(t9) + 9.0;
    // `suzuki_tables.f90:144-155`: literal `<` / `>` comparisons (NaN is NOT
    // flagged out-of-bounds here; it proceeds to interpolation where `is_bad(fval)`
    // triggers).
    if log_t < tab.logts[0]
        || log_t > tab.logts[tab.logts.len() - 1]
        || l_ye_rho < tab.lyerhos[0]
        || l_ye_rho > tab.lyerhos[tab.lyerhos.len() - 1]
    {
        return Ok(SuzukiRawOutcome::OutOfBounds(log_t, l_ye_rho));
    }
    let cell =
        setup_linear_cell(&tab.logts, &tab.lyerhos, log_t, l_ye_rho, false)?;
    // `suzuki_tables.f90:159-209`: each `do_linear_interp` resets `ierr = 0`
    // and keeps only the last executed channel's `ierr` without early returns.
    let mut last_ierr = false;
    let mut interp_chan =
        |enabled: bool, grid: &[f64]| -> Result<(f64, f64, f64), RatesError> {
            if !enabled {
                return Ok((0.0, 0.0, 0.0));
            }
            let (lf, dlf_dt, dlf_dr, err) = interp_linear_cell(&cell, grid)?;
            last_ierr = err;
            Ok((spyres_math::exp10(lf), dlf_dt, dlf_dr))
        };

    let (decay, dldec_dlogt, dldec_dly) =
        interp_chan(tab.has_decay, &tab.decay_rate)?;
    let (capture, dlcap_dlogt, dlcap_dly) =
        interp_chan(tab.has_capture, &tab.capture_rate)?;

    let lambda = decay + capture;
    let dlambda_dln_t = decay * dldec_dlogt + capture * dlcap_dlogt;
    let dlambda_dln_rho = decay * dldec_dly + capture * dlcap_dly;

    let (decay_nu, dldec_nu_dlogt, dldec_nu_dly) =
        interp_chan(tab.has_decay, &tab.decay_nu)?;
    let (capture_nu, dlcap_nu_dlogt, dlcap_nu_dly) =
        interp_chan(tab.has_capture, &tab.capture_nu)?;

    let (qneu, dqneu_dln_t, dqneu_dln_rho) = if lambda > 1.0e-30 {
        let nu = spyres_math::f_add_mesa(capture_nu, decay_nu);
        let qn = spyres_math::f_div_mesa(nu, lambda);
        let mut dqn_dt = 0.0;
        let mut dqn_dr = 0.0;
        if nu > 1.0e-30 {
            if tab.has_decay {
                dqn_dt = spyres_math::f_add_mesa(
                    dqn_dt,
                    spyres_math::f_mul_mesa(
                        qn,
                        spyres_math::f_sub_mesa(
                            spyres_math::f_mul_mesa(
                                spyres_math::f_div_mesa(decay_nu, nu),
                                dldec_nu_dlogt,
                            ),
                            spyres_math::f_mul_mesa(
                                spyres_math::f_div_mesa(decay, lambda),
                                dldec_dlogt,
                            ),
                        ),
                    ),
                );
                dqn_dr = spyres_math::f_add_mesa(
                    dqn_dr,
                    spyres_math::f_mul_mesa(
                        qn,
                        spyres_math::f_sub_mesa(
                            spyres_math::f_mul_mesa(
                                spyres_math::f_div_mesa(decay_nu, nu),
                                dldec_nu_dly,
                            ),
                            spyres_math::f_mul_mesa(
                                spyres_math::f_div_mesa(decay, lambda),
                                dldec_dly,
                            ),
                        ),
                    ),
                );
            }
            if tab.has_capture {
                dqn_dt = spyres_math::f_add_mesa(
                    dqn_dt,
                    spyres_math::f_mul_mesa(
                        qn,
                        spyres_math::f_sub_mesa(
                            spyres_math::f_mul_mesa(
                                spyres_math::f_div_mesa(capture_nu, nu),
                                dlcap_nu_dlogt,
                            ),
                            spyres_math::f_mul_mesa(
                                spyres_math::f_div_mesa(capture, lambda),
                                dlcap_dlogt,
                            ),
                        ),
                    ),
                );
                dqn_dr = spyres_math::f_add_mesa(
                    dqn_dr,
                    spyres_math::f_mul_mesa(
                        qn,
                        spyres_math::f_sub_mesa(
                            spyres_math::f_mul_mesa(
                                spyres_math::f_div_mesa(capture_nu, nu),
                                dlcap_nu_dly,
                            ),
                            spyres_math::f_mul_mesa(
                                spyres_math::f_div_mesa(capture, lambda),
                                dlcap_dly,
                            ),
                        ),
                    ),
                );
            }
        }
        (qn, dqn_dt, dqn_dr)
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok(SuzukiRawOutcome::Interpolated {
        eval: WeakRateEval {
            lambda,
            dlambda_dln_t,
            dlambda_dln_rho,
            q: tab.q_tot,
            dq_dln_t: 0.0,
            dq_dln_rho: 0.0,
            qneu,
            dqneu_dln_t,
            dqneu_dln_rho,
        },
        last_ierr,
    })
}

/// Evaluates a single [`SuzukiTable`] at `(t9, l_ye_rho)` matching
/// `rates/private/suzuki_tables.f90:110-364`.
///
/// Note that upstream `interpolate_suzuki_table` resets `ierr = 0` inside every
/// `do_linear_interp` call without early returns, keeping only the last
/// channel's `ierr` and leaving `is_bad(Qneu)` checks to `eval_weak.f90:295`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if `(log10(t9) + 9, l_ye_rho)`
/// compares outside the table bounds (`suzuki_tables.f90:144-155`), `x_alfa` is
/// outside `[0, 1]`, or the final `do_linear_interp` channel produces a
/// non-finite `fval`.
pub fn try_eval_suzuki_one(
    tab: &SuzukiTable,
    t9: f64,
    l_ye_rho: f64,
) -> Result<WeakRateEval, RatesError> {
    match eval_suzuki_raw(tab, t9, l_ye_rho)? {
        SuzukiRawOutcome::OutOfBounds(log_t, l_yr) => {
            Err(RatesError::InvalidTableData(format!(
                "Suzuki table {} -> {} out of bounds (logT={log_t}, lYeRho={l_yr})",
                tab.lhs_id, tab.rhs_id
            )))
        }
        SuzukiRawOutcome::Interpolated { eval, last_ierr } => {
            if last_ierr {
                return Err(RatesError::InvalidTableData(format!(
                    "non-finite Suzuki interpolant in final channel for {} -> {}",
                    tab.lhs_id, tab.rhs_id
                )));
            }
            Ok(eval)
        }
    }
}

/// Evaluates weak reaction rates for `(lhs_name, rhs_name)` at `(t9, ye_rho)`
/// using either `weaklib` (`use_suzuki = false`) or `Suzuki2016` (`use_suzuki = true`),
/// keeping the `weaklib` values when `Suzuki2016` returns `ierr /= 0`
/// (`eval_weak.f90:168-310`, `suzuki_tables.f90:144-155`), and returning
/// `(eval, wk_last_ierr)` where `wk_last_ierr` is `true` iff `use_suzuki == false`
/// and weaklib's final channel (`lneutrino`) interpolates to a non-finite value.
///
/// Upstream `do_eval_weaklib_reaction_info` overwrites `ierr` per reaction and
/// only surfaces the final reaction's weaklib `ierr` after the loop ends,
/// while checking `is_bad(Qneu)` per reaction (`eval_weak.f90:237,295`). Multi-reaction
/// loop callers should call [`eval_weak_reaction_pair_ierr`] and raise after the
/// loop; single-reaction callers (`n = 1`) use [`eval_weak_reaction_pair`].
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not
/// found, or [`RatesError::InvalidTableData`] if `log10(ye_rho)` is non-finite
/// or the chosen `Qneu` is non-finite (`eval_weak.f90:169,295`).
pub fn eval_weak_reaction_pair_ierr(
    lhs_name: &str,
    rhs_name: &str,
    t9_in: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> Result<(WeakRateEval, bool), RatesError> {
    let cat = RatesCatalog::builtin();
    let wtab = cat.weak_by_pair(lhs_name, rhs_name)?;
    try_eval_weak_reaction_with_table_ierr(
        wtab, lhs_name, rhs_name, t9_in, ye_rho, use_suzuki,
    )
}

/// Evaluates weak reaction rates for `(lhs_name, rhs_name)` at `(t9, ye_rho)`
/// for a single reaction (`n = 1`, matching `eval1_weak_rate`).
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not
/// found, or [`RatesError::InvalidTableData`] if `log10(ye_rho)` is non-finite,
/// the chosen `Qneu` is non-finite, or (`use_suzuki = false`) the weaklib
/// final-channel interpolant (`lneutrino`) is non-finite (`eval_weak.f90:169,237,295,306`).
pub fn eval_weak_reaction_pair(
    lhs_name: &str,
    rhs_name: &str,
    t9_in: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> Result<WeakRateEval, RatesError> {
    let cat = RatesCatalog::builtin();
    let wtab = cat.weak_by_pair(lhs_name, rhs_name)?;
    try_eval_weak_reaction_with_table(
        wtab, lhs_name, rhs_name, t9_in, ye_rho, use_suzuki,
    )
}

/// Loop-element form of [`try_eval_weak_reaction_with_table`] returning
/// `(eval, wk_last_ierr)` (`eval_weak.f90:168-310`).
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if `log10(ye_rho)` is non-finite,
/// table axes/cells are invalid, or the final chosen `Qneu` is non-finite.
pub fn try_eval_weak_reaction_with_table_ierr(
    wtab: &WeakTable,
    lhs_name: &str,
    rhs_name: &str,
    t9_in: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> Result<(WeakRateEval, bool), RatesError> {
    let stab = if use_suzuki {
        RatesCatalog::builtin().suzuki_by_pair(lhs_name, rhs_name)
    } else {
        None
    };
    eval_weak_reaction_with_tables(
        wtab, stab, lhs_name, rhs_name, t9_in, ye_rho, use_suzuki,
    )
}

/// Evaluates the weak reaction `(lhs_name, rhs_name)` from `wtab` with exact
/// upstream `do_eval_weaklib_reaction_info` control flow (`eval_weak.f90:168-310`)
/// for a single reaction (`n = 1`): rejects non-finite `log10(ye_rho)` without
/// clamping `ye_rho`, evaluates `weaklib` first (`:237`), replaces with
/// `Suzuki2016` only when its `interpolate` finishes with `ierr == 0`
/// (`:258-267`), resets `ierr = 0` in both branches of `if (use_suzuki_tables)`
/// (`:251,267`), zeros `Qneu` when `lambda < 1e-30` (`:289-293`), fails loudly
/// if `is_bad(Qneu)` (`:295-297`), and propagates weaklib's final-channel
/// `ierr` when `use_suzuki == false`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if `log10(ye_rho)` is non-finite,
/// table axes/cells are invalid, the final chosen `Qneu` is non-finite, or
/// (`use_suzuki = false`) weaklib's final channel (`lneutrino`) is non-finite.
pub fn try_eval_weak_reaction_with_table(
    wtab: &WeakTable,
    lhs_name: &str,
    rhs_name: &str,
    t9_in: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> Result<WeakRateEval, RatesError> {
    let (ev, ierr_bad) = try_eval_weak_reaction_with_table_ierr(
        wtab, lhs_name, rhs_name, t9_in, ye_rho, use_suzuki,
    )?;
    if ierr_bad {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite weaklib final channel for '{lhs_name} -> {rhs_name}' \
             (eval_weak.f90:237)"
        )));
    }
    Ok(ev)
}

/// Evaluates weak reaction rate and thermal/neutrino energetics for
/// `(lhs_name, rhs_name)` against `active_tables`, applying upstream's
/// `weak_lowT_rate` fallback and low-temperature blending when `rxn` is
/// supplied (`eval_weak_reaction_info` / `do_eval_weak_reaction_info`,
/// `rates/public/rates_lib.f90:729-768`, `rates/private/eval_weak.f90:32-123`).
///
/// When `(lhs_name, rhs_name)` is absent from `active_tables` (such as
/// `be7 -> li7` when a local `weak_rate_list.txt` omits it, `#897`) and `rxn`
/// supplies a positive `weak_lowt_rate`, `lambda` falls back to
/// `rxn.weak_lowt_rate` with zero derivatives, `Q`, and `Qneu`
/// (`eval_weak.f90:106-109,188-199`).
///
/// When `ecapture` is `Some((sw, cc, eta, d_eta_dln_t, d_eta_dln_rho))` and
/// `(lhs_name, rhs_name)` is present in `active_tables`, invokes
/// `eval_ecapture_reaction_info` after `do_eval_weak_reaction_info`
/// (`rates/public/rates_lib.f90:760-768`, `#1790`).
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if `log10(ye_rho)` is non-finite,
/// table axes/cells are invalid, `Qneu` is non-finite, (`use_suzuki = false`)
/// weaklib's final channel (`lneutrino`) is non-finite, `rxn.weak_isos[0]` is
/// missing from [`NuclideCatalog`], or special ecapture evaluation fails.
#[allow(clippy::too_many_arguments)]
pub fn eval_weak_reaction_info(
    active_tables: &ActiveWeakTables,
    lhs_name: &str,
    rhs_name: &str,
    rxn: Option<&ReactionInfo>,
    t9_in: f64,
    ye_rho: f64,
    use_suzuki: bool,
    ecapture: Option<(
        &crate::ecapture::SpecialWeakRates,
        &crate::coulomb::CoulombInfo,
        f64,
        f64,
        f64,
    )>,
    blend: &WeaklibBlendControls,
) -> Result<WeakRateEval, RatesError> {
    let l_ye_rho_raw = spyres_math::log10(ye_rho);
    if is_bad(l_ye_rho_raw) {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite log10(ye_rho)={l_ye_rho_raw} for '{lhs_name} -> {rhs_name}' \
             (ye_rho={ye_rho})"
        )));
    }
    let (mut ev, has_weaklib) = if let Some(wtab) =
        active_tables.try_weak_by_pair(lhs_name, rhs_name)
    {
        (
            try_eval_weak_reaction_with_table(
                wtab, lhs_name, rhs_name, t9_in, ye_rho, use_suzuki,
            )?,
            true,
        )
    } else {
        (
            WeakRateEval {
                lambda: 0.0,
                dlambda_dln_t: 0.0,
                dlambda_dln_rho: 0.0,
                q: 0.0,
                dq_dln_t: 0.0,
                dq_dln_rho: 0.0,
                qneu: 0.0,
                dqneu_dln_t: 0.0,
                dqneu_dln_rho: 0.0,
            },
            false,
        )
    };

    if let Some(rxn) = rxn {
        let cid = rxn.weak_isos[0];
        let low_t = rxn.weak_lowt_rate;
        if cid > 0 && low_t > 0.0 {
            if has_weaklib {
                let z = NuclideCatalog::builtin_ref()
                    .get_by_id(usize::from(cid))
                    .ok_or_else(|| {
                        RatesError::InvalidTableData(format!(
                            "unknown nuclide catalog id {cid} for reaction '{}' \
                             ('{lhs_name} -> {rhs_name}', #169)",
                            rxn.name
                        ))
                    })?
                    .z;
                let (a, b, da_dln_t) = if z >= blend.weaklib_blend_hi_z {
                    let (alfa, da) = weaklib_blend_factor(
                        t9_in,
                        blend.t9_weaklib_full_off_hi_z,
                        blend.t9_weaklib_full_on_hi_z,
                    );
                    (alfa, 1.0 - alfa, da)
                } else {
                    let (alfa, da) = weaklib_blend_factor(
                        t9_in,
                        blend.t9_weaklib_full_off,
                        blend.t9_weaklib_full_on,
                    );
                    (alfa, 1.0 - alfa, da)
                };
                ev.lambda = a * ev.lambda + b * low_t;
                // `eval_weak.f90:112-119` computes `(lambda - weak_lowT_rate)`
                // using the just-updated `lambda(i)`.
                ev.dlambda_dln_t =
                    a * ev.dlambda_dln_t + da_dln_t * (ev.lambda - low_t);
                ev.dlambda_dln_rho *= a;
            } else {
                ev.lambda = low_t;
                ev.dlambda_dln_t = 0.0;
                ev.dlambda_dln_rho = 0.0;
            }
        }
    }

    if has_weaklib {
        if let Some((sw, cc, eta, d_eta_dln_t, d_eta_dln_rho)) = ecapture {
            if let Some(ec) = sw.eval_reaction(
                cc,
                lhs_name,
                rhs_name,
                t9_in,
                eta,
                d_eta_dln_t,
                d_eta_dln_rho,
            )? {
                ev = ec;
            }
        }
    }

    Ok(ev)
}

pub(crate) fn eval_weak_reaction_with_tables(
    wtab: &WeakTable,
    stab: Option<&SuzukiTable>,
    lhs_name: &str,
    rhs_name: &str,
    t9_in: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> Result<(WeakRateEval, bool), RatesError> {
    let l_ye_rho_raw = spyres_math::log10(ye_rho);
    if is_bad(l_ye_rho_raw) {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite log10(ye_rho)={l_ye_rho_raw} for '{lhs_name} -> {rhs_name}' \
             (ye_rho={ye_rho})"
        )));
    }
    let t9 = if wtab.t9s.len() >= 2 {
        clamp_table_axis(t9_in, wtab.t9s[0], wtab.t9s[wtab.t9s.len() - 1])
    } else {
        return Err(RatesError::InvalidTableData(format!(
            "weak table '{lhs_name} -> {rhs_name}' has insufficient grid points"
        )));
    };
    let l_ye_rho = if wtab.lyerhos.len() >= 2 {
        clamp_table_axis(
            l_ye_rho_raw,
            wtab.lyerhos[0],
            wtab.lyerhos[wtab.lyerhos.len() - 1],
        )
    } else {
        return Err(RatesError::InvalidTableData(format!(
            "weak table '{lhs_name} -> {rhs_name}' has insufficient grid points"
        )));
    };

    let (mut ev, mut ierr_bad) = eval_weaklib_raw(wtab, t9, l_ye_rho)?;
    if use_suzuki {
        if let Some(stab) = stab {
            if let SuzukiRawOutcome::Interpolated {
                eval: sev,
                last_ierr: false,
            } = eval_suzuki_raw(stab, t9, l_ye_rho)?
            {
                ev = sev;
            }
        }
        // `eval_weak.f90:251,267`: upstream resets `ierr = 0` in both branches
        // of `if (use_suzuki_tables)` (dict miss or after Suzuki interpolate).
        ierr_bad = false;
    }
    if ev.lambda < 1.0e-30 {
        ev.qneu = 0.0;
        ev.dqneu_dln_t = 0.0;
        ev.dqneu_dln_rho = 0.0;
    }
    if is_bad(ev.qneu) {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite weak Qneu={} for '{lhs_name} -> {rhs_name}'",
            ev.qneu
        )));
    }
    Ok((ev, ierr_bad))
}

const ZERO_WEAK_EVAL: WeakRateEval = WeakRateEval {
    lambda: 0.0,
    dlambda_dln_t: 0.0,
    dlambda_dln_rho: 0.0,
    q: 0.0,
    dq_dln_t: 0.0,
    dq_dln_rho: 0.0,
    qneu: 0.0,
    dqneu_dln_t: 0.0,
    dqneu_dln_rho: 0.0,
};

/// The thermodynamic state an [`eval_weak_reaction_info_n`] call evaluates
/// at: `T9`, `YeRho` ($Y_e\rho$, $\mathrm{g\,cm^{-3}}$) and the kinetic
/// electron degeneracy `eta` with its derivatives, as passed to
/// `eval_weak_reaction_info` (`rates/public/rates_lib.f90:729-768`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeakInfoState {
    /// Temperature in $10^9$ K.
    pub t9: f64,
    /// $Y_e \rho$ ($\mathrm{g\,cm^{-3}}$).
    pub ye_rho: f64,
    /// Kinetic electron degeneracy parameter $\eta$.
    pub eta: f64,
    /// $\partial\eta/\partial\ln T$.
    pub d_eta_dln_t: f64,
    /// $\partial\eta/\partial\ln\rho$.
    pub d_eta_dln_rho: f64,
}

/// `eval_weak_reaction_info(n, ids, reaction_ids, cc, T9, YeRho, eta, ...)`
/// (`rates/public/rates_lib.f90:729-768`) for `n = ids.len()` reactions.
///
/// `ids(i)` is the 1-based index of reaction `i`'s table in `active`
/// (`weak_reactions_tables`, `<= 0` for none) and `reaction_ids(i)` its
/// 1-based id in `catalog` (`0` for none). `out(i)` receives `lambda`, `Q`,
/// `Qneu` and their derivatives. `special` is `Some` exactly when
/// `do_ecapture` is set, with the `Coulomb_Info` the caller passes as `cc`.
///
/// In upstream's order:
/// - `do_eval_weaklib_reaction_info` (`rates/private/eval_weak.f90:126-321`):
///   a non-finite `log10(YeRho)` fails before any output is written
///   (`:166-176`); `n = 0` returns at once (`:178-183`); each entry is zeroed,
///   skipped when `ids(i) <= 0`, and otherwise evaluated from its table with
///   the Suzuki replacement, `Q` and the `lambda < 1d-30` cut
///   ([`try_eval_weak_reaction_with_table_ierr`]); a bad `Qneu` fails at once
///   with the later entries untouched (`:295-302`). The table interpolation's
///   `ierr` of the last entry evaluated is returned after the loop, and then
///   no blending is done (`do_eval_weak_reaction_info`,
///   `eval_weak.f90:56-66`).
/// - The low-temperature blend with `weak_lowT_rate` (`eval_weak.f90:68-121`).
/// - `eval_ecapture_reaction_info` when `do_ecapture`
///   (`rates_lib.f90:759-767`), replacing the entries the special weak rates
///   cover ([`crate::ecapture::SpecialWeakRates::eval_reaction`]).
///
/// # Errors
/// [`RatesError::InvalidTableData`] where upstream returns `ierr /= 0`;
/// [`RatesError::InvalidOption`] where upstream stops: `ids(i)` beyond the
/// table count (`mesa_error`, `eval_weak.f90:199-205`), `out` or
/// `reaction_ids` shorter than `ids`, or a `reaction_ids(i)` or nuclide id
/// outside `catalog` (an out-of-bounds read upstream, #169).
#[allow(clippy::too_many_arguments)]
pub fn eval_weak_reaction_info_n(
    active: &ActiveWeakTables,
    catalog: &RatesCatalog,
    ids: &[i32],
    reaction_ids: &[usize],
    special: Option<(
        &crate::ecapture::SpecialWeakRates,
        &crate::coulomb::CoulombInfo,
    )>,
    state: &WeakInfoState,
    use_suzuki: bool,
    blend: &WeaklibBlendControls,
    out: &mut [WeakRateEval],
) -> Result<(), RatesError> {
    let n = ids.len();
    if reaction_ids.len() < n || out.len() < n {
        return Err(RatesError::InvalidOption(format!(
            "eval_weak_reaction_info: {n} ids but {} reaction_ids and {} \
             outputs (#169)",
            reaction_ids.len(),
            out.len()
        )));
    }
    let t9 = state.t9;
    let l_ye_rho = spyres_math::log10(state.ye_rho);
    if is_bad(l_ye_rho) {
        return Err(RatesError::InvalidTableData(format!(
            "eval_weak_reaction_info: non-finite log10(YeRho) = {l_ye_rho} \
             (YeRho = {}, eval_weak.f90:166-176)",
            state.ye_rho
        )));
    }
    if n == 0 {
        return Ok(());
    }

    // `do_eval_weaklib_reaction_info` (`eval_weak.f90:185-305`).
    let tables = active.tables();
    let mut interp_ierr = false;
    for i in 0..n {
        out[i] = ZERO_WEAK_EVAL;
        let Ok(ir) = usize::try_from(ids[i]) else {
            continue;
        };
        if ir == 0 {
            continue;
        }
        let Some(wtab) = tables.get(ir - 1) else {
            return Err(RatesError::InvalidOption(format!(
                "eval_weak_reaction_info: bad ir {ir} for entry {} \
                 (eval_weak.f90:199-205)",
                i + 1
            )));
        };
        let (ev, ierr) = try_eval_weak_reaction_with_table_ierr(
            wtab,
            &wtab.lhs_name,
            &wtab.rhs_name,
            t9,
            state.ye_rho,
            use_suzuki,
        )?;
        out[i] = ev;
        interp_ierr = ierr;
    }
    if interp_ierr {
        return Err(RatesError::InvalidTableData(
            "eval_weak_reaction_info: weaklib interpolation ierr of the last \
             reaction evaluated (eval_weak.f90:237, 56-66)"
                .to_string(),
        ));
    }

    // Low-temperature blend (`eval_weak.f90:68-121`).
    let (alfa, d_alfa_dln_t) = weaklib_blend_factor(
        t9,
        blend.t9_weaklib_full_off,
        blend.t9_weaklib_full_on,
    );
    let beta = 1.0 - alfa;
    let (alfa_hi_z, d_alfa_hi_z_dln_t) = weaklib_blend_factor(
        t9,
        blend.t9_weaklib_full_off_hi_z,
        blend.t9_weaklib_full_on_hi_z,
    );
    let beta_hi_z = 1.0 - alfa_hi_z;
    for i in 0..n {
        let ir = reaction_ids[i];
        if ir == 0 {
            continue;
        }
        let rxn = catalog.reaction_by_id(ir).map_err(|e| {
            RatesError::InvalidOption(format!(
                "eval_weak_reaction_info: reaction_ids({}) = {ir}: {e} (#169)",
                i + 1
            ))
        })?;
        let cid = rxn.weak_isos[0];
        let low_t = rxn.weak_lowt_rate;
        if low_t <= 0.0 || cid == 0 {
            continue;
        }
        let o = &mut out[i];
        if ids[i] <= 0 {
            o.lambda = low_t;
            o.dlambda_dln_t = 0.0;
            o.dlambda_dln_rho = 0.0;
            continue;
        }
        let z = NuclideCatalog::builtin_ref()
            .get_by_id(usize::from(cid))
            .ok_or_else(|| {
                RatesError::InvalidOption(format!(
                    "eval_weak_reaction_info: unknown nuclide id {cid} for \
                     reaction '{}' (#169)",
                    rxn.name
                ))
            })?
            .z;
        let (a, b, da) = if z >= blend.weaklib_blend_hi_z {
            (alfa_hi_z, beta_hi_z, d_alfa_hi_z_dln_t)
        } else {
            (alfa, beta, d_alfa_dln_t)
        };
        o.lambda = a * o.lambda + b * low_t;
        o.dlambda_dln_t = a * o.dlambda_dln_t + da * (o.lambda - low_t);
        o.dlambda_dln_rho *= a;
    }

    // `eval_ecapture_reaction_info` (`rates_lib.f90:759-767`).
    if let Some((sw, cc)) = special {
        for i in 0..n {
            let Ok(ir) = usize::try_from(ids[i]) else {
                continue;
            };
            if ir == 0 {
                continue;
            }
            let wtab = &tables[ir - 1];
            if let Some(ec) = sw.eval_reaction(
                cc,
                &wtab.lhs_name,
                &wtab.rhs_name,
                t9,
                state.eta,
                state.d_eta_dln_t,
                state.d_eta_dln_rho,
            )? {
                out[i] = ec;
            }
        }
    }
    Ok(())
}
