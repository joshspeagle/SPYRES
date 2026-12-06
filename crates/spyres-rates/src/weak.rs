// SPDX-License-Identifier: GPL-3.0-or-later
//! Tabulated weak reaction evaluation (`weakreactions.tables`,
//! `S13_r_be7_wk_li7.h5`, and `Suzuki2016.h5`) ported from
//! `rates/private/eval_weak.f90`, `weaklib_tables.f90`, and `suzuki_tables.f90`.

use spyres_const::LN10;
use spyres_utils::is_bad;

use crate::loader::{RatesCatalog, SuzukiTable, WeakTable};
use crate::types::{RatesError, WeakRateEval};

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
    let nx = xs.len();
    let ny = ys.len();
    if nx < 2 || ny < 2 || z_flat.len() < nx * ny {
        return Err(RatesError::InvalidTableData(format!(
            "weak table requires >= 2x2 grid (got {nx}x{ny}, len={})",
            z_flat.len()
        )));
    }
    let x = clamp_table_axis(x_in, xs[0], xs[nx - 1]);
    let y = clamp_table_axis(y_in, ys[0], ys[ny - 1]);

    let ix = find_location(xs, x);
    let iy = find_location(ys, y);

    let (x0, x1) = (xs[ix], xs[ix + 1]);
    let (y0, y1) = (ys[iy], ys[iy + 1]);
    let xb = (x - x0) / (x1 - x0);
    let xa = 1.0 - xb;
    if xa < 0.0 || xa > 1.0 {
        return Err(RatesError::InvalidTableData(format!(
            "weak table interpolation x_alfa={xa} outside [0, 1] \
             (x={x}, cell=[{x0}, {x1}])"
        )));
    }
    let yb = (y - y0) / (y1 - y0);
    let ya = 1.0 - yb;

    let f00 = z_flat[ix * ny + iy];
    let f01 = z_flat[ix * ny + iy + 1];
    let f10 = z_flat[(ix + 1) * ny + iy];
    let f11 = z_flat[(ix + 1) * ny + iy + 1];

    let fx0 = ya * f00 + yb * f01;
    let fx1 = ya * f10 + yb * f11;
    let fy0 = xa * f00 + xb * f10;
    let fy1 = xa * f01 + xb * f11;

    let val = xa * fx0 + xb * fx1;
    if is_bad(val) {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite weak table interpolant fval={val} at (x={x}, y={y})"
        )));
    }
    let df_dx = (fx1 - fx0) / (x1 - x0);
    let df_dy = (fy1 - fy0) / (y1 - y0);
    Ok((val, df_dx, df_dy))
}

/// Compatibility wrapper around [`try_bilinear_interp_2d`] returning `(0, 0, 0)`
/// on invalid tables or non-finite values.
#[must_use]
pub fn bilinear_interp_2d(
    xs: &[f64],
    ys: &[f64],
    z_flat: &[f64],
    x_in: f64,
    y_in: f64,
) -> (f64, f64, f64) {
    try_bilinear_interp_2d(xs, ys, z_flat, x_in, y_in)
        .unwrap_or((0.0, 0.0, 0.0))
}

/// Evaluates a single [`WeakTable`] at `(t9, l_ye_rho)` with full upstream
/// error checking (`eval_weak.f90:226-297`, `weaklib_tables.f90:185-493`).
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if the table axes are degenerate,
/// `try_bilinear_interp_2d` fails (`x_alfa` outside `[0, 1]` or non-finite
/// interpolant), or `qneu` is non-finite (`eval_weak.f90:295`).
pub fn try_eval_weaklib_one(
    tab: &WeakTable,
    t9_in: f64,
    l_ye_rho_in: f64,
) -> Result<WeakRateEval, RatesError> {
    if tab.t9s.len() < 2 || tab.lyerhos.len() < 2 {
        return Err(RatesError::InvalidTableData(format!(
            "weaklib table '{} -> {}' has insufficient grid points ({}x{})",
            tab.lhs_name,
            tab.rhs_name,
            tab.t9s.len(),
            tab.lyerhos.len()
        )));
    }
    // `eval_weak.f90:226-235` + `weaklib_tables.f90:249-265`
    let t9 = clamp_table_axis(t9_in, tab.t9s[0], tab.t9s[tab.t9s.len() - 1]);
    let l_ye_rho = clamp_table_axis(
        l_ye_rho_in,
        tab.lyerhos[0],
        tab.lyerhos[tab.lyerhos.len() - 1],
    );

    let (ldec, dldec_dt9, dldec_dly) = try_bilinear_interp_2d(
        &tab.t9s,
        &tab.lyerhos,
        &tab.ldecay,
        t9,
        l_ye_rho,
    )?;
    let (lcap, dlcap_dt9, dlcap_dly) = try_bilinear_interp_2d(
        &tab.t9s,
        &tab.lyerhos,
        &tab.lcapture,
        t9,
        l_ye_rho,
    )?;
    let (lneu, dlneu_dt9, dlneu_dly) = try_bilinear_interp_2d(
        &tab.t9s,
        &tab.lyerhos,
        &tab.lneutrino,
        t9,
        l_ye_rho,
    )?;

    let decay = spyres_math::exp10(ldec);
    let capture = spyres_math::exp10(lcap);
    let lambda = decay + capture;
    let dlambda_dln_t = LN10 * t9 * (decay * dldec_dt9 + capture * dlcap_dt9);
    let dlambda_dln_rho = decay * dldec_dly + capture * dlcap_dly;

    let (qneu, dqneu_dln_t, dqneu_dln_rho) = if lambda < 1.0e-30 {
        (0.0, 0.0, 0.0)
    } else {
        let qn = spyres_math::exp10(lneu) / lambda;
        let dqn_dt = LN10 * t9 * qn * dlneu_dt9 - dlambda_dln_t * qn / lambda;
        let dqn_dr = qn * dlneu_dly - dlambda_dln_rho * qn / lambda;
        (qn, dqn_dt, dqn_dr)
    };
    if is_bad(qneu) {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite weaklib Qneu={qneu} for '{} -> {}'",
            tab.lhs_name, tab.rhs_name
        )));
    }

    Ok(WeakRateEval {
        lambda,
        dlambda_dln_t,
        dlambda_dln_rho,
        q: tab.q_tot,
        dq_dln_t: 0.0,
        dq_dln_rho: 0.0,
        qneu,
        dqneu_dln_t,
        dqneu_dln_rho,
    })
}

/// Evaluates a single [`WeakTable`] at `(t9, l_ye_rho)` (compatibility wrapper
/// returning [`WeakRateEval::ZERO`] on error; prefer [`try_eval_weaklib_one`]).
#[must_use]
pub fn eval_weaklib_one(
    tab: &WeakTable,
    t9_in: f64,
    l_ye_rho_in: f64,
) -> WeakRateEval {
    try_eval_weaklib_one(tab, t9_in, l_ye_rho_in).unwrap_or(WeakRateEval::ZERO)
}

#[allow(clippy::too_many_arguments)]
fn try_eval_suzuki_channel(
    enabled: bool,
    logts: &[f64],
    lyerhos: &[f64],
    rate_grid: &[f64],
    nu_grid: &[f64],
    log_t: f64,
    l_ye_rho: f64,
) -> Result<(f64, f64, f64, f64, f64, f64), RatesError> {
    if !enabled {
        return Ok((0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    }
    let (lr, dlr_dt, dlr_dr) =
        try_bilinear_interp_2d(logts, lyerhos, rate_grid, log_t, l_ye_rho)?;
    let (ln, dln_dt, dln_dr) =
        try_bilinear_interp_2d(logts, lyerhos, nu_grid, log_t, l_ye_rho)?;
    Ok((
        spyres_math::exp10(lr),
        dlr_dt,
        dlr_dr,
        spyres_math::exp10(ln),
        dln_dt,
        dln_dr,
    ))
}

/// Evaluates a single [`SuzukiTable`] at `(t9, l_ye_rho)` matching
/// `rates/private/suzuki_tables.f90:110-362` and `eval_weak.f90:289-297`.
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if `(log10(t9) + 9, l_ye_rho)` is
/// outside the table bounds (`suzuki_tables.f90:144-155`), interpolation fails
/// (`x_alfa` or `is_bad(fval)`), or `qneu` is non-finite.
pub fn try_eval_suzuki_one(
    tab: &SuzukiTable,
    t9: f64,
    l_ye_rho: f64,
) -> Result<WeakRateEval, RatesError> {
    let log_t = spyres_math::log10(t9) + 9.0;
    if tab.logts.len() < 2
        || tab.lyerhos.len() < 2
        || is_bad(log_t)
        || is_bad(l_ye_rho)
        || log_t < tab.logts[0]
        || log_t > tab.logts[tab.logts.len() - 1]
        || l_ye_rho < tab.lyerhos[0]
        || l_ye_rho > tab.lyerhos[tab.lyerhos.len() - 1]
    {
        return Err(RatesError::InvalidTableData(format!(
            "Suzuki table {} -> {} out of bounds (logT={log_t}, lYeRho={l_ye_rho})",
            tab.lhs_id, tab.rhs_id
        )));
    }
    let (decay, dldec_dlogt, dldec_dly, decay_nu, dldec_nu_dlogt, dldec_nu_dly) =
        try_eval_suzuki_channel(
            tab.has_decay,
            &tab.logts,
            &tab.lyerhos,
            &tab.decay_rate,
            &tab.decay_nu,
            log_t,
            l_ye_rho,
        )?;
    let (
        capture,
        dlcap_dlogt,
        dlcap_dly,
        capture_nu,
        dlcap_nu_dlogt,
        dlcap_nu_dly,
    ) = try_eval_suzuki_channel(
        tab.has_capture,
        &tab.logts,
        &tab.lyerhos,
        &tab.capture_rate,
        &tab.capture_nu,
        log_t,
        l_ye_rho,
    )?;

    let lambda = decay + capture;
    let dlambda_dln_t = decay * dldec_dlogt + capture * dlcap_dlogt;
    let dlambda_dln_rho = decay * dldec_dly + capture * dlcap_dly;

    let (qneu, dqneu_dln_t, dqneu_dln_rho) = if lambda > 1.0e-30 {
        let nu = capture_nu + decay_nu;
        let qn = nu / lambda;
        let mut dqn_dt = 0.0;
        let mut dqn_dr = 0.0;
        if nu > 1.0e-30 {
            if tab.has_decay {
                dqn_dt += qn
                    * ((decay_nu / nu) * dldec_nu_dlogt
                        - (decay / lambda) * dldec_dlogt);
                dqn_dr += qn
                    * ((decay_nu / nu) * dldec_nu_dly
                        - (decay / lambda) * dldec_dly);
            }
            if tab.has_capture {
                dqn_dt += qn
                    * ((capture_nu / nu) * dlcap_nu_dlogt
                        - (capture / lambda) * dlcap_dlogt);
                dqn_dr += qn
                    * ((capture_nu / nu) * dlcap_nu_dly
                        - (capture / lambda) * dlcap_dly);
            }
        }
        (qn, dqn_dt, dqn_dr)
    } else {
        (0.0, 0.0, 0.0)
    };
    if is_bad(qneu) {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite Suzuki Qneu={qneu} for {} -> {}",
            tab.lhs_id, tab.rhs_id
        )));
    }

    Ok(WeakRateEval {
        lambda,
        dlambda_dln_t,
        dlambda_dln_rho,
        q: tab.q_tot,
        dq_dln_t: 0.0,
        dq_dln_rho: 0.0,
        qneu,
        dqneu_dln_t,
        dqneu_dln_rho,
    })
}

/// Evaluates a single [`SuzukiTable`] at `(t9, l_ye_rho)` (compatibility wrapper
/// returning [`WeakRateEval::ZERO`] on error; prefer [`try_eval_suzuki_one`]).
#[must_use]
pub fn eval_suzuki_one(
    tab: &SuzukiTable,
    t9: f64,
    l_ye_rho: f64,
) -> WeakRateEval {
    try_eval_suzuki_one(tab, t9, l_ye_rho).unwrap_or(WeakRateEval::ZERO)
}

/// Evaluates weak reaction rates for `(lhs_name, rhs_name)` at `(t9, ye_rho)`
/// using either `weaklib` (`use_suzuki = false`) or `Suzuki2016` (`use_suzuki = true`),
/// falling back to `weaklib` when `(log_t, l_ye_rho)` fails or lies outside the
/// `Suzuki2016` grid bounds (`eval_weak.f90:168-310`, `suzuki_tables.f90:144-155`).
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not
/// found, or [`RatesError::InvalidTableData`] if `log10(ye_rho)` or the
/// resulting interpolation/`Qneu` is non-finite (`eval_weak.f90:169,295,306`).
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

/// Evaluates the weak reaction `(lhs_name, rhs_name)` from `wtab` with full
/// upstream `do_eval_weaklib_reaction_info` checks (`eval_weak.f90:168-310`):
/// rejects non-finite `log10(ye_rho)` without clamping `ye_rho`, falls back to
/// `weaklib` when `Suzuki2016` interpolation fails (`eval_weak.f90:258-267`),
/// and zeros `Qneu` when `lambda < 1e-30` (`eval_weak.f90:289-293`).
///
/// # Errors
/// Returns [`RatesError::InvalidTableData`] if `log10(ye_rho)` is non-finite,
/// table bounds/grid are invalid, or `Qneu` is non-finite.
pub fn try_eval_weak_reaction_with_table(
    wtab: &WeakTable,
    lhs_name: &str,
    rhs_name: &str,
    t9_in: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> Result<WeakRateEval, RatesError> {
    let l_ye_rho_raw = spyres_math::log10(ye_rho);
    if is_bad(l_ye_rho_raw) {
        return Err(RatesError::InvalidTableData(format!(
            "non-finite log10(ye_rho)={l_ye_rho_raw} for '{lhs_name} -> {rhs_name}' \
             (ye_rho={ye_rho})"
        )));
    }
    if wtab.t9s.len() < 2 || wtab.lyerhos.len() < 2 {
        return Err(RatesError::InvalidTableData(format!(
            "weak table '{lhs_name} -> {rhs_name}' has insufficient grid points"
        )));
    }
    let cat = RatesCatalog::builtin();
    let t9 = clamp_table_axis(t9_in, wtab.t9s[0], wtab.t9s[wtab.t9s.len() - 1]);
    let l_ye_rho = clamp_table_axis(
        l_ye_rho_raw,
        wtab.lyerhos[0],
        wtab.lyerhos[wtab.lyerhos.len() - 1],
    );
    if use_suzuki {
        if let Some(stab) = cat.suzuki_by_pair(lhs_name, rhs_name) {
            if let Ok(mut ev) = try_eval_suzuki_one(stab, t9, l_ye_rho) {
                if ev.lambda < 1.0e-30 {
                    ev.qneu = 0.0;
                    ev.dqneu_dln_t = 0.0;
                    ev.dqneu_dln_rho = 0.0;
                }
                if is_bad(ev.qneu) {
                    return Err(RatesError::InvalidTableData(format!(
                        "non-finite Suzuki Qneu={} for '{lhs_name} -> {rhs_name}'",
                        ev.qneu
                    )));
                }
                return Ok(ev);
            }
        }
    }
    try_eval_weaklib_one(wtab, t9, l_ye_rho)
}

/// Evaluates the weak reaction `(lhs_name, rhs_name)` from `wtab`
/// (compatibility wrapper returning [`WeakRateEval::ZERO`] on error; prefer
/// [`try_eval_weak_reaction_with_table`]).
#[must_use]
pub fn eval_weak_reaction_with_table(
    wtab: &WeakTable,
    lhs_name: &str,
    rhs_name: &str,
    t9_in: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> WeakRateEval {
    try_eval_weak_reaction_with_table(
        wtab, lhs_name, rhs_name, t9_in, ye_rho, use_suzuki,
    )
    .unwrap_or(WeakRateEval::ZERO)
}
