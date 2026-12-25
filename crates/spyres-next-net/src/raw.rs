// SPDX-License-Identifier: GPL-3.0-or-later
//! Raw (unscreened) rates from the rate tables without allocation.
//!
//! The same arithmetic, in the same order, as the frozen
//! `NetGeneralInfo::eval_raw_rates_from_tables` (`do_get_raw_rates`,
//! `rates/private/rates_support.f90:33-179`), with the per-reaction
//! density and `Ye` factors formed inside the loop instead of in two
//! scratch vectors per call (`#2228`). Error cases return the frozen
//! function's errors (as text); their order differs only in which error
//! is reported first when there are several.

use spyres_const::LN10;
use spyres_net::rate_cache::{
    global_logttab, warn_rates_for_high_temp, MAX_SAFE_RATE_FOR_ANY_TEMP,
};
use spyres_net::{NetGeneralInfo, RATTAB_THI, RATTAB_TLO, RATTAB_TSTP};

/// Raw rates `rate`, `d rate / dT` and `d rate / d rho` of every reaction of
/// `g`, at `log10 T = log_t_in`, `T = btemp` (K), `rho = bden` (g cm^-3).
///
/// # Errors
/// As the frozen function: `log T` above the table, a rate factor above
/// `max_safe_rate_for_any_temp`, a `Ye` exponent outside 0-2, too few rate
/// factors or an empty grid.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
pub(crate) fn raw_rates(
    g: &NetGeneralInfo,
    ye: f64,
    log_t_in: f64,
    btemp: f64,
    bden: f64,
    rate_factors: &[f64],
    rate_raw: &mut [f64],
    rate_raw_dt: &mut [f64],
    rate_raw_drho: &mut [f64],
) -> Result<(), String> {
    let reactions = &g.reactions;
    let splines = &g.rattab_splines;
    let cap_logt = g.max_safe_logt_for_rates;
    let logttab = global_logttab();
    let n = reactions.len();
    if logttab.is_empty() {
        return Err("empty rate temperature grid".into());
    }
    if rate_factors.len() < n {
        return Err(format!(
            "{} rate factors for {n} reactions",
            rate_factors.len()
        ));
    }
    if let Some(i) =
        (0..n).find(|&i| rate_factors[i] > MAX_SAFE_RATE_FOR_ANY_TEMP)
    {
        return Err(format!(
            "Rate has exceeded any sensible limit for a reaction rate: \
             rate_factors[{i}]={} > max_safe_rate_for_any_temp={} for '{}'",
            rate_factors[i], MAX_SAFE_RATE_FOR_ANY_TEMP, reactions[i].name
        ));
    }
    if warn_rates_for_high_temp() && log_t_in >= cap_logt {
        println!(
            "WARNING: evaluating rates with lgT={log_t_in:.6} which is above \
             lgT={cap_logt:.6}, rates have been truncated"
        );
    }
    let nrattab = logttab.len();
    let logtemp = if log_t_in >= cap_logt {
        cap_logt
    } else {
        log_t_in
    };
    // Bracket (the frozen search).
    let (k, dt, bt_ln10) = if nrattab > 1 {
        if logtemp > RATTAB_THI {
            return Err(format!(
                "logT={logtemp} exceeds RATTAB_THI={RATTAB_THI}"
            ));
        }
        let iat0 = ((logtemp - RATTAB_TLO) / RATTAB_TSTP) as isize + 1;
        let iat = iat0 - 1;
        let mut k = iat.clamp(1, (nrattab as isize) - 3) as usize;
        while logtemp < logttab[k] && k > 0 {
            k -= 1;
        }
        while logtemp > logttab[k + 1] && k + 1 < nrattab - 1 {
            k += 1;
        }
        (k, logtemp - logttab[k], btemp * LN10)
    } else {
        (0, 0.0, 0.0)
    };
    for (i, rxn) in reactions.iter().enumerate() {
        let mut d = match rxn.ye_exp {
            0 => 1.0,
            1 => ye,
            2 => ye * ye,
            other => {
                return Err(format!(
                    "reaction '{}' has Ye exponent {other} (#169)",
                    rxn.name
                ))
            }
        };
        let irho = rxn.rho_exp;
        match irho {
            1 => d *= bden,
            2 => d = (d * bden) * bden,
            3 => d = ((d * bden) * bden) * bden,
            4 => d = (((d * bden) * bden) * bden) * bden,
            _ => {}
        }
        let dd = f64::from(irho) * d / bden;
        let (r, rt);
        if nrattab > 1 {
            let c = &splines[i][k];
            r = (c[0] + dt * (c[1] + dt * (c[2] + dt * c[3]))) * d;
            rt = (c[1] + 2.0 * dt * (c[2] + 1.5 * dt * c[3])) * d / bt_ln10;
        } else {
            r = splines[i][0][0] * d;
            rt = 0.0;
        }
        let rr = r * dd / d;
        let fac = rate_factors[i];
        rate_raw[i] = r * fac;
        rate_raw_dt[i] = if logtemp >= cap_logt { 0.0 } else { rt * fac };
        rate_raw_drho[i] = rr * fac;
    }
    Ok(())
}
