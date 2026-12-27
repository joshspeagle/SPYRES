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

/// The rate-table intervals on which a reaction's cubic is identically
/// zero (#2228): all four coefficients are `+0.0`, and the reaction's `Ye`
/// exponent is one `raw_rates` accepts.
///
/// On such an interval, for `dt` finite, every partial sum of the cubic
/// and of its derivative starts from `+0.0` and adds `+0.0` or `-0.0`
/// (`dt * +0.0`), which is `+0.0` in round-to-nearest. The rate is then
/// `+0.0 * d`, its `T` partial `+0.0 * d / (T ln 10)` and its density
/// partial `+0.0 * dd / d`, all `+0.0` when the density-and-`Ye` factor
/// `d` is finite and positive, `dd` finite and `T` finite and positive,
/// which `zero_skip_applies` and a finite `dt` check once per zone. Only the
/// rate factor is then applied, as in the full formula.
#[derive(Debug, Clone)]
pub(crate) struct ZeroIntervals {
    n: usize,
    /// `zero[k * n + i]`: reaction `i` is identically zero on interval `k`.
    zero: Vec<bool>,
}

impl ZeroIntervals {
    /// The zero intervals of `g`'s rate tables.
    pub(crate) fn new(g: &NetGeneralInfo) -> Self {
        let n = g.reactions.len();
        let nk = g.rattab_splines.iter().map(|s| s.len()).min().unwrap_or(0);
        let mut zero = vec![false; nk * n];
        for (i, (rxn, sp)) in
            g.reactions.iter().zip(&g.rattab_splines).enumerate()
        {
            if rxn.ye_exp > 2 {
                continue;
            }
            for k in 0..nk {
                zero[k * n + i] = sp[k].iter().all(|c| c.to_bits() == 0);
            }
        }
        Self { n, zero }
    }

    fn get(&self, k: usize, i: usize) -> bool {
        self.zero.get(k * self.n + i).copied().unwrap_or(false)
    }
}

/// Whether the zero-interval skip keeps every output bit at this zone:
/// `Ye` in `[1e-30, 1e30]`, `rho` in `[1e-60, 1e60]` and `T` finite and
/// positive, so that `d = Ye^a rho^b` (`a <= 2`, `b <= 4`) lies in
/// `[1e-300, 1e300]`, `dd = b d / rho` is finite and `T ln 10` is finite
/// and positive.
fn zero_skip_applies(ye: f64, btemp: f64, bden: f64) -> bool {
    (1.0e-30..=1.0e30).contains(&ye)
        && (1.0e-60..=1.0e60).contains(&bden)
        && btemp > 0.0
        && btemp < f64::INFINITY
}

/// What a cached set of raw rates was formed at: the bits of `log10 T`,
/// `T`, `rho` and the table cap, and whether the zero-interval skip
/// applied. The zero intervals are fixed per network, and a workspace
/// serves one network, so whether the skip applied is enough to key them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RawKey {
    bits: [u64; 4],
    zeros: bool,
}

/// The raw rates of the last full call, reused while `T`, `rho` and the
/// rate factors stay the same (#2228), as they do through the burn of one
/// cell: only the reactions with a `Ye` factor are formed again.
#[derive(Debug, Clone, Default)]
pub(crate) struct RawCache {
    key: Option<RawKey>,
    fac: Vec<f64>,
    rate: Vec<f64>,
    rate_dt: Vec<f64>,
    rate_drho: Vec<f64>,
}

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
    cap_logt: f64,
    rate_factors: &[f64],
    rate_raw: &mut [f64],
    rate_raw_dt: &mut [f64],
    rate_raw_drho: &mut [f64],
    zeros: Option<&ZeroIntervals>,
    cache: Option<&mut RawCache>,
) -> Result<(), String> {
    let reactions = &g.reactions;
    let splines = &g.rattab_splines;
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
    let zeros = zeros.filter(|_| {
        nrattab > 1 && dt.is_finite() && zero_skip_applies(ye, btemp, bden)
    });
    // The per-cell cache (#2228): every reaction without a `Ye` factor
    // gives the same three outputs at the same `T`, `rho`, rate factors
    // and zero-skip choice, so on a hit only the `Ye`-dependent reactions
    // are formed again, by the same loop body; the outputs are those of a
    // full call bit for bit.
    let key = RawKey {
        bits: [
            log_t_in.to_bits(),
            btemp.to_bits(),
            bden.to_bits(),
            cap_logt.to_bits(),
        ],
        zeros: zeros.is_some(),
    };
    let hit = cache.as_ref().is_some_and(|c| {
        c.key == Some(key)
            && c.rate.len() == n
            && c.fac
                .iter()
                .zip(rate_factors)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    });
    if hit {
        let c = cache.as_deref().expect("hit implies a cache");
        rate_raw[..n].copy_from_slice(&c.rate);
        rate_raw_dt[..n].copy_from_slice(&c.rate_dt);
        rate_raw_drho[..n].copy_from_slice(&c.rate_drho);
    }
    for (i, rxn) in reactions.iter().enumerate() {
        if hit && rxn.ye_exp == 0 {
            continue;
        }
        if let Some(z) = zeros {
            if z.get(k, i) {
                let fac = rate_factors[i];
                rate_raw[i] = 0.0 * fac;
                rate_raw_dt[i] =
                    if logtemp >= cap_logt { 0.0 } else { 0.0 * fac };
                rate_raw_drho[i] = 0.0 * fac;
                continue;
            }
        }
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
    if let Some(c) = cache {
        if !hit {
            c.key = Some(key);
            c.fac.clear();
            c.fac.extend_from_slice(&rate_factors[..n]);
            c.rate.clear();
            c.rate.extend_from_slice(&rate_raw[..n]);
            c.rate_dt.clear();
            c.rate_dt.extend_from_slice(&rate_raw_dt[..n]);
            c.rate_drho.clear();
            c.rate_drho.extend_from_slice(&rate_raw_drho[..n]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `raw_rates`, with and without the zero-interval skip, gives the
    /// frozen `eval_raw_rates_from_tables` bit for bit on a grid of
    /// `log T` through every table node (one ulp either side) and of
    /// density and `Ye`, for `approx21_cr60_plus_co56.net`.
    #[test]
    fn raw_rates_with_zero_interval_skip_match_the_frozen_tables_bit_for_bit() {
        let g =
            NetGeneralInfo::from_name("approx21_cr60_plus_co56.net").unwrap();
        let z = ZeroIntervals::new(&g);
        let n = g.num_reactions;
        assert!(z.zero.iter().any(|&b| b), "no zero interval to test");
        let grid = global_logttab();
        let mut lts = Vec::new();
        for &x in grid.iter().filter(|&&x| (6.0..=9.9).contains(&x)) {
            lts.extend([
                f64::from_bits(x.to_bits() - 1),
                x,
                f64::from_bits(x.to_bits() + 1),
            ]);
        }
        let fac = vec![1.0; n];
        let (mut a, mut at, mut ar) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut b, mut bt, mut br) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut skipped = 0usize;
        let mut caches = [RawCache::default(), RawCache::default()];
        for &lt in &lts {
            let t = spyres_math::pow(10.0, lt);
            for lr in [-3.0, 0.0, 1.7, 4.0, 6.5, 9.0] {
                let rho = spyres_math::pow(10.0, lr);
                for ye in [0.43, 0.5, 0.87] {
                    g.eval_raw_rates_from_tables(
                        ye, lt, t, rho, &fac, &mut a, &mut at, &mut ar,
                    )
                    .unwrap();
                    for (j, zs) in [None, Some(&z)].into_iter().enumerate() {
                        // Uncached, then through a cache that the earlier
                        // `Ye` values at this `T` and `rho` filled.
                        for cached in [false, true] {
                            raw_rates(
                                &g,
                                ye,
                                lt,
                                t,
                                rho,
                                g.max_safe_logt_for_rates,
                                &fac,
                                &mut b,
                                &mut bt,
                                &mut br,
                                zs,
                                cached.then_some(&mut caches[j]),
                            )
                            .unwrap();
                            for i in 0..n {
                                assert_eq!(a[i].to_bits(), b[i].to_bits());
                                assert_eq!(at[i].to_bits(), bt[i].to_bits());
                                assert_eq!(ar[i].to_bits(), br[i].to_bits());
                            }
                        }
                    }
                    skipped += b.iter().filter(|v| v.to_bits() == 0).count();
                }
            }
        }
        assert!(skipped > 0);
    }

    /// `max_safe_logT_for_rates` reaches the tabulated path: for the
    /// default 10, a value inside the table (10.2) and one above its top
    /// (10.5, as 12M and 20M set), `raw_rates` with and without the
    /// zero-interval skip gives the frozen `eval_raw_rates_from_tables`
    /// with that value bit for bit, or the same error, on a `log T` grid
    /// from 9.95 past the table's top (10.30103), through every node with
    /// one ulp either side and through each cap.
    #[test]
    fn raw_rates_follow_the_frozen_tables_for_each_max_safe_logt() {
        for net in ["approx21_cr60_plus_co56.net", "basic.net"] {
            let g0 = NetGeneralInfo::from_name(net).unwrap();
            let z = ZeroIntervals::new(&g0);
            let n = g0.num_reactions;
            let fac = vec![1.0; n];
            for cap in [10.0, 10.2, 10.5] {
                let mut g = g0.clone();
                g.max_safe_logt_for_rates = cap;
                let mut lts = Vec::new();
                for &x in global_logttab()
                    .iter()
                    .filter(|&&x| (9.95..=10.31).contains(&x))
                    .chain([cap, 10.31, 10.4, 10.5].iter())
                {
                    lts.extend([
                        f64::from_bits(x.to_bits() - 1),
                        x,
                        f64::from_bits(x.to_bits() + 1),
                    ]);
                }
                let (mut a, mut at, mut ar) =
                    (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let (mut b, mut bt, mut br) =
                    (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let (mut ok, mut err) = (0usize, 0usize);
                for &lt in &lts {
                    let t = spyres_math::pow(10.0, lt);
                    for lr in [6.5, 9.0] {
                        let rho = spyres_math::pow(10.0, lr);
                        let fro = g.eval_raw_rates_from_tables(
                            0.46, lt, t, rho, &fac, &mut a, &mut at, &mut ar,
                        );
                        for zs in [None, Some(&z)] {
                            let ours = raw_rates(
                                &g0, 0.46, lt, t, rho, cap, &fac, &mut b,
                                &mut bt, &mut br, zs, None,
                            );
                            assert_eq!(
                                fro.is_ok(),
                                ours.is_ok(),
                                "{net} cap {cap} logT {lt}"
                            );
                            if fro.is_err() {
                                err += 1;
                                continue;
                            }
                            ok += 1;
                            for i in 0..n {
                                assert_eq!(a[i].to_bits(), b[i].to_bits());
                                assert_eq!(at[i].to_bits(), bt[i].to_bits());
                                assert_eq!(ar[i].to_bits(), br[i].to_bits());
                            }
                        }
                    }
                }
                assert!(ok > 0, "{net} cap {cap}: nothing compared");
                // Above the table's top the rates fail only when the cap
                // lets log T through.
                assert_eq!(err > 0, cap > RATTAB_THI, "{net} cap {cap}");
            }
        }
    }

    /// A cache filled at one set of rate factors is not reused at another
    /// at the same `T` and `rho`: the outputs follow the frozen tables with
    /// the new factors bit for bit.
    #[test]
    fn a_cache_filled_at_other_rate_factors_is_formed_again() {
        let g = NetGeneralInfo::from_name("basic.net").unwrap();
        let n = g.num_reactions;
        let (lt, rho, ye) = (8.9, 1.0e5, 0.5);
        let t = spyres_math::pow(10.0, lt);
        let mut c = RawCache::default();
        let (mut a, mut at, mut ar) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut b, mut bt, mut br) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let cap = g.max_safe_logt_for_rates;
        for f in [1.0, 0.5, 1.0] {
            let fac = vec![f; n];
            g.eval_raw_rates_from_tables(
                ye, lt, t, rho, &fac, &mut a, &mut at, &mut ar,
            )
            .unwrap();
            raw_rates(
                &g,
                ye,
                lt,
                t,
                rho,
                cap,
                &fac,
                &mut b,
                &mut bt,
                &mut br,
                None,
                Some(&mut c),
            )
            .unwrap();
            for i in 0..n {
                assert_eq!(a[i].to_bits(), b[i].to_bits());
                assert_eq!(at[i].to_bits(), bt[i].to_bits());
                assert_eq!(ar[i].to_bits(), br[i].to_bits());
            }
        }
    }
}
