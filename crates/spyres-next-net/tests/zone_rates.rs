// SPDX-License-Identifier: GPL-3.0-or-later
//! The right-hand-side evaluation of a network
//! ([`CompiledNetwork::eval_zone_rates`], #2228) against the full one.

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::NetGeneralInfo;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_num::{Exact, MathPolicy};

/// `eval_zone_rates` gives the `dY/dt`, `eps_nuc` and `eps_neu_total` bits
/// of `eval_zone` over `log T` from below the rate tables through every
/// table node up to `9.6`, six densities, each with its own electron
/// degeneracy `(eta, d/d ln T, d/d ln rho)`, and four compositions with
/// species at zero, at `1e-99` and burnt. Its workspace has just been used
/// by a full evaluation at the previous state, so nothing the full
/// evaluation leaves behind reaches the rates. The rates formed from the
/// caller's composition moments ([`CompiledNetwork::eval_zone_rates_pre`])
/// are the same bits.
fn rates_run<P: MathPolicy>(net_name: &str) {
    rates_run_with::<P>(net_name, [1.0, 1.0]);
}

/// As [`rates_run`], with the output factors `eps_nuc_factor` and
/// `dxdt_nuc_factor` set ([`CompiledNetwork::set_output_factors`]).
fn rates_run_with<P: MathPolicy>(net_name: &str, [fe, fx]: [f64; 2]) {
    let mut net = CompiledNetwork::from_name(net_name).unwrap();
    net.set_output_factors(fe, fx);
    let g = NetGeneralInfo::from_name(net_name).unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let ni = names.len();
    let mix = |floor: f64, m: &[(&str, f64)]| {
        let mut x = vec![floor; ni];
        for &(s, v) in m {
            if let Some(k) = names.iter().position(|n| n == s) {
                x[k] = v;
            }
        }
        let sum: f64 = x.iter().sum();
        x.iter().map(|v| v / sum).collect::<Vec<f64>>()
    };
    let xs = [
        mix(
            0.0,
            &[
                ("h1", 0.7),
                ("he3", 1e-5),
                ("he4", 0.28),
                ("c12", 2e-4),
                ("n14", 0.006),
                ("o16", 0.009),
                ("ne20", 0.002),
                ("mg24", 8e-4),
            ],
        ),
        mix(
            1e-99,
            &[("h1", 0.3), ("he4", 0.68), ("n14", 0.01), ("o16", 0.01)],
        ),
        mix(1e-99, &[("he4", 0.98), ("c12", 0.01), ("o16", 0.01)]),
        mix(1e-6, &[("o16", 0.6), ("ne20", 0.3), ("mg24", 0.1)]),
    ];
    let grid = spyres_net::rate_cache::global_logttab();
    let mut lts: Vec<f64> =
        (0..12).map(|i| 3.5 + 0.25 * f64::from(i)).collect();
    for &x in grid.iter().filter(|&&x| x <= 9.6) {
        lts.extend([
            f64::from_bits(x.to_bits() - 1),
            x,
            f64::from_bits(x.to_bits() + 1),
        ]);
    }
    let ln10 = core::f64::consts::LN_10;
    let (mut ws_full, mut ws_rates) = (net.workspace(), net.workspace());
    let (mut full, mut rates) = (ZoneNet::default(), ZoneNet::default());
    let mut ws_pre = net.workspace();
    let mut pre = ZoneNet::default();
    let mut prev: Option<(usize, f64, f64)> = None;
    let mut n = 0;
    for (ix, x) in xs.iter().enumerate() {
        let c = get_composition_info(cat, &g.chem_id, x, true).unwrap();
        for &lt in &lts {
            for (lr, eta) in [
                (-8.0, [0.0; 3]),
                (-1.0, [-6.0, -1.5, 1.0]),
                (1.5, [0.0; 3]),
                (5.5, [2.5, -3.0, 1.3]),
                (8.0, [35.0, -36.0, 11.0]),
                (9.7, [120.0, -119.0, 40.0]),
            ] {
                let (lnr, lnt) = (lr * ln10, lt * ln10);
                if let Some((px, plnr, plnt)) = prev {
                    let pc =
                        get_composition_info(cat, &g.chem_id, &xs[px], true)
                            .unwrap();
                    net.eval_zone::<P>(
                        &mut ws_rates,
                        &xs[px],
                        plnr,
                        plnt,
                        pc.abar,
                        pc.zbar,
                        [0.0; 3],
                        &mut rates,
                    )
                    .unwrap();
                }
                prev = Some((ix, lnr, lnt));
                net.eval_zone::<P>(
                    &mut ws_full,
                    x,
                    lnr,
                    lnt,
                    c.abar,
                    c.zbar,
                    eta,
                    &mut full,
                )
                .unwrap();
                net.eval_zone_rates_pre::<P>(
                    &mut ws_pre,
                    x,
                    lnr,
                    lnt,
                    c.abar,
                    c.zbar,
                    eta,
                    Some((c.z2bar, c.ye)),
                    &mut pre,
                )
                .unwrap();
                net.eval_zone_rates::<P>(
                    &mut ws_rates,
                    x,
                    lnr,
                    lnt,
                    c.abar,
                    c.zbar,
                    eta,
                    &mut rates,
                )
                .unwrap();
                let at = format!("{net_name} log T {lt} log rho {lr}");
                for (a, b) in [
                    (rates.eps_nuc, pre.eps_nuc),
                    (rates.eps_neu_total, pre.eps_neu_total),
                ]
                .into_iter()
                .chain(rates.dydt.iter().copied().zip(pre.dydt.iter().copied()))
                {
                    assert_eq!(a.to_bits(), b.to_bits(), "{at}: pre");
                }
                assert_eq!(
                    full.eps_nuc.to_bits(),
                    rates.eps_nuc.to_bits(),
                    "{at}"
                );
                assert_eq!(
                    full.eps_neu_total.to_bits(),
                    rates.eps_neu_total.to_bits(),
                    "{at}"
                );
                for i in 0..ni {
                    assert_eq!(
                        full.dydt[i].to_bits(),
                        rates.dydt[i].to_bits(),
                        "{at} species {i}"
                    );
                }
                n += 1;
            }
        }
    }
    assert!(n > 500, "{n} zones");
}

#[test]
fn rates_evaluation_matches_the_full_evaluation_bit_for_bit_on_approx21_exact()
{
    rates_run::<Exact>("approx21_cr60_plus_co56.net");
}

#[test]
fn rates_evaluation_matches_the_full_evaluation_bit_for_bit_on_approx21_fast() {
    rates_run::<spyres_next_num::Fast>("approx21_cr60_plus_co56.net");
}

#[test]
fn rates_evaluation_matches_the_full_evaluation_bit_for_bit_on_basic_net() {
    rates_run::<Exact>("basic.net");
}

#[test]
fn rates_evaluation_matches_the_full_evaluation_bit_for_bit_on_sagb_net() {
    rates_run::<Exact>("sagb_NeNa_MgAl.net");
}

/// With output factors set, the right-hand-side evaluation still gives the
/// full evaluation's bits (`star/private/net.f90:365-379`), on both kinds
/// of network and with both factors `0` (the network skipped,
/// `net.f90:59`).
#[test]
fn rates_evaluation_matches_the_full_evaluation_with_output_factors() {
    for net in ["approx21_cr60_plus_co56.net", "basic.net"] {
        for f in [[0.5, 0.5], [0.5, 1.0], [1.0, 0.0], [0.0, 0.0]] {
            rates_run_with::<Exact>(net, f);
        }
    }
}
