// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `eps_nuc_factor` and `dxdt_nuc_factor` on a network's outputs
//! ([`CompiledNetwork::set_output_factors`], `star/private/net.f90:59`,
//! `:180`, `:365-379`).

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::NetGeneralInfo;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_num::{Exact, MathPolicy};

/// A hydrogen-burning state of `basic.net` (`ln rho`, `ln T`, `x`, `abar`,
/// `zbar`) where every output is non-zero.
fn state(net_name: &str) -> (f64, f64, Vec<f64>, f64, f64) {
    let g = NetGeneralInfo::from_name(net_name).unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let mut x = vec![1e-6; names.len()];
    for (s, v) in [("h1", 0.7), ("he4", 0.28), ("c12", 3e-3), ("n14", 4e-3)] {
        if let Some(k) = names.iter().position(|n| n == s) {
            x[k] = v;
        }
    }
    let sum: f64 = x.iter().sum();
    let x: Vec<f64> = x.iter().map(|v| v / sum).collect();
    let c = get_composition_info(cat, &g.chem_id, &x, true).unwrap();
    (Exact::ln(2.0) * 6.0, Exact::ln(2.5e7), x, c.abar, c.zbar)
}

fn eval(net: &CompiledNetwork, rates: bool) -> ZoneNet {
    let (lr, lt, x, abar, zbar) = state("basic.net");
    let mut ws = net.workspace();
    let mut out = ZoneNet::default();
    if rates {
        net.eval_zone_rates::<Exact>(
            &mut ws, &x, lr, lt, abar, zbar, [0.0; 3], &mut out,
        )
        .unwrap();
    } else {
        net.eval_zone::<Exact>(
            &mut ws, &x, lr, lt, abar, zbar, [0.0; 3], &mut out,
        )
        .unwrap();
    }
    out
}

fn with(eps: f64, dxdt: f64) -> CompiledNetwork {
    let mut net = CompiledNetwork::from_name("basic.net").unwrap();
    net.set_output_factors(eps, dxdt);
    net
}

/// Factors of `1` set explicitly give the default network's bits.
#[test]
fn unit_factors_give_the_default_networks_bits() {
    let a = eval(&CompiledNetwork::from_name("basic.net").unwrap(), false);
    let b = eval(&with(1.0, 1.0), false);
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
}

/// `eps_nuc_factor` multiplies `eps_nuc`, its partials and the categories
/// and leaves `dY/dt` and the reaction neutrino loss as they are; the
/// right-hand-side evaluation gives the same bits.
#[test]
fn eps_nuc_factor_scales_only_the_energy_outputs() {
    let base = eval(&CompiledNetwork::from_name("basic.net").unwrap(), false);
    assert!(base.eps_nuc != 0.0 && base.dydt.iter().any(|v| *v != 0.0));
    let f = 0.5;
    let s = eval(&with(f, 1.0), false);
    assert_eq!(s.eps_nuc.to_bits(), (base.eps_nuc * f).to_bits());
    assert_eq!(s.d_eps_d_ln_t.to_bits(), (base.d_eps_d_ln_t * f).to_bits());
    assert_eq!(
        s.d_eps_d_ln_rho.to_bits(),
        (base.d_eps_d_ln_rho * f).to_bits()
    );
    for (a, b) in s.d_eps_dy.iter().zip(&base.d_eps_dy) {
        assert_eq!(a.to_bits(), (b * f).to_bits());
    }
    for (a, b) in s.cats.iter().zip(&base.cats) {
        assert_eq!(a.to_bits(), (b * f).to_bits());
    }
    assert_eq!(s.dydt, base.dydt);
    assert_eq!(s.jac, base.jac);
    assert_eq!(s.eps_neu_total.to_bits(), base.eps_neu_total.to_bits());
    let r = eval(&with(f, 1.0), true);
    assert_eq!(r.eps_nuc.to_bits(), s.eps_nuc.to_bits());
    assert_eq!(r.dydt, s.dydt);
}

/// `dxdt_nuc_factor` multiplies `dY/dt`, its partials and the Jacobian and
/// leaves the energy outputs as they are.
#[test]
fn dxdt_nuc_factor_scales_only_the_abundance_rates() {
    let base = eval(&CompiledNetwork::from_name("basic.net").unwrap(), false);
    let f = 0.5;
    let s = eval(&with(1.0, f), false);
    assert_eq!(s.eps_nuc.to_bits(), base.eps_nuc.to_bits());
    assert_eq!(s.cats, base.cats);
    for (a, b) in s
        .dydt
        .iter()
        .chain(&s.jac)
        .chain(&s.d_dydt_d_ln_t)
        .chain(&s.d_dydt_d_ln_rho)
        .zip(
            base.dydt
                .iter()
                .chain(&base.jac)
                .chain(&base.d_dydt_d_ln_t)
                .chain(&base.d_dydt_d_ln_rho),
        )
    {
        assert_eq!(a.to_bits(), (b * f).to_bits());
    }
    let r = eval(&with(1.0, f), true);
    assert_eq!(r.dydt, s.dydt);
}

/// With both factors `0` every output is `0`, the reaction neutrino loss
/// included, as MESA's skipped network leaves them (`net.f90:59-76`).
#[test]
fn both_factors_zero_skip_the_network() {
    for rates in [false, true] {
        let s = eval(&with(0.0, 0.0), rates);
        assert_eq!(s.eps_nuc.to_bits(), 0);
        assert_eq!(s.eps_neu_total.to_bits(), 0);
        assert!(s.dydt.iter().all(|v| v.to_bits() == 0));
        if !rates {
            assert_eq!([s.d_eps_d_ln_t, s.d_eps_d_ln_rho], [0.0, 0.0]);
            assert!(s.cats.iter().all(|v| v.to_bits() == 0));
            assert!(s.jac.iter().all(|v| v.to_bits() == 0));
            assert!(s
                .d_eps_dy
                .iter()
                .chain(&s.d_eps_neu_dy)
                .chain(&s.d_dydt_d_ln_t)
                .chain(&s.d_dydt_d_ln_rho)
                .all(|v| v.to_bits() == 0));
        }
    }
}
