// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `use_3a_fl87` (`star_job`, `star/private/net.f90:685`): triple
//! alpha from Fushiki and Lamb (1987) in place of the network's rate, in
//! the general network (`do_FL_3alf`, `net/private/net_derivs.f90:1749`,
//! `:1785-1829`) and in `approx21` (`approx21_special_reactions`,
//! `net/private/net_eval.f90:360`), against the frozen engine with the
//! switch on; in every evaluation path of the compiled network; and off,
//! bit-identical to a network that never had it.

#![allow(clippy::float_cmp, clippy::similar_names)]

use std::sync::Arc;

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_math::Quad;
use spyres_net::{
    eval_net_with_work, net_get, with_thread_local_work, NetGeneralInfo,
    NetWorkOutputs, NUM_RVS,
};
use spyres_next_engine::micro::{BatchKey, NetOut, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_net::a21::{A21Balance, Semantics};
use spyres_next_net::a21net::A21Net;
use spyres_next_net::net::{CompiledNet, Semantics as NetSemantics};
use spyres_next_net::provider::{CompiledNetwork, EpsOnly, NetHints, ZoneNet};
use spyres_next_net::split_burn::{NeuLoss, SplitBurnControls, SplitBurner};
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_rates::ScreeningMode;

/// A state of `net_name`: mass fractions by name (the rest `1e-10`),
/// `log10 T`, `log10 rho`, and the composition's `abar`, `zbar`, `z2bar`,
/// `ye`.
struct State {
    x: Vec<f64>,
    lt: f64,
    lr: f64,
    c: [f64; 4],
}

fn state(net_name: &str, mix: &[(&str, f64)], lt: f64, lr: f64) -> State {
    let g = NetGeneralInfo::from_name(net_name).unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let mut x = vec![1e-10; names.len()];
    for (s, v) in mix {
        x[names.iter().position(|n| n == s).unwrap()] = *v;
    }
    let sum: f64 = x.iter().sum();
    let x: Vec<f64> = x.iter().map(|v| v / sum).collect();
    let c = get_composition_info(cat, &g.chem_id, &x, true).unwrap();
    State {
        x,
        lt,
        lr,
        c: [c.abar, c.zbar, c.z2bar, c.ye],
    }
}

/// Helium-rich states from a cool dense shell (where the pycnonuclear and
/// screened terms of FL87 differ most from the network's rate) to hot
/// helium burning.
fn he_states(net_name: &str) -> Vec<State> {
    let he = [("he4", 0.95), ("c12", 0.03), ("o16", 0.02)];
    let mut v = Vec::new();
    for (lt, lr) in [(7.7, 7.0), (7.9, 6.5), (8.1, 4.0), (8.3, 3.0), (8.0, 7.5)]
    {
        v.push(state(net_name, &he, lt, lr));
    }
    v
}

fn rel(a: f64, b: f64, scale: f64) -> f64 {
    (a - b).abs() / scale.max(f64::MIN_POSITIVE)
}

fn maxabs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, a| m.max(a.abs()))
}

/// `basic.net` with FL87 against the frozen `net_get` with the switch on:
/// `eps` and its `T`, `rho` partials, `dX/dt` and its `T` partial, the
/// Jacobian and `d eps / dX`, to `1e-12` of the largest entry (the bound
/// of `compiled_vs_frozen.rs`; the frozen engine sums in quad precision).
#[test]
fn the_general_network_with_fl87_matches_the_frozen_network_with_it() {
    let g0 = NetGeneralInfo::from_name("basic.net").unwrap();
    let mut g1 = g0.clone();
    g1.use_3a_fl87 = true;
    // `Frozen` semantics: the frozen engine's partials (the `Consistent`
    // default adds the pp-chain split's, `fd_derivatives.rs`).
    let fz = NetSemantics::Frozen;
    let mut cn = CompiledNet::compile_with::<Exact>(&g0, fz).unwrap();
    cn.set_use_3a_fl87(true).unwrap();
    // A network loaded with the switch on compiles to the same programs.
    let cn1 = CompiledNet::compile_with::<Exact>(&g1, fz).unwrap();
    let plain = CompiledNet::compile_with::<Exact>(&g0, fz).unwrap();
    let rf = vec![1.0; g0.num_reactions];
    let (mut ws, mut ws1, mut wp) =
        (cn.workspace(), cn1.workspace(), plain.workspace());
    for s in he_states("basic.net") {
        let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
        let [abar, zbar, z2bar, ye] = s.c;
        let f = net_get(
            &g1,
            false,
            &s.x,
            t,
            s.lt,
            rho,
            s.lr,
            abar,
            zbar,
            z2bar,
            ye,
            0.0,
            0.0,
            0.0,
            &rf,
            1.0,
            ScreeningMode::Chugunov,
        )
        .unwrap();
        for (net, w) in [(&cn, &mut ws), (&cn1, &mut ws1), (&plain, &mut wp)] {
            net.eval::<Exact>(
                w, &s.x, t, s.lt, rho, s.lr, abar, zbar, z2bar, ye, [0.0; 3],
                &rf,
            )
            .unwrap();
        }
        assert_eq!(format!("{:?}", ws.out), format!("{:?}", ws1.out));
        let o = &ws.out;
        let e = [
            f.eps_nuc.unwrap(),
            f.d_eps_nuc_dt.unwrap(),
            f.d_eps_nuc_drho.unwrap(),
        ];
        let at = format!("log T {} log rho {}", s.lt, s.lr);
        assert!(rel(o.eps_nuc, e[0], e[0].abs()) <= 1e-12, "eps {at}");
        assert!(rel(o.d_eps_nuc_dt, e[1], e[1].abs()) <= 1e-12, "eps_T {at}");
        assert!(
            rel(o.d_eps_nuc_drho, e[2], e[2].abs()) <= 1e-12,
            "eps_r {at}"
        );
        for (mine, fro) in [
            (&o.dxdt, f.dxdt.as_ref().unwrap()),
            (&o.d_dxdt_dt, f.d_dxdt_dt.as_ref().unwrap()),
            (&o.d_dxdt_drho, f.d_dxdt_drho.as_ref().unwrap()),
            (&o.d_dxdt_dx, f.d_dxdt_dx.as_ref().unwrap()),
            (&o.d_eps_nuc_dx, f.d_eps_nuc_dx.as_ref().unwrap()),
        ] {
            let sc = maxabs(fro);
            for (a, b) in mine.iter().zip(fro.iter()) {
                assert!(rel(*a, *b, sc) <= 1e-12, "{at}: {a:e} vs {b:e}");
            }
        }
        // The switch acts: FL87 is not the network's rate here.
        assert!(o.eps_nuc != wp.out.eps_nuc, "{at}");
    }
}

/// `approx21.net` with FL87 against the frozen evaluation with the switch
/// on (`Frozen` semantics), to `1e-13` of the largest entry of each
/// output (`a21_contract.rs` holds the network without the switch to
/// `2e-14` of the gross flux).
#[test]
fn approx21_with_fl87_matches_the_frozen_approx21_with_it() {
    let g = NetGeneralInfo::from_name("approx21.net").unwrap();
    let rf = vec![1.0; g.num_reactions];
    let ns = g.num_isos;
    // The frozen results first: its first call sets the approx21 positions
    // the compiled network reads (as `a21_contract.rs` does).
    let states = he_states("approx21.net");
    let frozen: Vec<_> = states
        .iter()
        .map(|s| {
            let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
            let [abar, zbar, z2bar, ye] = s.c;
            with_thread_local_work(&g, |w| {
                let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
                let r = eval_net_with_work(
                    &g,
                    w,
                    &mut dydt[..ns],
                    false,
                    &s.x,
                    t,
                    s.lt,
                    rho,
                    s.lr,
                    abar,
                    zbar,
                    z2bar,
                    ye,
                    0.0,
                    0.0,
                    0.0,
                    &rf,
                    1.0,
                    ScreeningMode::Chugunov,
                    true,
                    false,
                )
                .unwrap();
                let NetWorkOutputs::DirectCgs {
                    dxdt, d_dxdt_dx, ..
                } = w.outputs()
                else {
                    panic!("molar outputs")
                };
                (
                    [r.0, r.1.unwrap(), r.2.unwrap()],
                    dxdt.to_vec(),
                    d_dxdt_dx.unwrap().to_vec(),
                )
            })
        })
        .collect();
    let mut n = A21Net::compile_with::<Exact>(
        &g,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .unwrap();
    n.set_use_3a_fl87(true);
    let plain = A21Net::compile_with::<Exact>(
        &g,
        Semantics::Frozen,
        A21Balance::AsMesa,
    )
    .unwrap();
    let (mut ws, mut wp) = (n.workspace(), plain.workspace());
    for (s, (eps, dxdt, ddx)) in states.iter().zip(frozen) {
        let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
        let [abar, zbar, _, ye] = s.c;
        for (net, w) in [(&n, &mut ws), (&plain, &mut wp)] {
            net.eval::<Exact>(
                w, &s.x, t, s.lt, rho, abar, zbar, ye, [0.0; 3], &rf,
            )
            .unwrap();
        }
        let at = format!("log T {} log rho {}", s.lt, s.lr);
        assert!(
            rel(ws.eps_nuc, eps[0], eps[0].abs()) <= 1e-13,
            "eps {at}: {:e} vs {:e}",
            ws.eps_nuc,
            eps[0]
        );
        assert!(
            rel(ws.d_eps_nuc_dt, eps[1], eps[1].abs()) <= 1e-13,
            "eps_T {at}: {:e} vs {:e}",
            ws.d_eps_nuc_dt,
            eps[1]
        );
        assert!(
            rel(ws.d_eps_nuc_drho, eps[2], eps[2].abs()) <= 1e-13,
            "{at}"
        );
        let sc = maxabs(&dxdt);
        for (a, b) in ws.dxdt.iter().zip(&dxdt) {
            assert!(rel(*a, *b, sc) <= 1e-13, "dxdt {at}");
        }
        let sc = maxabs(&ddx);
        for (a, b) in ws.d_dxdt_dx.iter().zip(&ddx) {
            assert!(rel(*a, *b, sc) <= 1e-13, "jac {at}");
        }
        assert!(ws.eps_nuc != wp.eps_nuc, "{at}");
    }
}

fn zone(net: &CompiledNetwork, s: &State, path: u8) -> ZoneNet {
    let (lr, lt) = (
        s.lr * std::f64::consts::LN_10,
        s.lt * std::f64::consts::LN_10,
    );
    let [abar, zbar, ..] = s.c;
    let mut ws = net.workspace();
    let mut out = ZoneNet::default();
    let eta = [0.0; 3];
    match path {
        0 => net.eval_zone::<Exact>(
            &mut ws, &s.x, lr, lt, abar, zbar, eta, &mut out,
        ),
        1 => net.eval_zone_rates::<Exact>(
            &mut ws, &s.x, lr, lt, abar, zbar, eta, &mut out,
        ),
        _ => net.eval_zone_compose::<Exact>(
            &mut ws, &s.x, lr, lt, abar, zbar, eta, &mut out,
        ),
    }
    .unwrap();
    out
}

fn batch(net: CompiledNetwork, s: &State) -> (NetOut, NetOut) {
    let mut xs = SpeciesMajor::zeros(s.x.len(), 1);
    for (k, v) in s.x.iter().enumerate() {
        xs.set(k, 0, *v);
    }
    let b = ThermoBatch {
        first_zone: 0,
        ln_rho: vec![s.lr * std::f64::consts::LN_10],
        ln_t: vec![s.lt * std::f64::consts::LN_10],
        abar: vec![s.c[0]],
        zbar: vec![s.c[1]],
        x: xs,
        eta: vec![[0.0; 3]],
    };
    let net = Arc::new(net);
    let mut full = NetOut::default();
    Provider::<Exact>::eval_batch(
        &*net,
        BatchKey::new(1, 0),
        &b,
        &mut full,
        &mut NetHints::default(),
        &mut CostCounters::default(),
    )
    .unwrap();
    let mut eps = NetOut::default();
    Provider::<Exact>::eval_batch(
        &EpsOnly(net),
        BatchKey::new(1, 0),
        &b,
        &mut eps,
        &mut NetHints::default(),
        &mut CostCounters::default(),
    )
    .unwrap();
    (full, eps)
}

fn net(name: &str, fl87: Option<bool>) -> CompiledNetwork {
    let mut n = CompiledNetwork::from_name(name).unwrap();
    if let Some(on) = fl87 {
        n.set_use_3a_fl87(on).unwrap();
    }
    n
}

/// Every path of the compiled network takes the switch (the zone paths,
/// the batch and energy-only providers, the split burn), on both kinds of
/// network; switched on and off again, every output keeps the bits of a
/// network that never had it.
#[test]
fn every_path_takes_the_switch_and_off_keeps_the_bits() {
    for name in ["basic.net", "approx21.net"] {
        let s = &he_states(name)[3];
        let (plain, on, off) = (net(name, None), net(name, Some(true)), {
            let mut n = net(name, Some(true));
            n.set_use_3a_fl87(false).unwrap();
            n
        });
        for path in 0..3 {
            let p = zone(&plain, s, path);
            assert_eq!(
                format!("{p:?}"),
                format!("{:?}", zone(&off, s, path)),
                "{name} path {path}"
            );
            let o = zone(&on, s, path);
            assert!(
                o.eps_nuc != p.eps_nuc,
                "{name} path {path}: {} vs {}",
                o.eps_nuc,
                p.eps_nuc
            );
        }
        let (fp, ep) = batch(net(name, None), s);
        let (fo, eo) = batch(
            {
                let mut n = net(name, Some(true));
                n.set_use_3a_fl87(false).unwrap();
                n
            },
            s,
        );
        assert_eq!(format!("{fp:?}"), format!("{fo:?}"), "{name}");
        assert_eq!(format!("{ep:?}"), format!("{eo:?}"), "{name}");
        let (fn_, en) = batch(net(name, Some(true)), s);
        assert!(fn_.eps_nuc.val[0] != fp.eps_nuc.val[0], "{name}");
        assert_eq!(fn_.eps_nuc.val[0].to_bits(), en.eps_nuc.val[0].to_bits());

        let ctl = SplitBurnControls {
            eps: 1e-5,
            odescal: 1e-5,
            max_steps: 250,
        };
        let burn = |n: CompiledNetwork| {
            SplitBurner::new(Arc::new(n))
                .unwrap()
                .burn(
                    &s.x,
                    s.lt * std::f64::consts::LN_10,
                    s.lr * std::f64::consts::LN_10,
                    1e9,
                    &ctl,
                    None,
                    NeuLoss::LastEval,
                )
                .unwrap()
        };
        let bp = burn(net(name, None));
        let bo = burn({
            let mut n = net(name, Some(true));
            n.set_use_3a_fl87(false).unwrap();
            n
        });
        assert_eq!(format!("{bp:?}"), format!("{bo:?}"), "{name}");
        let bn = burn(net(name, Some(true)));
        assert!(bn.cell.avg_eps_nuc != bp.cell.avg_eps_nuc, "{name}");
    }
}

/// With almost no helium (`Y < 1e-50`) the FL87 rate is `0`
/// (`net_derivs.f90:1794-1798`): no triple-alpha energy.
#[test]
fn without_helium_the_fl87_rate_is_zero() {
    let g = NetGeneralInfo::from_name("basic.net").unwrap();
    let mut cn = CompiledNet::compile::<Exact>(&g).unwrap();
    cn.set_use_3a_fl87(true).unwrap();
    let mut s = state("basic.net", &[("c12", 0.5), ("o16", 0.5)], 8.3, 5.0);
    let he = NetGeneralInfo::from_name("basic.net").unwrap().net_iso[7] - 1;
    s.x[he] = 0.0;
    let (t, rho) = (Exact::pow(10.0, s.lt), Exact::pow(10.0, s.lr));
    let [abar, zbar, z2bar, ye] = s.c;
    let rf = vec![1.0; g.num_reactions];
    let mut ws = cn.workspace();
    cn.eval::<Exact>(
        &mut ws, &s.x, t, s.lt, rho, s.lr, abar, zbar, z2bar, ye, [0.0; 3], &rf,
    )
    .unwrap();
    let i3a = g
        .reactions
        .iter()
        .position(|r| r.name == "r_he4_he4_he4_to_c12")
        .unwrap();
    assert_eq!(cn.screened(&ws)[i3a].to_bits(), 0);
}
