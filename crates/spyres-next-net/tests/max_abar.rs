// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `max_abar_for_burning`: a cell whose `abar` is above it is not
//! burned, with every network output `0`, the reaction neutrino loss
//! included (`star/private/net.f90:168-182`), in each evaluation path of
//! the compiled network, and in the split burn too, a departure from MESA
//! (#2384).

use std::sync::Arc;

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::NetGeneralInfo;
use spyres_next_engine::micro::{BatchKey, NetOut, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_net::provider::{
    CompiledNetwork, EpsOnly, NetHints, ZoneNet, MAX_ABAR_DEFAULT,
};
use spyres_next_net::split_burn::{NeuLoss, SplitBurnControls, SplitBurner};
use spyres_next_num::{CostCounters, Exact, MathPolicy};

/// A burning state of `net_name` (`ln rho`, `ln T`, `x`, `abar`, `zbar`)
/// from mass fractions by name.
fn state(
    net_name: &str,
    by_name: &[(&str, f64)],
    ln_rho: f64,
    ln_t: f64,
) -> (f64, f64, Vec<f64>, f64, f64) {
    let g = NetGeneralInfo::from_name(net_name).unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let names: Vec<String> = g
        .chem_id
        .iter()
        .map(|&c| cat.get_by_id(c).unwrap().name.clone())
        .collect();
    let mut x = vec![1e-6; names.len()];
    for (s, v) in by_name {
        let k = names.iter().position(|n| n == s).unwrap();
        x[k] = *v;
    }
    let sum: f64 = x.iter().sum();
    let x: Vec<f64> = x.iter().map(|v| v / sum).collect();
    let c = get_composition_info(cat, &g.chem_id, &x, true).unwrap();
    (ln_rho, ln_t, x, c.abar, c.zbar)
}

/// Hydrogen burning on `basic.net`, where every output is non-zero.
fn hydrogen() -> (f64, f64, Vec<f64>, f64, f64) {
    state(
        "basic.net",
        &[("h1", 0.7), ("he4", 0.28), ("c12", 3e-3), ("n14", 4e-3)],
        Exact::ln(2.0) * 6.0,
        Exact::ln(2.5e7),
    )
}

fn net_with(name: &str, max_abar: Option<f64>) -> CompiledNetwork {
    let mut net = CompiledNetwork::from_name(name).unwrap();
    if let Some(a) = max_abar {
        net.set_max_abar_for_burning(a);
    }
    net
}

/// The zone paths: full, right-hand side, composition solve.
fn zone(
    net: &CompiledNetwork,
    st: &(f64, f64, Vec<f64>, f64, f64),
    path: u8,
) -> ZoneNet {
    let (lr, lt, x, abar, zbar) = st;
    let mut ws = net.workspace();
    let mut out = ZoneNet::default();
    let eta = [0.0; 3];
    match path {
        0 => net.eval_zone::<Exact>(
            &mut ws, x, *lr, *lt, *abar, *zbar, eta, &mut out,
        ),
        1 => net.eval_zone_rates::<Exact>(
            &mut ws, x, *lr, *lt, *abar, *zbar, eta, &mut out,
        ),
        _ => net.eval_zone_compose::<Exact>(
            &mut ws, x, *lr, *lt, *abar, *zbar, eta, &mut out,
        ),
    }
    .unwrap();
    out
}

/// One zone through the batch provider and the energy-only provider.
fn batch(
    net: CompiledNetwork,
    st: &(f64, f64, Vec<f64>, f64, f64),
) -> (NetOut, NetOut) {
    let (lr, lt, x, abar, zbar) = st;
    let mut xs = SpeciesMajor::zeros(x.len(), 1);
    for (s, v) in x.iter().enumerate() {
        xs.set(s, 0, *v);
    }
    let b = ThermoBatch {
        first_zone: 0,
        ln_rho: vec![*lr],
        ln_t: vec![*lt],
        abar: vec![*abar],
        zbar: vec![*zbar],
        x: xs,
        eta: Vec::new(),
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

fn all_zero(z: &ZoneNet, rates: bool) {
    assert_eq!(z.eps_nuc.to_bits(), 0);
    assert!(z.dydt.iter().all(|v| v.to_bits() == 0));
    if rates {
        assert_eq!(z.eps_neu_total.to_bits(), 0);
    }
}

#[test]
fn the_default_limit_leaves_an_ordinary_cell_unchanged() {
    let st = hydrogen();
    assert!(st.3 < MAX_ABAR_DEFAULT);
    let plain = CompiledNetwork::from_name("basic.net").unwrap();
    assert_eq!(plain.max_abar_for_burning(), MAX_ABAR_DEFAULT);
    let set = net_with("basic.net", Some(MAX_ABAR_DEFAULT));
    for path in 0..3 {
        assert_eq!(
            format!("{:?}", zone(&plain, &st, path)),
            format!("{:?}", zone(&set, &st, path)),
            "path {path}"
        );
    }
}

#[test]
fn a_cell_at_the_limit_burns_and_one_above_it_does_not_in_every_zone_path() {
    let st = hydrogen();
    let abar = st.3;
    let base = CompiledNetwork::from_name("basic.net").unwrap();
    let at = net_with("basic.net", Some(abar));
    let below = net_with("basic.net", Some(abar.next_down()));
    for path in 0..3 {
        let b = zone(&base, &st, path);
        assert!(b.eps_nuc != 0.0, "path {path}");
        // `abar > limit` is false at the limit: the cell burns, same bits.
        assert_eq!(
            format!("{b:?}"),
            format!("{:?}", zone(&at, &st, path)),
            "path {path}"
        );
        let s = zone(&below, &st, path);
        all_zero(&s, path != 2);
        if path == 0 {
            assert!(s
                .jac
                .iter()
                .chain(&s.d_eps_dy)
                .chain(&s.d_eps_neu_dy)
                .all(|v| v.to_bits() == 0));
            assert!(s.cats.iter().all(|v| v.to_bits() == 0));
            assert_eq!([s.d_eps_d_ln_t, s.d_eps_d_ln_rho], [0.0, 0.0]);
        }
    }
    // The batch and energy-only providers.
    let (fb, eb) = batch(CompiledNetwork::from_name("basic.net").unwrap(), &st);
    let (fa, ea) = batch(net_with("basic.net", Some(abar)), &st);
    assert_eq!(format!("{fb:?}"), format!("{fa:?}"));
    assert_eq!(format!("{eb:?}"), format!("{ea:?}"));
    assert!(fb.eps_nuc.val[0] != 0.0 && eb.eps_nuc.val[0] != 0.0);
    let (fs, es) = batch(net_with("basic.net", Some(abar.next_down())), &st);
    for o in [&fs, &es] {
        assert_eq!(o.eps_nuc.val[0].to_bits(), 0);
        assert_eq!(o.eps_neu_nuc[0].to_bits(), 0);
        assert!(o.dydt.iter().chain(&o.eps_cats).all(|v| v.to_bits() == 0));
    }
}

#[test]
fn the_approx21_composition_solve_skips_a_cell_above_the_limit() {
    let st = state(
        "approx21.net",
        &[("he4", 0.5), ("c12", 0.25), ("o16", 0.25)],
        Exact::ln(1e6),
        Exact::ln(3e8),
    );
    let base = net_with("approx21.net", None);
    let b = zone(&base, &st, 2);
    assert!(b.eps_nuc != 0.0);
    let at = zone(&net_with("approx21.net", Some(st.3)), &st, 2);
    assert_eq!(format!("{b:?}"), format!("{at:?}"));
    let s = zone(&net_with("approx21.net", Some(st.3.next_down())), &st, 2);
    all_zero(&s, false);
    assert!(s.jac.iter().all(|v| v.to_bits() == 0));
}

/// The split burn of a carbon burning cell (`sagb_NeNa_MgAl.net`) at
/// the limit and just below it: departure from MESA (#2384).
#[test]
fn the_split_burn_keeps_a_cell_above_the_limit_as_it_is() {
    let (lr, lt, x, abar, _) = state(
        "sagb_NeNa_MgAl.net",
        &[
            ("c12", 0.26),
            ("o16", 0.65),
            ("ne20", 0.05),
            ("na23", 0.01),
            ("mg24", 0.03),
        ],
        14.435_549_305_573_137,
        20.387_552_264_242_19,
    );
    let ctl = SplitBurnControls {
        eps: 1e-5,
        odescal: 1e-5,
        max_steps: 250,
    };
    let dt = 1e8;
    let burn = |limit: Option<f64>| {
        let b =
            SplitBurner::new(Arc::new(net_with("sagb_NeNa_MgAl.net", limit)))
                .unwrap();
        b.burn(&x, lt, lr, dt, &ctl, None, NeuLoss::LastEval)
            .unwrap()
    };
    let base = burn(None);
    assert!(base.cell.x_end != x && base.cell.avg_eps_nuc != 0.0);
    assert_eq!(format!("{base:?}"), format!("{:?}", burn(Some(abar))));
    let s = burn(Some(abar.next_down()));
    assert!(s
        .cell
        .x_end
        .iter()
        .zip(&x)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!(s.cell.avg_eps_nuc.to_bits(), 0);
    assert_eq!(s.cell.eps_neu_total.to_bits(), 0);
    assert_eq!((s.steps, s.cell.accepted), (0, 0));
}
