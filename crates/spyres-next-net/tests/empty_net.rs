//! A network with species and no reactions (MESA allows a `.net` file of
//! `add_isos` alone) compiles and gives zero energy, zero rates of change
//! and zero derivatives, by zone and by batch, under both policies.
use spyres_net::NetGeneralInfo;
use spyres_next_engine::micro::{
    BatchKey, NetOut, Provider, ThermoBatch, NUM_EPS_CATEGORIES,
};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_net::provider::{CompiledNetwork, NetHints, ZoneNet};
use spyres_next_num::{CostCounters, Exact, Fast, MathPolicy};
use std::sync::Arc;

const NAME: &str = "spyres_next_empty_test.net";

fn empty_net(tag: &str) -> CompiledNetwork {
    let dir = std::env::temp_dir().join(format!(
        "spyres-next-empty-net-{}-{tag}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join(NAME),
        "add_isos(\n   h1\n   he4\n   c12\n   o16\n)\n",
    )
    .unwrap();
    let g = NetGeneralInfo::from_name_or_dir(NAME, Some(&dir)).unwrap();
    std::fs::remove_file(dir.join(NAME)).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    assert_eq!((g.num_isos, g.num_reactions), (4, 0));
    CompiledNetwork::new(Arc::new(g)).expect("an empty network compiles")
}

fn all_zero(name: &str, v: &[f64]) {
    assert!(v.iter().all(|&e| e == 0.0), "{name} not zero: {v:?}");
}

fn check<P: MathPolicy>(tag: &str) {
    let net = empty_net(tag);
    let ni = net.n_species();
    assert_eq!(ni, 4);
    let x = [0.0, 0.0, 0.6, 0.4];
    let states = [(7.5, 1.0), (8.5, 5.0), (9.3, 8.0)];
    let n = states.len();
    let mut xs = SpeciesMajor::zeros(ni, n);
    for k in 0..n {
        for (s, &v) in x.iter().enumerate() {
            xs.set(s, k, v);
        }
    }
    let ln10 = spyres_const::LN10;
    let batch = ThermoBatch {
        first_zone: 0,
        ln_rho: states.iter().map(|s| s.1 * ln10).collect(),
        ln_t: states.iter().map(|s| s.0 * ln10).collect(),
        abar: vec![13.7; n],
        zbar: vec![6.85; n],
        x: xs,
        eta: Vec::new(),
    };
    let mut out = NetOut::default();
    let mut hints = NetHints::default();
    let mut work = CostCounters::default();
    Provider::<P>::eval_batch(
        &net,
        BatchKey::new(1, 0),
        &batch,
        &mut out,
        &mut hints,
        &mut work,
    )
    .expect("an empty network evaluates");
    assert_eq!(out.eps_nuc.val.len(), n);
    all_zero("eps_nuc", &out.eps_nuc.val);
    assert_eq!(out.eps_cats.len(), n * NUM_EPS_CATEGORIES);
    all_zero("eps_cats", &out.eps_cats);
    let mut ws = net.workspace();
    let mut zn = ZoneNet::default();
    for k in 0..n {
        net.eval_zone::<P>(
            &mut ws,
            &x,
            batch.ln_rho[k],
            batch.ln_t[k],
            13.7,
            6.85,
            [0.0; 3],
            &mut zn,
        )
        .expect("an empty network evaluates a zone");
        assert_eq!(zn.dydt.len(), ni);
        all_zero(
            "eps",
            &[
                zn.eps_nuc,
                zn.d_eps_d_ln_rho,
                zn.d_eps_d_ln_t,
                zn.eps_neu_total,
            ],
        );
        all_zero("cats", &zn.cats);
        all_zero("dydt", &zn.dydt);
        all_zero("d_dydt_d_ln_t", &zn.d_dydt_d_ln_t);
        all_zero("d_dydt_d_ln_rho", &zn.d_dydt_d_ln_rho);
        all_zero("d_eps_dy", &zn.d_eps_dy);
        all_zero("jac", &zn.jac);
    }
}

#[test]
fn network_of_species_without_reactions_gives_zero_energy_and_rates_exact() {
    check::<Exact>("exact");
}

#[test]
fn network_of_species_without_reactions_gives_zero_energy_and_rates_fast() {
    check::<Fast>("fast");
}
