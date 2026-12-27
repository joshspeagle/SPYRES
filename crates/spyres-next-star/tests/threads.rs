// SPDX-License-Identifier: GPL-3.0-or-later
//! Zone-parallel evaluation gives bit-identical results for every thread
//! count (`#2222`): the compiled network, the opacity and the neutrinos in
//! fixed chunks on 1, 2, 4 and 8 threads against one serial batch.

use std::sync::Arc;

use spyres_next_engine::micro::{BatchKey, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_micro::chunked::eval_chunked_on;
use spyres_next_micro::pool::{map_chunks, Pool};
use spyres_next_micro::{
    species_of_net, KapSource, OracleEos, OracleKap, OracleNeu,
};
use spyres_next_net::provider::CompiledNetwork;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::species::Species;

/// A main-sequence-like profile of `nz` zones: centre to surface in
/// `ln T` 16.6 to 9.0 and `ln rho` 4.5 to -14, hydrogen 0.35 to 0.70.
fn batch(nz: usize) -> ThermoBatch {
    let sp = Species::of_net_name("basic.net").expect("species");
    let order = ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
    assert_eq!(sp.names(), order, "basic.net species order");
    let mut x = SpeciesMajor::zeros(sp.n(), nz);
    let (mut abar, mut zbar) = (vec![0.0; nz], vec![0.0; nz]);
    #[allow(clippy::cast_precision_loss)]
    let f = |k: usize| k as f64 / (nz - 1) as f64;
    for k in 0..nz {
        let h = 0.70 - 0.35 * f(k);
        // h1, he3, he4, c12, n14, o16, ne20, mg24 in species order.
        let xs = [h, 3e-5, 0.98 - h - 0.0148, 3e-3, 1e-3, 9e-3, 1.5e-3, 3e-4];
        let (mut ya, mut yz) = (0.0, 0.0);
        let (a, z) = (sp.a(), sp.z());
        for (s, v) in xs.iter().enumerate() {
            x.set(s, k, *v);
            ya += v / a[s];
            yz += v / a[s] * z[s];
        }
        abar[k] = 1.0 / ya;
        zbar[k] = yz / ya;
    }
    ThermoBatch {
        first_zone: 0,
        ln_rho: (0..nz).map(|k| -14.0 + 18.5 * f(k)).collect(),
        ln_t: (0..nz).map(|k| 9.0 + 7.6 * f(k)).collect(),
        abar,
        zbar,
        x,
        eta: Vec::new(),
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn chunked_network_kap_and_neu_are_bit_identical_on_1_2_4_8_threads() {
    let nz = 805;
    let b = batch(nz);
    let net =
        Arc::new(CompiledNetwork::from_name("basic.net").expect("network"));
    let sp = species_of_net("basic.net").expect("species");
    let eos = OracleEos::new(sp.iter().map(|s| s.chem_id).collect());
    let kap = Arc::new(
        OracleKap::new(
            &eos,
            &spyres_next_micro::KapConfig {
                zbase: 0.02,
                ..spyres_next_micro::KapConfig::default()
            },
            KapSource::Fast,
        )
        .expect("opacity"),
    );
    let neu = Arc::new(OracleNeu::default());
    let key = BatchKey::new(1, 0);
    // Serial references, one batch.
    let mut net0 = Default::default();
    Provider::<Exact>::eval_batch(
        net.as_ref(),
        key,
        &b,
        &mut net0,
        &mut Default::default(),
        &mut CostCounters::default(),
    )
    .expect("net");
    let mut neu0 = Default::default();
    Provider::<Exact>::eval_batch(
        neu.as_ref(),
        key,
        &b,
        &mut neu0,
        &mut (),
        &mut CostCounters::default(),
    )
    .expect("neu");
    let mut eos0 = Default::default();
    Provider::<Exact>::eval_batch(
        &eos,
        key,
        &b,
        &mut eos0,
        &mut (),
        &mut CostCounters::default(),
    )
    .expect("eos");
    let mut kap0 = Default::default();
    Provider::<Exact>::eval_batch(
        kap.as_ref(),
        key,
        &b,
        &mut kap0,
        &mut (),
        &mut CostCounters::default(),
    )
    .expect("kap");
    let net0: spyres_next_engine::micro::NetOut = net0;
    let kap0: spyres_next_engine::micro::KapOut = kap0;
    let neu0: spyres_next_engine::micro::NeuOut = neu0;
    for threads in [1, 2, 4, 8] {
        let pool = Pool::new(threads);
        for chunk in [16, 64] {
            let mut o = Default::default();
            let mut w = CostCounters::default();
            eval_chunked_on::<Exact, _>(
                &pool,
                &net,
                key,
                &b,
                &mut o,
                &mut Vec::new(),
                &mut w,
                chunk,
            )
            .expect("net");
            let o: spyres_next_engine::micro::NetOut = o;
            assert_eq!(
                bits(&o.dydt),
                bits(&net0.dydt),
                "net dydt, {threads} threads, chunk {chunk}"
            );
            assert_eq!(
                bits(&o.jac),
                bits(&net0.jac),
                "net jac, {threads} threads, chunk {chunk}"
            );
            assert_eq!(bits(&o.d_eps_dy), bits(&net0.d_eps_dy), "net d_eps_dy");
            assert_eq!(
                bits(&o.eps_nuc.val),
                bits(&net0.eps_nuc.val),
                "net eps"
            );
            assert_eq!(w.provider_zones, nz as u64);
            let mut k = Default::default();
            eval_chunked_on::<Exact, _>(
                &pool,
                &kap,
                key,
                &b,
                &mut k,
                &mut Vec::new(),
                &mut CostCounters::default(),
                chunk,
            )
            .expect("kap");
            let k: spyres_next_engine::micro::KapOut = k;
            assert_eq!(
                bits(&k.kap.val),
                bits(&kap0.kap.val),
                "kap, {threads} threads"
            );
            assert_eq!(
                bits(&k.kap.d_ln_t),
                bits(&kap0.kap.d_ln_t),
                "kap d_ln_t"
            );
            let mut n = Default::default();
            eval_chunked_on::<Exact, _>(
                &pool,
                &neu,
                key,
                &b,
                &mut n,
                &mut Vec::new(),
                &mut CostCounters::default(),
                chunk,
            )
            .expect("neu");
            let n: spyres_next_engine::micro::NeuOut = n;
            assert_eq!(
                bits(&n.eps_neu.val),
                bits(&neu0.eps_neu.val),
                "neu, {threads} threads"
            );
        }
    }
}

#[test]
fn map_chunks_returns_results_in_chunk_order_and_reports_a_panicking_task() {
    let pool = Pool::new(4);
    let r = map_chunks(&pool, 37, |c| c * c);
    assert_eq!(r, (0..37).map(|c| c * c).collect::<Vec<_>>());
    let p = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        map_chunks(&pool, 8, |c| if c == 5 { panic!("task 5") } else { c })
    }));
    assert!(p.is_err());
    // The pool still works after a failed region.
    assert_eq!(map_chunks(&pool, 3, |c| c + 1), vec![1, 2, 3]);
}
