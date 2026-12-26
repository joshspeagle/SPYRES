#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]
//! Probe: cost of the engine-provider wrapper against the direct kernel.
use spyres_net::NetGeneralInfo;
use spyres_next_engine::micro::{BatchKey, NetOut, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_net::provider::{CompiledNetwork, NetHints};
use spyres_next_num::{CostCounters, Exact, Fast};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = NetGeneralInfo::from_name("basic.net").unwrap();
    let zones = spyres_next_net::states::load(
        std::path::Path::new(&a[1]),
        &g,
        a[2].parse().unwrap(),
        0.0,
    );
    let net = CompiledNetwork::from_name("basic.net").unwrap();
    let ni = net.n_species();
    let n = zones.len();
    let mut xs = SpeciesMajor::zeros(ni, n);
    for (k, z) in zones.iter().enumerate() {
        for s in 0..ni {
            xs.set(s, k, z.x[s]);
        }
    }
    let ln10 = spyres_const::LN10;
    let b = ThermoBatch {
        first_zone: 0,
        ln_rho: zones.iter().map(|z| z.log_rho * ln10).collect(),
        ln_t: zones.iter().map(|z| z.log_t * ln10).collect(),
        abar: zones.iter().map(|z| z.abar).collect(),
        zbar: zones.iter().map(|z| z.zbar).collect(),
        x: xs,
        eta: Vec::new(),
    };
    let mut out = NetOut::default();
    let mut h = NetHints::default();
    let mut w = CostCounters::default();
    for pass in 0..7 {
        let t0 = Instant::now();
        Provider::<Exact>::eval_batch(
            &net,
            BatchKey::new(1, 0),
            &b,
            &mut out,
            &mut h,
            &mut w,
        )
        .unwrap();
        let te = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        let t0 = Instant::now();
        Provider::<Fast>::eval_batch(
            &net,
            BatchKey::new(1, 0),
            &b,
            &mut out,
            &mut h,
            &mut w,
        )
        .unwrap();
        let tf = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("pass {pass}: provider exact {te:.3} us/zone, fast {tf:.3} us/zone ({n} zones)");
    }
}
