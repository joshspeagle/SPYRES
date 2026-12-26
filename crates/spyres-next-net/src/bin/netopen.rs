#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
//! `netopen <net> frozen|image`: sets up one network the way the star does
//! and evaluates it on a grid of hot and dense states, so that an outside
//! file-open watcher sees every file the set-up and the weak-rate
//! evaluation read (#2228 safeguard 1).
use std::sync::Arc;

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_net::NetGeneralInfo;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_net::store;
use spyres_next_num::Exact;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (net, mode) = (&a[1], a[2].as_str());
    let g = match mode {
        "frozen" => Arc::new(NetGeneralInfo::from_name(net).unwrap()),
        _ => Arc::clone(&store::image(net).expect("image").g),
    };
    let c = CompiledNetwork::new(Arc::clone(&g)).unwrap();
    let cat = NuclideCatalog::builtin_ref();
    let n = g.num_isos;
    let x = vec![1.0 / n as f64; n];
    let comp = get_composition_info(cat, &g.chem_id, &x, true).unwrap();
    let mut w = c.workspace();
    let mut o = ZoneNet::default();
    let (mut ok, mut err) = (0, 0);
    for i in 0..30 {
        for j in 0..24 {
            let lt = 6.0 + 0.12 * i as f64;
            let lr = -2.0 + 0.5 * j as f64;
            let ln10 = spyres_const::LN10;
            match c.eval_zone::<Exact>(
                &mut w,
                &x,
                lr * ln10,
                lt * ln10,
                comp.abar,
                comp.zbar,
                [0.0; 3],
                &mut o,
            ) {
                Ok(()) => ok += 1,
                Err(_) => err += 1,
            }
        }
    }
    println!("{net} {mode}: evaluations ok {ok} err {err}");
    for l in store::source_log() {
        println!("log: {l}");
    }
}
