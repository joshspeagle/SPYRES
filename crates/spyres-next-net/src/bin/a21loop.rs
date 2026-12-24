//! Loops the frozen evaluation over captured zones (for a sampling profile).
use std::path::PathBuf;

use spyres_net::{
    eval_net_with_work, with_thread_local_work, NetGeneralInfo, Quad, NUM_RVS,
};
use spyres_next_net::states::load;
use spyres_rates::ScreeningMode;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = NetGeneralInfo::from_name(&a[2]).expect("net");
    let zones = load(
        &PathBuf::from(&a[1]),
        &g,
        a[3].parse().unwrap(),
        a[4].parse::<f64>().unwrap() * spyres_const::LN10,
    );
    let reps: usize = a[5].parse().unwrap();
    let rf = vec![1.0; g.num_reactions];
    let mut sink = 0.0;
    for _ in 0..reps {
        for z in &zones {
            sink += with_thread_local_work(&g, |w| {
                let mut dydt = [[Quad::ZERO; NUM_RVS]; 32];
                eval_net_with_work(
                    &g,
                    w,
                    &mut dydt[..g.num_isos],
                    false,
                    &z.x,
                    z.t,
                    z.log_t,
                    z.rho,
                    z.log_rho,
                    z.abar,
                    z.zbar,
                    z.z2bar,
                    z.ye,
                    0.0,
                    0.0,
                    0.0,
                    &rf,
                    1.0,
                    ScreeningMode::Chugunov,
                    g.use_3a_fl87,
                    false,
                )
                .expect("frozen")
                .0
            });
        }
    }
    println!("{sink}");
}
