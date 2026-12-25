#![allow(clippy::all, clippy::pedantic)] // probe binary (#2225 lab), not library code
//! Where the Skye-blend zones sit, and their cost (#2225, probe).
use spyres_next_eos::zones::load;
use spyres_next_eos::{FastEos, Route};
use std::path::PathBuf;
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let eos = FastEos::new(chem_id).unwrap();
    let mut by: std::collections::BTreeMap<String, (usize, f64)> =
        Default::default();
    let mut lt_rng = [f64::MAX, f64::MIN, f64::MAX, f64::MIN];
    for _ in 0..3 {
        for (i, z) in zones.iter().enumerate() {
            let t0 = Instant::now();
            let r = eos.eval_zone(z.ln_rho, z.ln_t, &z.x, i).unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            let e = by.entry(format!("{:?}", r.route)).or_default();
            e.0 += 1;
            e.1 += dt;
            if r.route == Route::SkyeBlend {
                lt_rng[0] = lt_rng[0].min(z.log_t);
                lt_rng[1] = lt_rng[1].max(z.log_t);
                lt_rng[2] = lt_rng[2].min(z.log_rho);
                lt_rng[3] = lt_rng[3].max(z.log_rho);
            }
        }
    }
    let n: usize = by.values().map(|v| v.0).sum();
    for (k, (c, t)) in &by {
        println!(
            "{k:10} zones {:6.2}% mean {:.3} us, share of total {:.3} us/zone",
            100.0 * *c as f64 / n as f64,
            t / *c as f64,
            t / n as f64
        );
    }
    println!(
        "blend zones logT [{:.3}, {:.3}] logRho [{:.3}, {:.3}]",
        lt_rng[0], lt_rng[1], lt_rng[2], lt_rng[3]
    );
}
