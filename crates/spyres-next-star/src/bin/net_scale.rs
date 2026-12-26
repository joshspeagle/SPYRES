// SPDX-License-Identifier: GPL-3.0-or-later
//! Lab: scaling of zone-parallel network calls with the thread count
//! (`#2222`). Usage: `net_scale <snapshot dir> [repeats] [chunk]`; prints
//! the wall time per pass over all zones at 1, 2, 4 and 8 threads.

use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_net::provider::ZoneNet;
use spyres_next_num::Exact;
use spyres_next_star::physics::abar_zbar;
use spyres_next_star::run::load_start;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).ok_or("snapshot dir")?);
    let reps: usize = args.get(2).map_or(Ok(20), |s| s.parse())?;
    let chunk: usize = args.get(3).map_or(Ok(16), |s| s.parse())?;
    // `fresh`: a new workspace per chunk task each pass (allocated on the
    // worker thread) instead of reused workspaces allocated up front.
    let fresh = args.get(4).is_some_and(|s| s == "fresh");
    // Passes over the star inside one parallel region (fork/join cost).
    let inner: usize = args.get(5).map_or(Ok(1), |s| s.parse())?;
    let st = load_start(dir, 1)?;
    let net = spyres_next_star::species::StarNetwork::from_name("basic.net")?;
    let nz = st.n_zones();
    let ns = st.x.n_species();
    for threads in [1usize, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let n_chunks = nz.div_ceil(chunk);
        let mut wss: Vec<_> = (0..n_chunks)
            .map(|_| (net.workspace(), ZoneNet::default()))
            .collect();
        let mut times = Vec::new();
        for _ in 0..reps {
            let t0 = Instant::now();
            pool.install(|| {
                wss.par_iter_mut().enumerate().for_each(|(c, (ws0, zn0))| {
                    let mut local =
                        fresh.then(|| (net.workspace(), ZoneNet::default()));
                    let (ws, zn) = match local.as_mut() {
                        Some((a, b)) => (a, b),
                        None => (ws0, zn0),
                    };
                    let mut xs = SpeciesMajor::zeros(ns, 1);
                    let mut x = vec![0.0; ns];
                    for k in (0..inner)
                        .flat_map(|_| c * chunk..((c + 1) * chunk).min(nz))
                    {
                        for (s, v) in x.iter_mut().enumerate() {
                            *v = st.x.get(s, k);
                            xs.set(s, 0, *v);
                        }
                        let (abar, zbar) = abar_zbar(&net.species, &xs, 0);
                        net.eval_zone::<Exact>(
                            ws,
                            &x,
                            st.ln_rho[k],
                            st.ln_t[k],
                            abar,
                            zbar,
                            [0.0; 3],
                            zn,
                        )
                        .expect("network");
                    }
                });
            });
            times.push(t0.elapsed().as_secs_f64());
        }
        times.sort_by(f64::total_cmp);
        let med = times[times.len() / 2];
        #[allow(clippy::cast_precision_loss)]
        let per = med / (nz * inner) as f64 * 1e6;
        println!(
            "threads {threads}: median pass {:.3} ms ({per:.2} us per zone-call), min {:.3} ms",
            med * 1e3,
            times[0] * 1e3
        );
    }
    Ok(())
}
