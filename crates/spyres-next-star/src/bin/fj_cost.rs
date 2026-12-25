// SPDX-License-Identifier: GPL-3.0-or-later
//! Lab: fork/join cost of one parallel region of trivial tasks, rayon
//! against persistent spinning workers (`#2222`). Usage: `fj_cost [regions]`.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

fn work(i: usize) -> f64 {
    let mut s = 0.0_f64;
    for j in 0..2000 {
        #[allow(clippy::cast_precision_loss)]
        let v = (i * 31 + j) as f64;
        s += v.sqrt();
    }
    s
}

struct Spin {
    epoch: AtomicU64,
    next: AtomicUsize,
    done: AtomicUsize,
    n_tasks: AtomicUsize,
    stop: AtomicBool,
    sink: AtomicU64,
}

fn main() {
    let regions: usize = std::env::args()
        .nth(1)
        .map_or(2000, |s| s.parse().unwrap_or(2000));
    let tasks = 51;
    for threads in [1usize, 2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        // Work alone, serial.
        let t0 = Instant::now();
        let mut s = 0.0;
        for _ in 0..regions {
            s += (0..tasks).map(work).sum::<f64>();
        }
        let serial = t0.elapsed().as_secs_f64() / regions as f64;
        let t0 = Instant::now();
        for _ in 0..regions {
            s += pool
                .install(|| (0..tasks).into_par_iter().map(work).sum::<f64>());
        }
        let ray = t0.elapsed().as_secs_f64() / regions as f64;
        // Persistent workers spinning on an epoch counter.
        let sh = Arc::new(Spin {
            epoch: AtomicU64::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            n_tasks: AtomicUsize::new(tasks),
            stop: AtomicBool::new(false),
            sink: AtomicU64::new(0),
        });
        let mut hs = Vec::new();
        for _ in 1..threads {
            let sh = Arc::clone(&sh);
            hs.push(std::thread::spawn(move || {
                let mut seen = 0;
                while !sh.stop.load(Ordering::Acquire) {
                    let e = sh.epoch.load(Ordering::Acquire);
                    if e == seen {
                        std::hint::spin_loop();
                        continue;
                    }
                    seen = e;
                    loop {
                        let i = sh.next.fetch_add(1, Ordering::AcqRel);
                        if i >= sh.n_tasks.load(Ordering::Acquire) {
                            break;
                        }
                        let v = work(i);
                        sh.sink.fetch_add(v.to_bits() & 1, Ordering::Relaxed);
                        sh.done.fetch_add(1, Ordering::AcqRel);
                    }
                }
            }));
        }
        let t0 = Instant::now();
        for _ in 0..regions {
            sh.next.store(0, Ordering::Release);
            sh.done.store(0, Ordering::Release);
            sh.epoch.fetch_add(1, Ordering::AcqRel);
            loop {
                let i = sh.next.fetch_add(1, Ordering::AcqRel);
                if i >= tasks {
                    break;
                }
                let v = work(i);
                sh.sink.fetch_add(v.to_bits() & 1, Ordering::Relaxed);
                sh.done.fetch_add(1, Ordering::AcqRel);
            }
            while sh.done.load(Ordering::Acquire) < tasks {
                std::hint::spin_loop();
            }
        }
        let spin = t0.elapsed().as_secs_f64() / regions as f64;
        sh.stop.store(true, Ordering::Release);
        for h in hs {
            let _ = h.join();
        }
        println!(
            "threads {threads}: region of {tasks} tasks: serial {:.1} us, rayon {:.1} us, spin {:.1} us (sink {})",
            serial * 1e6, ray * 1e6, spin * 1e6, s > 0.0
        );
    }
}
