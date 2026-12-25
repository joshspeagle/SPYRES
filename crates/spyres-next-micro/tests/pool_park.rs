// SPDX-License-Identifier: GPL-3.0-or-later
//! The pool's idle workers park, and parking loses no wake-up (`#2222`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use spyres_next_micro::pool::{Job, Pool};

/// Every worker joins every region: each of `threads` tasks waits until
/// all `threads` have started, so a worker left parked through a region
/// shows up as a task that times out. Pauses between regions are drawn
/// around the spin time, so workers park and wake many times.
#[test]
fn many_short_regions_with_random_pauses_wake_every_parked_worker() {
    for threads in [2usize, 4, 8] {
        let pool = Pool::with_spin(threads, Duration::from_micros(30));
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let failed = Arc::new(AtomicBool::new(false));
        for _ in 0..1500 {
            let started = Arc::new(AtomicUsize::new(0));
            let (s2, f2) = (Arc::clone(&started), Arc::clone(&failed));
            let job: Job = Arc::new(move |_| {
                s2.fetch_add(1, Ordering::SeqCst);
                let t0 = Instant::now();
                while s2.load(Ordering::SeqCst) < threads {
                    if t0.elapsed() > Duration::from_secs(2) {
                        f2.store(true, Ordering::SeqCst);
                        return;
                    }
                    std::hint::spin_loop();
                }
            });
            pool.run(threads, &job);
            assert!(
                !failed.load(Ordering::SeqCst),
                "a worker missed a region at {threads} threads"
            );
            assert_eq!(started.load(Ordering::SeqCst), threads);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let pause = seed % 80;
            if pause > 0 {
                std::thread::sleep(Duration::from_micros(pause));
            }
        }
    }
}

#[test]
fn idle_workers_park_after_the_spin_time() {
    let pool = Pool::with_spin(4, Duration::from_micros(100));
    let job: Job = Arc::new(|_| {});
    pool.run(8, &job);
    let t0 = Instant::now();
    while pool.parked() < 3 && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(pool.parked(), 3);
    // A region after parking still runs every task.
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = Arc::clone(&n);
    let job: Job = Arc::new(move |_| {
        n2.fetch_add(1, Ordering::SeqCst);
    });
    pool.run(100, &job);
    assert_eq!(n.load(Ordering::SeqCst), 100);
}
