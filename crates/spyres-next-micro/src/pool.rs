// SPDX-License-Identifier: GPL-3.0-or-later
//! A persistent pool of spinning worker threads for short zone-parallel
//! regions (`#2222`).
//!
//! On the development machine a rayon region of 51 tasks of 3 us each
//! costs 258 us at 4 threads against 150 us serial: waking parked workers
//! is slower than the work. These workers spin on an epoch counter between
//! regions (yielding after a while), so a region costs a few microseconds
//! (44 us for the same region at 4 threads; lab bin `fj_cost`). The price
//! is that idle workers keep their cores busy while the run lasts.
//!
//! Jobs are `'static` closures (`Arc<dyn Fn(usize)>`) over owned data, so
//! the pool needs no `unsafe`; results go back through per-task slots. A
//! task's result must not depend on which thread runs it; callers keep
//! zones independent, so results are bit-identical for any thread count.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

/// A job: called once per task index.
pub type Job = Arc<dyn Fn(usize) + Send + Sync>;

/// One parallel region: its job and its own counters, so a worker that
/// arrives late can only touch the region it fetched.
struct Region {
    job: Job,
    n: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
}

impl Region {
    /// Claims and runs tasks until none are left.
    fn drain(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::AcqRel);
            if i >= self.n {
                break;
            }
            let job = &self.job;
            let r =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    job(i)
                }));
            if r.is_err() {
                self.panicked.store(true, Ordering::Release);
            }
            self.done.fetch_add(1, Ordering::AcqRel);
        }
    }
}

struct Shared {
    epoch: AtomicU64,
    stop: AtomicBool,
    current: Mutex<Option<Arc<Region>>>,
}

/// The pool: `threads - 1` workers plus the calling thread.
pub struct Pool {
    sh: Arc<Shared>,
    threads: usize,
    region: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool")
            .field("threads", &self.threads)
            .finish()
    }
}

/// Spin iterations before a worker starts yielding between checks.
const SPIN: u32 = 1 << 16;

impl Pool {
    /// A pool running regions on `threads` threads (at least one).
    #[must_use]
    pub fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let sh = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            current: Mutex::new(None),
        });
        let handles = (1..threads)
            .map(|_| {
                let sh = Arc::clone(&sh);
                std::thread::spawn(move || {
                    let mut seen = 0;
                    let mut idle = 0u32;
                    while !sh.stop.load(Ordering::Acquire) {
                        let e = sh.epoch.load(Ordering::Acquire);
                        if e == seen {
                            if idle < SPIN {
                                idle += 1;
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                            continue;
                        }
                        seen = e;
                        idle = 0;
                        let region =
                            sh.current.lock().ok().and_then(|g| g.clone());
                        if let Some(region) = region {
                            region.drain();
                        }
                    }
                })
            })
            .collect();
        Self {
            sh,
            threads,
            region: Mutex::new(()),
            handles,
        }
    }

    /// Thread count.
    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `job(i)` for `i` in `0..n_tasks` across the pool and returns
    /// when all have finished. Regions do not nest: a call from inside a
    /// job, or concurrent calls, run serially on the caller.
    ///
    /// # Panics
    ///
    /// Panics when a task panicked.
    pub fn run(&self, n_tasks: usize, job: &Job) {
        let guard = if self.threads > 1 && n_tasks > 1 {
            self.region.try_lock().ok()
        } else {
            None
        };
        let Some(_guard) = guard else {
            for i in 0..n_tasks {
                job(i);
            }
            return;
        };
        let region = Arc::new(Region {
            job: Arc::clone(job),
            n: n_tasks,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        });
        if let Ok(mut g) = self.sh.current.lock() {
            *g = Some(Arc::clone(&region));
        }
        self.sh.epoch.fetch_add(1, Ordering::AcqRel);
        region.drain();
        while region.done.load(Ordering::Acquire) < n_tasks {
            std::hint::spin_loop();
        }
        if let Ok(mut g) = self.sh.current.lock() {
            *g = None;
        }
        assert!(
            !region.panicked.load(Ordering::Acquire),
            "a pool task panicked"
        );
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// The process-wide pool, sized by `SPYRES_NEXT_THREADS` (else
/// `RAYON_NUM_THREADS`, else 1) at first use.
pub fn global() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = ["SPYRES_NEXT_THREADS", "RAYON_NUM_THREADS"]
            .iter()
            .find_map(|v| std::env::var(v).ok().and_then(|s| s.parse().ok()))
            .unwrap_or(1);
        Pool::new(n)
    })
}

/// Runs `f(c)` for each chunk index `c` in `0..n_chunks` on `pool` and
/// returns the results in chunk order.
///
/// # Panics
///
/// Panics when a task panicked.
pub fn map_chunks<R, F>(pool: &Pool, n_chunks: usize, f: F) -> Vec<R>
where
    R: Send + 'static,
    F: Fn(usize) -> R + Send + Sync + 'static,
{
    let slots: Arc<Vec<Mutex<Option<R>>>> =
        Arc::new((0..n_chunks).map(|_| Mutex::new(None)).collect());
    let s2 = Arc::clone(&slots);
    let job: Job = Arc::new(move |c| {
        let r = f(c);
        if let Ok(mut g) = s2[c].lock() {
            *g = Some(r);
        }
    });
    pool.run(n_chunks, &job);
    drop(job);
    let slots = Arc::try_unwrap(slots).unwrap_or_else(|a| {
        (0..a.len())
            .map(|c| Mutex::new(a[c].lock().ok().and_then(|mut g| g.take())))
            .collect()
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().ok().flatten().expect("every chunk ran"))
        .collect()
}
