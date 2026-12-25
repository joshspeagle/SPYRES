// SPDX-License-Identifier: GPL-3.0-or-later
//! A persistent pool of worker threads for short zone-parallel regions
//! (`#2222`).
//!
//! On the development machine a rayon region of 51 tasks of 3 us each
//! costs 258 us at 4 threads against 150 us serial: waking parked workers
//! is slower than the work. These workers spin on an epoch counter for a
//! bounded time after each region (`SPYRES_NEXT_SPIN_US`, default 100 us),
//! so back-to-back regions cost a few microseconds (44 us for the same
//! region at 4 threads; lab bin `fj_cost`), and then park, so an idle pool
//! holds no cores. `run` unparks only the workers that parked.
//!
//! Lost wake-ups: a worker publishes `parked = true` and then re-reads the
//! epoch before parking; `run` bumps the epoch and then swaps each
//! `parked` flag to false, unparking a worker whose flag was set. Both
//! sides use `SeqCst`, so at least one of them sees the other's write: the
//! worker sees the new epoch and does not park, or `run` sees the flag and
//! unparks (an unpark before the park leaves a token, so the park returns
//! at once).
//!
//! Jobs are `'static` closures (`Arc<dyn Fn(usize)>`) over owned data, so
//! the pool needs no `unsafe`; results go back through per-task slots. A
//! task's result must not depend on which thread runs it; callers keep
//! zones independent, so results are bit-identical for any thread count.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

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
                    job(i);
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
    /// One flag per worker: set while the worker is parked or about to.
    parked: Vec<AtomicBool>,
}

/// The pool: `threads - 1` workers plus the calling thread.
pub struct Pool {
    sh: Arc<Shared>,
    threads: usize,
    region: Mutex<()>,
    handles: Vec<JoinHandle<()>>,
    workers: Vec<Thread>,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool")
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

/// How long an idle worker spins before parking, from
/// `SPYRES_NEXT_SPIN_US` (default 100 us).
fn spin_time() -> Duration {
    let us = std::env::var("SPYRES_NEXT_SPIN_US")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100u64);
    Duration::from_micros(us)
}

/// One worker's loop: run regions as their epochs appear, spin for
/// `spin` after each, then park until `run` unparks it.
fn worker(sh: &Shared, me: usize, spin: Duration) {
    let mut seen = 0;
    let mut idle_since = Instant::now();
    let mut polls = 0u32;
    while !sh.stop.load(Ordering::SeqCst) {
        let e = sh.epoch.load(Ordering::SeqCst);
        if e != seen {
            seen = e;
            let region = sh.current.lock().ok().and_then(|g| g.clone());
            if let Some(region) = region {
                region.drain();
            }
            idle_since = Instant::now();
            polls = 0;
            continue;
        }
        polls = polls.wrapping_add(1);
        if !polls.is_multiple_of(64) || idle_since.elapsed() < spin {
            std::hint::spin_loop();
            continue;
        }
        sh.parked[me].store(true, Ordering::SeqCst);
        if sh.epoch.load(Ordering::SeqCst) == seen
            && !sh.stop.load(Ordering::SeqCst)
        {
            std::thread::park();
        }
        sh.parked[me].store(false, Ordering::SeqCst);
        idle_since = Instant::now();
        polls = 0;
    }
}

impl Pool {
    /// A pool running regions on `threads` threads (at least one).
    #[must_use]
    pub fn new(threads: usize) -> Self {
        Self::with_spin(threads, spin_time())
    }

    /// As [`Pool::new`], with an explicit spin time before idle workers
    /// park.
    #[must_use]
    pub fn with_spin(threads: usize, spin: Duration) -> Self {
        let threads = threads.max(1);
        let sh = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            current: Mutex::new(None),
            parked: (1..threads).map(|_| AtomicBool::new(false)).collect(),
        });
        let handles: Vec<JoinHandle<()>> = (1..threads)
            .map(|w| {
                let sh = Arc::clone(&sh);
                std::thread::spawn(move || worker(&sh, w - 1, spin))
            })
            .collect();
        let workers = handles.iter().map(|h| h.thread().clone()).collect();
        Self {
            sh,
            threads,
            region: Mutex::new(()),
            handles,
            workers,
        }
    }

    /// How many workers are parked (or about to park) now.
    #[must_use]
    pub fn parked(&self) -> usize {
        self.sh
            .parked
            .iter()
            .filter(|f| f.load(Ordering::SeqCst))
            .count()
    }

    /// Unparks every worker whose parked flag is set.
    fn wake(&self) {
        for (flag, t) in self.sh.parked.iter().zip(&self.workers) {
            if flag.swap(false, Ordering::SeqCst) {
                t.unpark();
            }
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
        self.sh.epoch.fetch_add(1, Ordering::SeqCst);
        self.wake();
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
        self.sh.stop.store(true, Ordering::SeqCst);
        for t in &self.workers {
            t.unpark();
        }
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
