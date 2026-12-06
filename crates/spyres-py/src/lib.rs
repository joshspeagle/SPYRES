// SPDX-License-Identifier: GPL-3.0-or-later
//! Compiled `PyO3` extension bridge (`spyres._rust`) for `SPYRES`.
//!
//! Exposes the canonical Safe Rust (`crates/`) implementations grouped across
//! four domains:
//! - **`physics`**: microphysics (`chem`, `ionization`, `colors`, `neu`,
//!   `turb`, `eos`, `kap`, `rates`, `net`, `atm`), 1D/2D spline builders and
//!   evaluators, elementary math intrinsics, dual numbers, and linear/block
//!   solvers.
//! - **`star`**: `RustStarModel`, `StarLibModel`, hydrodynamics/pulsation
//!   exports, diffusion/rotation/mixing, end-to-end `test_suite` runners, and
//!   test-side callback adapters.
//! - **`binary_astero`**: `RustBinarySystem`, RLOF/tidal physics,
//!   asteroseismology (`ADIPLS`, `GYRE`), scaling relations, and optimization.
//! - **`infra`**: parsing/schema conversion, `.safetensors` hashing, `spyres`
//!   tracing, exact-hex audit probes, and optional batch benchmark kernels
//!   (`bench` Cargo feature).

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::elidable_lifetime_names,
    clippy::fn_params_excessive_bools,
    clippy::implicit_clone,
    clippy::many_single_char_names,
    clippy::map_unwrap_or,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::unreadable_literal
)]

/// Binary evolution, asteroseismology, `ADIPLS`, and `GYRE` PyO3 bindings.
pub mod binary_astero;
/// Data conversion, parsers, tracing, exact-hex probes, and optional
/// benchmarks.
pub mod infra;
/// Microphysics, EOS, opacity, network, spline, and solver PyO3 bindings.
pub mod physics;
/// 1D stellar evolution, hydrodynamics, `StarLibModel`, and extras adapters.
pub mod star;

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, Thread};

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const STATE_IDLE: u8 = 0;
const STATE_READY: u8 = 1;
const STATE_PARKED: u8 = 2;
const SPIN_LIMIT: u32 = 200_000;

/// Single persistent worker thread slot with adaptive spin-then-park wakeup.
struct WorkerSlot {
    state: AtomicU8,
    task: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    thread: OnceLock<Thread>,
}

/// Returns the 3 persistent background worker slots (forming a 4-thread team
/// together with the calling thread).
fn worker_slots() -> &'static [Arc<WorkerSlot>; 3] {
    static SLOTS: OnceLock<[Arc<WorkerSlot>; 3]> = OnceLock::new();
    SLOTS.get_or_init(|| {
        std::array::from_fn(|_| {
            let slot = Arc::new(WorkerSlot {
                state: AtomicU8::new(STATE_IDLE),
                task: Mutex::new(None),
                thread: OnceLock::new(),
            });
            let slot_c = Arc::clone(&slot);
            let handle = thread::spawn(move || {
                let mut spins = 0_u32;
                loop {
                    if slot_c.state.load(Ordering::Acquire) == STATE_READY {
                        slot_c.state.store(STATE_IDLE, Ordering::Relaxed);
                        let job = slot_c.task.lock().unwrap().take();
                        if let Some(f) = job {
                            f();
                        }
                        spins = 0;
                    } else if spins < SPIN_LIMIT {
                        spins += 1;
                        std::hint::spin_loop();
                    } else if slot_c
                        .state
                        .compare_exchange(
                            STATE_IDLE,
                            STATE_PARKED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        while slot_c.state.load(Ordering::Acquire)
                            == STATE_PARKED
                        {
                            thread::park();
                        }
                        spins = 0;
                    }
                }
            });
            let _ = slot.thread.set(handle.thread().clone());
            slot
        })
    })
}

/// Returns the global mutex serializing access to `worker_slots()`.
fn team_dispatch_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Number of worker threads used for parallel `bcyclic` block-tridiagonal solves.
const BCYCLIC_THREADS: usize = 4;

/// Returns a reference to the persistent 4-thread `rayon` worker pool used
/// for parallel `bcyclic` block-tridiagonal solves.
pub(crate) fn bcyclic_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(BCYCLIC_THREADS)
            .build()
            .expect("failed to build persistent bcyclic rayon thread pool")
    })
}

/// Evaluates `eval_zone(k)` across `nz` zones into a `(nz, W)` `f64` array.
///
/// Dispatches across the persistent 4-thread adaptive spin-then-park worker
/// team when `parallel == true` and `nz >= min_par`, and executes sequentially
/// otherwise.
pub(crate) fn eval_batch_2d<'py, const W: usize, F>(
    py: Python<'py>,
    nz: usize,
    parallel: bool,
    min_par: usize,
    eval_zone: F,
) -> PyResult<Bound<'py, PyArray2<f64>>>
where
    F: Fn(usize) -> [f64; W] + Send + Sync + 'static,
{
    try_eval_batch_2d(py, nz, parallel, min_par, move |k| {
        Ok::<_, std::convert::Infallible>(eval_zone(k))
    })
}

fn try_eval_range<const W: usize, E, F>(
    rows: &mut [[f64; W]],
    start: usize,
    eval_zone: &F,
) -> Option<String>
where
    E: std::fmt::Display,
    F: Fn(usize) -> Result<[f64; W], E>,
{
    for (offset, dst) in rows.iter_mut().enumerate() {
        match eval_zone(start + offset) {
            Ok(row) => *dst = row,
            Err(err) => return Some(err.to_string()),
        }
    }
    None
}

/// Evaluates fallible `eval_zone(k)` across `nz` zones into a `(nz, W)` `f64`
/// array, propagating the first error as [`PyValueError`].
///
/// Dispatches across the persistent 4-thread adaptive spin-then-park worker
/// team when `parallel == true` and `nz >= min_par`, and executes sequentially
/// otherwise.
pub(crate) fn try_eval_batch_2d<'py, const W: usize, E, F>(
    py: Python<'py>,
    nz: usize,
    parallel: bool,
    min_par: usize,
    eval_zone: F,
) -> PyResult<Bound<'py, PyArray2<f64>>>
where
    E: std::fmt::Display + Send + 'static,
    F: Fn(usize) -> Result<[f64; W], E> + Send + Sync + 'static,
{
    let mut out = vec![0.0_f64; nz * W];
    let (rows, _) = out.as_chunks_mut::<W>();
    let batch_err = if parallel && nz >= min_par {
        let eval_arc = Arc::new(eval_zone);
        let slots = worker_slots();
        py.detach(|| {
            let Ok(_guard) = team_dispatch_lock().try_lock() else {
                return try_eval_range(rows, 0, eval_arc.as_ref());
            };
            let chunk_z = nz.div_ceil(4).max(1);
            let done = Arc::new(AtomicUsize::new(0));
            let mut results: [Option<Arc<Mutex<Result<Vec<[f64; W]>, String>>>>;
                3] = [None, None, None];
            let mut active = 0_usize;
            for (w, slot_ref) in slots.iter().enumerate() {
                let z0 = (w + 1) * chunk_z;
                if z0 >= nz {
                    break;
                }
                let z1 = (z0 + chunk_z).min(nz);
                let res_buf = Arc::new(Mutex::new(Ok(Vec::new())));
                results[w] = Some(Arc::clone(&res_buf));
                let eval_w = Arc::clone(&eval_arc);
                let done_w = Arc::clone(&done);
                *slot_ref.task.lock().unwrap() = Some(Box::new(move || {
                    let mut local = vec![[0.0_f64; W]; z1 - z0];
                    let chunk_res =
                        match try_eval_range(&mut local, z0, eval_w.as_ref()) {
                            Some(err) => Err(err),
                            None => Ok(local),
                        };
                    *res_buf.lock().unwrap() = chunk_res;
                    done_w.fetch_add(1, Ordering::Release);
                }));
                if slot_ref.state.swap(STATE_READY, Ordering::AcqRel)
                    == STATE_PARKED
                {
                    if let Some(th) = slot_ref.thread.get() {
                        th.unpark();
                    }
                }
                active += 1;
            }
            let z0_end = chunk_z.min(nz);
            let main_err =
                try_eval_range(&mut rows[..z0_end], 0, eval_arc.as_ref());
            while done.load(Ordering::Acquire) < active {
                std::hint::spin_loop();
            }
            if main_err.is_some() {
                return main_err;
            }
            for (w, res_opt) in results.into_iter().enumerate() {
                if let Some(res_arc) = res_opt {
                    let z0 = (w + 1) * chunk_z;
                    match &*res_arc.lock().unwrap() {
                        Ok(local) => {
                            rows[z0..z0 + local.len()].copy_from_slice(local);
                        }
                        Err(err) => return Some(err.clone()),
                    }
                }
            }
            None
        })
    } else {
        try_eval_range(rows, 0, &eval_zone)
    };
    if let Some(msg) = batch_err {
        return Err(PyValueError::new_err(msg));
    }
    PyArray1::from_vec(py, out).reshape([nz, W])
}

/// Registers all Tier A, Tier B, and Tier C functions on the `spyres._rust`
/// Python extension module.
#[allow(clippy::used_underscore_items)]
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    if let Ok(raw) = std::env::var("SPYRES_NUMERICS_MODE") {
        if !raw.trim().is_empty() {
            let mode =
                raw.parse::<spyres_math::NumericsMode>().map_err(|err| {
                    pyo3::exceptions::PyValueError::new_err(err.to_string())
                })?;
            spyres_math::set_numerics_mode(mode);
        }
    }
    spyres_math::math_init();
    infra::register(m)?;
    physics::register(m)?;
    star::register(m)?;
    binary_astero::register(m)?;
    Ok(())
}
