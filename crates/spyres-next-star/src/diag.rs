// SPDX-License-Identifier: GPL-3.0-or-later
//! Lab diagnostics: which cell and variable set each error estimate.
//!
//! Estimators write short records here as they run; a driver reads and
//! clears them once per step. Process-wide, for lab runs only.

use std::sync::Mutex;

static RECORDS: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());

/// Replaces the record under `key`.
pub fn set(key: &'static str, value: String) {
    if let Ok(mut r) = RECORDS.lock() {
        if let Some(e) = r.iter_mut().find(|e| e.0 == key) {
            e.1 = value;
        } else {
            r.push((key, value));
        }
    }
}

/// Takes all records (latest value per key), leaving none.
#[must_use]
pub fn take() -> Vec<(&'static str, String)> {
    RECORDS
        .lock()
        .map(|mut r| std::mem::take(&mut *r))
        .unwrap_or_default()
}

/// Index of the largest entry and the sum of the entries outside the
/// `drop` largest, as a fraction of the total (`1` when the total is zero).
#[must_use]
pub fn concentration(c: &[f64], drop: usize) -> (usize, f64) {
    let total: f64 = c.iter().sum();
    let mut idx: Vec<usize> = (0..c.len()).collect();
    idx.sort_by(|a, b| c[*b].total_cmp(&c[*a]));
    let top: f64 = idx.iter().take(drop).map(|i| c[*i]).sum();
    let rest = if total > 0.0 {
        (total - top) / total
    } else {
        1.0
    };
    (idx.first().copied().unwrap_or(0), rest)
}

static CORE_EDGE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
static EXCLUDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Diagnostic only: leave cells within `half_width` of the convective-core
/// edge out of the time and burn estimates (`0`: off).
pub fn set_edge_exclusion(half_width: usize) {
    EXCLUDE.store(half_width, std::sync::atomic::Ordering::Relaxed);
}

/// Records the innermost radiative face (the convective-core edge).
pub fn set_core_edge(face: usize) {
    CORE_EDGE.store(face, std::sync::atomic::Ordering::Relaxed);
}

/// Whether cell `k` is excluded from the estimates.
#[must_use]
pub fn excluded(k: usize) -> bool {
    let w = EXCLUDE.load(std::sync::atomic::Ordering::Relaxed);
    let e = CORE_EDGE.load(std::sync::atomic::Ordering::Relaxed);
    w > 0 && e != usize::MAX && k + w >= e && k <= e + w
}
