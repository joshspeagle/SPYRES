// SPDX-License-Identifier: GPL-3.0-or-later
//! Lab diagnostics: which cell and variable set each error estimate.
//!
//! Estimators write short records here as they run; a driver reads and
//! clears them once per step. Process-wide, for lab runs only. Off until a
//! driver that reads the records turns it on ([`enable`]), so a run nobody
//! reads pays nothing for them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

static RECORDS: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());
static ENABLED: AtomicBool = AtomicBool::new(false);

/// Turns recording on or off (off by default).
pub fn enable(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether records are kept; estimators skip building them otherwise.
#[must_use]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Replaces the record under `key`.
pub fn set(key: &'static str, value: String) {
    if !enabled() {
        return;
    }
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

/// Index of the largest entry and the sums of the entries outside the
/// `drops` largest (each), as fractions of the total (`1` when the total
/// is zero). One selection serves every count: ties rank by lower index,
/// and the largest entries are added in descending order, as a stable
/// descending sort would give.
#[must_use]
pub fn concentration<const K: usize>(
    c: &[f64],
    drops: [usize; K],
) -> (usize, [f64; K]) {
    let total: f64 = c.iter().sum();
    let rank = |a: &usize, b: &usize| c[*b].total_cmp(&c[*a]).then(a.cmp(b));
    // At least one kept, for the index of the largest entry.
    let keep = drops.iter().copied().max().unwrap_or(0).max(1).min(c.len());
    let mut idx: Vec<usize> = (0..c.len()).collect();
    if keep > 0 && keep < idx.len() {
        idx.select_nth_unstable_by(keep - 1, rank);
    }
    idx.truncate(keep);
    idx.sort_unstable_by(rank);
    let rest = drops.map(|d| {
        let top: f64 = idx.iter().take(d).map(|i| c[*i]).sum();
        if total > 0.0 {
            (total - top) / total
        } else {
            1.0
        }
    });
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

static LNUC_DIV_L: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0x3FF0_0000_0000_0000);

/// LAB: records `L_nuc / L_phot` of the last accepted step.
pub fn set_lnuc_div_l(v: f64) {
    LNUC_DIV_L.store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// LAB: `L_nuc / L_phot` of the last accepted step (1 before the first).
#[must_use]
pub fn lnuc_div_l() -> f64 {
    f64::from_bits(LNUC_DIV_L.load(std::sync::atomic::Ordering::Relaxed))
}
