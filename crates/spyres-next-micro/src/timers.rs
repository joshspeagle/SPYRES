// SPDX-License-Identifier: GPL-3.0-or-later
//! Process-wide wall-clock timers by component, for cost breakdowns in lab
//! runs. Timers add the elapsed nanoseconds of a scope when its guard drops;
//! nested scopes count in both. Totals are shared by every thread.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// A timed component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    /// Equation of state batches.
    Eos = 0,
    /// Opacity batches.
    Kap,
    /// Thermal neutrino batches.
    Neu,
    /// Network evaluations inside the structure solve.
    Net,
    /// Coupled burning and mixing solve (includes its network calls).
    Compose,
    /// Structure residual assembly.
    Residual,
    /// Structure Jacobian assembly.
    Jacobian,
    /// Block-tridiagonal factorization and solves.
    Linear,
}

/// Number of slots.
pub const N_SLOTS: usize = 8;

/// Slot names, in slot order.
pub const NAMES: [&str; N_SLOTS] = [
    "eos", "kap", "neu", "net", "compose", "residual", "jacobian", "linear",
];

static TOTALS: [AtomicU64; N_SLOTS] = [const { AtomicU64::new(0) }; N_SLOTS];

/// Adds the scope's elapsed time to its slot on drop.
#[derive(Debug)]
pub struct Guard {
    slot: Slot,
    start: Instant,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let ns =
            u64::try_from(self.start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        TOTALS[self.slot as usize].fetch_add(ns, Ordering::Relaxed);
    }
}

/// Starts timing `slot` until the returned guard drops.
#[must_use]
pub fn guard(slot: Slot) -> Guard {
    Guard {
        slot,
        start: Instant::now(),
    }
}

/// Current totals (ns), in slot order.
#[must_use]
pub fn snapshot() -> [u64; N_SLOTS] {
    std::array::from_fn(|i| TOTALS[i].load(Ordering::Relaxed))
}
