//! Counts of the lab safeguards that let a run continue where a solver
//! would otherwise stop (`#2222`), written into every run's output so that
//! a run which leans on them says so.

use std::sync::{Arc, Mutex};

/// Running totals of the safeguards.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SafeguardTally {
    /// Remesh energy-solve groups accepted as stalled at the resolution
    /// limit of the equation of state ([`crate::remesh`]).
    pub energy_stalls: u64,
    /// Largest relative energy residual among them.
    pub energy_stall_max_rel: f64,
    /// Largest ratio of an accepted residual to its resolution limit.
    pub energy_stall_max_of_limit: f64,
    /// Newton corrections of a negligible abundance set to take it to zero
    /// ([`crate::compose`]).
    pub negligible_clips: u64,
    /// Largest mass fraction so clipped.
    pub negligible_clip_max_x: f64,
}

/// A shared tally; clones count into the same totals.
#[derive(Debug, Clone, Default)]
pub struct Safeguards(pub Arc<Mutex<SafeguardTally>>);

impl PartialEq for Safeguards {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Safeguards {
    /// The totals so far.
    #[must_use]
    pub fn tally(&self) -> SafeguardTally {
        self.0.lock().map_or_else(|e| *e.into_inner(), |t| *t)
    }

    /// Applies `f` to the totals.
    pub fn record(&self, f: impl FnOnce(&mut SafeguardTally)) {
        match self.0.lock() {
            Ok(mut t) => f(&mut t),
            Err(e) => f(&mut e.into_inner()),
        }
    }
}
