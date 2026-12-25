// SPDX-License-Identifier: GPL-3.0-or-later
//! Process-wide wall-clock timers by component, for cost breakdowns in lab
//! runs. Timers add the elapsed nanoseconds of a scope when its guard drops;
//! nested scopes count in both. Totals are shared by every thread. Lives in
//! the engine so that engine phases can be timed; `spyres_next_micro`
//! re-exports it.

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
    /// Composition solve: the per-cell network loop (inputs, call, rows).
    ComposeNetLoop,
    /// Composition solve: network calls alone.
    ComposeNetCall,
    /// Composition solve: block Thomas and back substitution.
    ComposeLinear,
    /// Composition solve: number of network calls (a count, not ns).
    ComposeCalls,
    /// Opacity batches, wall time of the chunked call (the `Kap` slot sums
    /// the chunks over threads).
    KapWall,
    /// Neutrino batches, wall time of the chunked call.
    NeuWall,
    /// Engine: the whole remesh of a step (plan, remap, carry, refresh and
    /// copies), when the mesh asks for one.
    StepRemesh,
    /// Remesh: the plan (its microphysics, targets and cell operations).
    RemeshPlan,
    /// Remesh: the remap of the state (reconstruction and energy solve).
    RemeshRemap,
    /// Remesh: the energy solve inside the remap.
    RemeshEnergy,
    /// Remesh: carrying the transport's start states and the predictor
    /// history through the remap.
    RemeshCarry,
    /// Remesh: the shared microphysics refreshed for the new cells.
    RemeshRefresh,
    /// Remesh: copies of the state and the shared microphysics.
    RemeshCopy,
    /// Engine: the per-step preparation of physics and burn.
    StepPrepare,
    /// Engine: the transport stage of a try (with the composition solve).
    StepTransport,
    /// Engine: the mass-change stage of a try.
    StepMass,
    /// Engine: the structure stage of a try.
    StepStructure,
    /// Engine: the end of a try (estimates, trial microphysics).
    StepTryEnd,
    /// Engine: assessing a finished try (controller and limits).
    StepAssess,
    /// Engine: committing an accepted try.
    StepCommit,
    /// Mixing: MESA's predictive mixing search, with its start-state
    /// network rates and its trial microphysics.
    Predictive,
    /// Predictive mixing: number of trial evaluations (a count, not ns).
    PredictiveTrials,
    /// Predictive mixing: the start state's network rates.
    PredictiveRates,
    /// Predictive mixing trials: the mixed cells (density at fixed
    /// `P_gas` and `T`, EOS and opacity).
    PredictiveCells,
    /// Predictive mixing trials: the mixing length at the faces.
    PredictiveFaces,
    /// Predictive mixing trials: number of mixed cells evaluated (a
    /// count, not ns).
    PredictiveCellsN,
}

/// Number of slots.
pub const N_SLOTS: usize = 34;

/// Slots that hold counts, not nanoseconds.
pub const COUNT_SLOTS: [Slot; 3] = [
    Slot::ComposeCalls,
    Slot::PredictiveTrials,
    Slot::PredictiveCellsN,
];

/// Whether slot `i` (in slot order) holds a count, not nanoseconds.
#[must_use]
pub fn is_count(i: usize) -> bool {
    COUNT_SLOTS.iter().any(|&s| s as usize == i)
}

/// Slot names, in slot order.
pub const NAMES: [&str; N_SLOTS] = [
    "eos",
    "kap",
    "neu",
    "net",
    "compose",
    "residual",
    "jacobian",
    "linear",
    "c_netloop",
    "c_netcall",
    "c_linear",
    "c_calls",
    "kap_wall",
    "neu_wall",
    "s_remesh",
    "r_plan",
    "r_remap",
    "r_energy",
    "r_carry",
    "r_refresh",
    "r_copy",
    "s_prepare",
    "s_transport",
    "s_mass",
    "s_structure",
    "s_tryend",
    "s_assess",
    "s_commit",
    "predictive",
    "p_trials",
    "p_rates",
    "p_cells",
    "p_faces",
    "p_cells",
];

/// Adds `v` to `slot` (for count slots).
pub fn add(slot: Slot, v: u64) {
    TOTALS[slot as usize].fetch_add(v, Ordering::Relaxed);
}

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

/// Zones evaluated, by counter (lab instrumentation, `#2225`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Count {
    /// EOS zones, every call.
    Eos = 0,
    /// Of those, the structure's start-of-step energy batches.
    EosStart,
    /// Opacity zones.
    Kap,
    /// Neutrino zones.
    Neu,
    /// Network zones in the structure solve.
    NetStructure,
    /// Network zones in the coupled composition solve.
    NetCompose,
}

/// Number of counters.
pub const N_COUNTS: usize = 6;

/// Counter names, in counter order.
pub const COUNT_NAMES: [&str; N_COUNTS] = [
    "eos",
    "eos_start",
    "kap",
    "neu",
    "net_structure",
    "net_compose",
];

static COUNTS: [AtomicU64; N_COUNTS] = [const { AtomicU64::new(0) }; N_COUNTS];

/// Adds `n` zones to `counter`.
pub fn count(counter: Count, n: u64) {
    COUNTS[counter as usize].fetch_add(n, Ordering::Relaxed);
}

/// Current zone counts, in counter order.
#[must_use]
pub fn counts() -> [u64; N_COUNTS] {
    std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed))
}

/// Current totals (ns), in slot order.
#[must_use]
pub fn snapshot() -> [u64; N_SLOTS] {
    std::array::from_fn(|i| TOTALS[i].load(Ordering::Relaxed))
}
