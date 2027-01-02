// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's operator-split burn of the hot cells (`op_split_burn`, `#2205`).
//!
//! With `op_split_burn = .true.`, MESA burns every cell whose start
//! temperature is at least `op_split_burn_min_T` alone over the whole step,
//! at its start density and temperature, before the step's solve
//! (`star/private/struct_burn_mix.f90:100-118`, `do_burn` at `:840-951`,
//! `burn1_zone` at `:954-1151`). In the solve that follows, such a cell:
//! - starts from the burned composition, which is also its `xa_start`
//!   (`save_start_values` runs after the burn, `:163`), and has no burn
//!   terms in its species equations (`hydro_chem_eqns.f90:113-114`,
//!   `net.f90:160-162`): only mixing changes it;
//! - heats at the constant `burn_avg_epsnuc`, with no partials
//!   (`hydro_energy.f90:228-232`); the non-nuclear neutrino losses stay
//!   live;
//! - in MESA, takes `energy_start` after the burn (`:302`), dropping the
//!   change of `e` with composition at the start density and temperature
//!   (`non_epsnuc_energy_change_from_split_burn`, `:100-117`,
//!   `evolve.f90:1320`). **Intentional conservation departure (`#2437`):**
//!   SPYRES keeps the true held, remapped, or post-adjust `e_start` for
//!   split-burn cells so total energy is conserved with zero dropped
//!   `e(X_burned) - e(X_start)`.
//!
//! A cell keeps its branch for the whole step (the test is on the start
//! temperature), and every try burns again from the unburned start, as
//! MESA's retry restores `xa` from `xa_start` before the next attempt.
//!
//! The burn itself is [`SplitBurner`]'s, on the run's compiled network,
//! from a first substep of
//! [`FIRST_SUBSTEP_FRACTION`](spyres_next_net::split_burn::FIRST_SUBSTEP_FRACTION)
//! of each cell's rate time at the tolerances tightened by
//! [`TOLERANCE_FACTOR`], where MESA starts every cell at `1d-16` s
//! (`net/private/net_burn.f90:242-243`); its measured accuracy and cost
//! are at [`TOLERANCE_FACTOR`] (`#2348`). The degeneracy comes from
//! one equation-of-state call per cell (`#2349`), and the reaction
//! neutrinos are integrated over the burn ([`OpSplitSettings::neu`],
//! `#2347`).
//!
//! A cell whose burn from the rate time reaches
//! [`RESTART_AFTER_STEPS`](spyres_next_net::split_burn::RESTART_AFTER_STEPS)
//! is burned again from MESA's first substep (`#2368`). A cell that then
//! reaches `burn_steps_hard_limit` leaves a truncated burn in the try,
//! which the timestep limits always reject with MESA's documented retry
//! (`num_burn_solver_steps hard limit`, `star/private/timestep.f90:
//! 383-424`; [`crate::mesa_limits`]); MESA's own `netint` keeps the
//! truncated burn (`net/private/net_burn_support.f90:146-150`), so its
//! retry never fires. With [`OpSplitSettings::mesa_fallback`] such a cell
//! is first burned again at MESA's own tolerance, from MESA's first
//! substep (on by default), and the run counts those cells and steps
//! ([`OpSplit::fallback_totals`]).

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use spyres_next_engine::error::{EngineError, SolveError};
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_net::provider::CompiledNetwork;
use spyres_next_net::split_burn::{
    BurnSnap, BurnedCell, NeuLoss, SplitBurnControls, SplitBurner, STPTRY,
    TOLERANCE_FACTOR,
};
use spyres_next_num::{CostCounters, Exact, MathPolicy as _, WorkEvent};

/// MESA's `op_split_burn` settings of a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpSplitSettings {
    /// `op_split_burn_min_T` (K): cells at or above it at the start of the
    /// step are burned alone.
    pub min_t: f64,
    /// The one-zone integrator's controls.
    pub burn: SplitBurnControls,
    /// How a burned cell books its reaction neutrino energy:
    /// [`NeuLoss::LastEval`] is MESA's (the loss at the integrator's last
    /// evaluation times the step); the engine's default integrates it over
    /// the step. Departure from MESA (#2347).
    pub neu: NeuLoss,
    /// A cell whose burn at [`TOLERANCE_FACTOR`] reaches
    /// `burn_steps_hard_limit` (after its restart from MESA's first
    /// substep) is burned once more at MESA's own `op_split_burn_eps` and
    /// `op_split_burn_odescal` from MESA's first substep, the integrator
    /// MESA's cap was set for, and is kept if that burn finishes within
    /// the cap. Off: the capped burn makes the limits retry the try. The
    /// integrator's step-size control can cycle at a tightened tolerance
    /// (half its steps refused, the step stuck near `1e-10` s), and a
    /// cell that cycles spends its steps in the first `1e-7` s whatever
    /// the step, so a retry with a shorter step reaches the cap again.
    /// On by default (`#2348`); off is the `refuse` setting.
    pub mesa_fallback: bool,
}

/// The split burn of one try.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SplitTry {
    /// Start age (s) and step (s) of the try.
    pub key: Option<(f64, f64)>,
    /// Per cell: burned alone this step.
    pub cells: Vec<bool>,
    /// `burn_avg_epsnuc` per cell (erg g^-1 s^-1; 0 outside `cells`).
    pub avg_eps: Vec<f64>,
    /// Integrated reaction neutrino loss `eps_neu_total` per cell
    /// (erg g^-1 s^-1; 0 outside `cells`), for the diagnostic heat ledger.
    pub avg_eps_neu: Vec<f64>,
    /// Burned mass fractions, equal to the start composition outside
    /// `cells`.
    pub x_burned: SpeciesMajor,
    /// The mass fractions the cells were burned from (the try's start):
    /// `(x_burned - x_start) / dt` is MESA's `dxdt_nuc` of a split cell
    /// for `check_dX_nuc_drop` (`struct_burn_mix.f90:1132-1134`).
    pub x_start: SpeciesMajor,
    /// `ln rho` and `ln T` the cells were burned at (the try's start).
    pub ln_rho: Vec<f64>,
    /// See [`SplitTry::ln_rho`].
    pub ln_t: Vec<f64>,
    /// The largest number of accepted integrator steps of a cell (MESA's
    /// `burn_num_iters`).
    pub max_steps: usize,
    /// The largest number of integrator steps of a cell, accepted or not:
    /// what `burn_steps_hard_limit` bounds.
    pub max_integrator_steps: usize,
    /// Right-hand-side and Jacobian evaluations, summed over the cells.
    pub evals: (usize, usize),
    /// Equation-of-state calls, summed over the cells.
    pub eos_calls: usize,
    /// The largest `|Delta ln Ye|` of a cell between its
    /// equation-of-state calls (0 when the network reads no degeneracy).
    pub max_dln_ye: f64,
    /// Per cell, MESA's `burn_num_iters`: the accepted integrator steps of
    /// the burn kept (0 outside `cells`), and `burn_steps_hard_limit + 1`
    /// for a cell whose burn reached the cap, so
    /// that `check_burn_steps_limit` sees it above the hard limit.
    pub num_iters: Vec<usize>,
    /// Cells whose burn reached the cap: the try holds a truncated burn
    /// and must not be accepted.
    pub capped_cells: usize,
    /// Cells whose burn from the rate time started again from MESA's
    /// first substep ([`spyres_next_net::split_burn::RESTART_AFTER_STEPS`],
    /// `#2368`).
    pub restarted_cells: usize,
    /// Cells burned again at MESA's tolerance after reaching the cap
    /// ([`OpSplitSettings::mesa_fallback`]).
    pub fallback_cells: usize,
}

impl SplitTry {
    /// Whether cell `k` was burned alone.
    #[must_use]
    pub fn is_split(&self, k: usize) -> bool {
        self.cells.get(k).copied().unwrap_or(false)
    }
}

/// Maximum allowed relative mass-fraction sum drift `|sum_out / sum_in - 1|`
/// from a single-zone `op_split_burn` integration before repeating with a
/// tighter tolerance (and refusing the try if still exceeded).
pub const OPSPLIT_SUM_DRIFT_LIMIT: f64 = 1.0e-6;

/// Factor applied to `eps` and `odescal` when repeating a split-burn cell
/// whose `|sum_out / sum_in - 1|` exceeded [`OPSPLIT_SUM_DRIFT_LIMIT`].
const OPSPLIT_DRIFT_RETRY_FACTOR: f64 = 0.1;

/// Updates an `AtomicU64`-stored non-negative `f64` maximum.
fn fetch_max_f64(slot: &AtomicU64, value: f64) {
    if !value.is_finite() {
        return;
    }
    let mut cur = slot.load(Ordering::Relaxed);
    while value > f64::from_bits(cur) {
        match slot.compare_exchange_weak(
            cur,
            value.to_bits(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

/// Checks `|sum_out / sum_in - 1| <= OPSPLIT_SUM_DRIFT_LIMIT`, scales
/// `x_end` once by `sum_in / sum_out`, and returns `(sum_in, sum_out, rel_drift)`.
fn check_and_scale_sum(
    sum_in: f64,
    x_end: &mut [f64],
) -> Result<(f64, f64), f64> {
    let sum_out: f64 = x_end.iter().sum();
    let rel_drift = if sum_in > 0.0 {
        (sum_out / sum_in - 1.0).abs()
    } else {
        f64::NAN
    };
    if !rel_drift.is_finite()
        || sum_out <= 0.0
        || rel_drift > OPSPLIT_SUM_DRIFT_LIMIT
    {
        return Err(rel_drift);
    }
    let scale = sum_in / sum_out;
    for v in x_end.iter_mut() {
        *v *= scale;
    }
    Ok((sum_out, rel_drift))
}

/// Scales `cell.x_end` to exact `sum_in` and recomputes `cell.avg_eps_nuc`
/// from the scaled composition's binding-energy change minus `eps_neu_total`.
///
/// Returns `Err(rel_drift)` when `!rel_drift.is_finite() || sum_out <= 0.0 ||
/// rel_drift > OPSPLIT_SUM_DRIFT_LIMIT`.
fn finalize_burned_sum(
    x_in: &[f64],
    dt: f64,
    cell: &mut spyres_next_net::split_burn::SplitBurnCell,
    q_dy_fn: impl FnOnce(&[f64], &[f64]) -> f64,
) -> Result<f64, f64> {
    let sum_in: f64 = x_in.iter().sum();
    let (_, rel_drift) = check_and_scale_sum(sum_in, &mut cell.x_end)?;
    if dt > 0.0 && dt.is_finite() {
        cell.avg_eps_nuc = q_dy_fn(x_in, &cell.x_end) / dt - cell.eps_neu_total;
    }
    Ok(rel_drift)
}

/// The run's operator-split burn (`op_split_burn`, `#2205`): owns the
/// settings, the lazily built [`SplitBurner`], the retry state cache, and
/// the record of the current try, shared by the composition solve (which
/// burns) and the structure (which reads the record).
#[derive(Debug)]
pub struct OpSplit {
    settings: OpSplitSettings,
    net: Arc<CompiledNetwork>,
    /// Built at the first burn, before its cells are shared out, so the
    /// tables are read once and a missing one stops the run as an error.
    burner: OnceLock<Result<SplitBurner, String>>,
    record: Mutex<SplitTry>,
    /// The burn states of the first try of the current step, for its
    /// retries (`#2205`).
    retry: Mutex<Option<RetryCache>>,
    /// Cells burned again at MESA's tolerance, over every try of the run.
    fallback_cells: AtomicU64,
    /// Integrator steps of those burns, over every try of the run.
    fallback_steps: AtomicU64,
    /// Maximum `|sum_out / sum_in - 1.0|` observed across accepted split-burn
    /// cells (stored as `f64::to_bits`).
    max_sum_drift: AtomicU64,
    /// The run's `eosDT` controls, for the burn's degeneracy.
    eos_cfg: spyres_eos::EosConfig,
    /// Optional receipt handle for `op_split_burn` / `op_split_burn_min_t`.
    receipts: Option<crate::receipts::ReceiptHandle>,
    /// `0` = unrecorded, `1` = waiting on hot cell, `2` = taken on hot cell.
    receipt_state: AtomicU8,
}

/// The states each hot cell's burn passed through in the first try of a
/// step (start `age`, time step `dt`), with the start it burned from. A
/// retry burns the same cells from the same start over a shorter time, so
/// [`SplitBurner::burn_reusing`] resumes each from the last state a burn
/// of the shorter time shares, with the same bits.
/// A hot cell's first-try burn: `ln T`, `ln rho`, the mass fractions it
/// started from, and the states it passed through.
type KeptCell = (f64, f64, Vec<f64>, Vec<BurnSnap>);

#[derive(Debug)]
struct RetryCache {
    age: u64,
    dt: f64,
    /// Per cell; `None` for a cell not burned in the first try.
    cells: Vec<Option<KeptCell>>,
}

impl RetryCache {
    /// The first try of the step from `state` over `dt`: the cells `hot`
    /// burned from the mass fractions `starts` through the states `snaps`.
    fn kept(
        state: &State,
        dt: f64,
        hot: &[usize],
        starts: Vec<Vec<f64>>,
        snaps: Vec<Vec<BurnSnap>>,
    ) -> Self {
        let mut cells: Vec<Option<KeptCell>> =
            (0..state.n_zones()).map(|_| None).collect();
        for ((&k, x), sn) in hot.iter().zip(starts).zip(snaps) {
            cells[k] = Some((state.ln_t[k], state.ln_rho[k], x, sn));
        }
        Self {
            age: state.age.to_bits(),
            dt,
            cells,
        }
    }

    /// The first try's states of cell `k` if it burned from the same
    /// `ln T`, `ln rho` and mass fractions `x` as `state` gives it now, bit
    /// for bit.
    fn states(
        &self,
        state: &State,
        k: usize,
        x: &[f64],
    ) -> Option<&[BurnSnap]> {
        let (lt, lr, x0, sn) = self.cells.get(k)?.as_ref()?;
        let same = lt.to_bits() == state.ln_t[k].to_bits()
            && lr.to_bits() == state.ln_rho[k].to_bits()
            && x0.len() == x.len()
            && x0.iter().zip(x).all(|(a, b)| a.to_bits() == b.to_bits());
        same.then_some(sn.as_slice())
    }
}

/// A run's shared split burn.
pub type SharedOpSplit = Arc<OpSplit>;

impl OpSplit {
    /// The split burn on the run's network `net`, which carries the
    /// star's strong-rate cut, fake Fe56 electron-capture settings and
    /// rate factors.
    #[must_use]
    pub fn new(settings: OpSplitSettings, net: &Arc<CompiledNetwork>) -> Self {
        Self {
            settings,
            net: Arc::clone(net),
            burner: OnceLock::new(),
            record: Mutex::new(SplitTry::default()),
            retry: Mutex::new(None),
            fallback_cells: AtomicU64::new(0),
            fallback_steps: AtomicU64::new(0),
            max_sum_drift: AtomicU64::new(0.0_f64.to_bits()),
            eos_cfg: spyres_eos::EosConfig::default(),
            receipts: None,
            receipt_state: AtomicU8::new(0),
        }
    }

    /// Attaches the run's receipt handle so [`Self::burn`] records
    /// `op_split_burn` and `op_split_burn_min_t` where the threshold is
    /// compared against the cells.
    #[must_use]
    pub fn with_receipts(
        mut self,
        receipts: Option<crate::receipts::ReceiptHandle>,
    ) -> Self {
        self.receipts = receipts;
        self
    }

    /// The split burn under the run's `eosDT` controls `cfg` (the defaults
    /// unless set), so each cell burns on the structure's gas law.
    #[must_use]
    pub fn with_eos_config(mut self, cfg: spyres_eos::EosConfig) -> Self {
        self.eos_cfg = cfg;
        self
    }

    /// Cells burned again at MESA's tolerance after reaching the cap
    /// ([`OpSplitSettings::mesa_fallback`]) and the integrator steps of
    /// those burns, summed over every try so far, kept or not.
    #[must_use]
    pub fn fallback_totals(&self) -> (u64, u64) {
        (
            self.fallback_cells.load(Ordering::Relaxed),
            self.fallback_steps.load(Ordering::Relaxed),
        )
    }

    /// Maximum `|sum_out / sum_in - 1.0|` observed before scaling across all
    /// split-burn cells of this engine so far.
    #[must_use]
    pub fn max_sum_drift(&self) -> f64 {
        f64::from_bits(self.max_sum_drift.load(Ordering::Relaxed))
    }

    /// The settings.
    #[must_use]
    pub fn settings(&self) -> OpSplitSettings {
        self.settings
    }

    /// Burns cell `k` (start mass fractions `x`, `(ln T, ln rho)` at the
    /// start) over `dt` at [`TOLERANCE_FACTOR`].
    /// With `reuse`, the states of the cell's burn in the first try of
    /// the step, or with `keep`, that burn's states returned. A burn that
    /// reaches the cap is burned again at MESA's tolerance when
    /// [`OpSplitSettings::mesa_fallback`] is on (the third value: the
    /// steps of that burn when it was).
    #[allow(clippy::too_many_arguments)]
    fn burn_cell(
        &self,
        burner: &SplitBurner,
        x: &[f64],
        (ln_t, ln_rho): (f64, f64),
        k: usize,
        dt: f64,
        reuse: Option<&[BurnSnap]>,
        keep: bool,
    ) -> Result<(BurnedCell, Vec<BurnSnap>, Option<usize>), EngineError> {
        let fail = |e: String| EngineError::Component {
            component: "star-op-split-burn",
            message: format!("zone {k}: {e}"),
        };
        let c = SplitBurnControls {
            eps: self.settings.burn.eps * TOLERANCE_FACTOR,
            odescal: self.settings.burn.odescal * TOLERANCE_FACTOR,
            ..self.settings.burn
        };
        let (mut b, mut snaps) = burner
            .burn_reusing(
                x,
                ln_t,
                ln_rho,
                dt,
                &c,
                self.settings.neu,
                reuse,
                keep,
            )
            .map_err(fail)?;
        let mut own_fallback = None;
        if b.capped && self.settings.mesa_fallback {
            let mut m = burner
                .burn(
                    x,
                    ln_t,
                    ln_rho,
                    dt,
                    &self.settings.burn,
                    Some(STPTRY),
                    self.settings.neu,
                )
                .map_err(fail)?;
            let own = m.steps;
            m.steps += b.steps;
            m.evals = (m.evals.0 + b.evals.0, m.evals.1 + b.evals.1);
            m.eos_calls += b.eos_calls;
            m.max_dln_ye = m.max_dln_ye.max(b.max_dln_ye);
            m.restarted = true;
            b = m;
            snaps = Vec::new();
            own_fallback = Some(own);
        }
        match finalize_burned_sum(x, dt, &mut b.cell, |xi, xo| {
            burner.q_dy(xi, xo)
        }) {
            Ok(drift) => {
                fetch_max_f64(&self.max_sum_drift, drift);
                Ok((b, snaps, own_fallback))
            }
            Err(first_drift) => {
                // Repeat once with a tighter tolerance (no reused cache).
                let tight = SplitBurnControls {
                    eps: c.eps * OPSPLIT_DRIFT_RETRY_FACTOR,
                    odescal: c.odescal * OPSPLIT_DRIFT_RETRY_FACTOR,
                    ..self.settings.burn
                };
                let mut r = burner
                    .burn(
                        x,
                        ln_t,
                        ln_rho,
                        dt,
                        &tight,
                        Some(STPTRY),
                        self.settings.neu,
                    )
                    .map_err(fail)?;
                r.steps += b.steps;
                r.evals = (r.evals.0 + b.evals.0, r.evals.1 + b.evals.1);
                r.eos_calls += b.eos_calls;
                r.max_dln_ye = r.max_dln_ye.max(b.max_dln_ye);
                r.restarted = true;
                match finalize_burned_sum(x, dt, &mut r.cell, |xi, xo| {
                    burner.q_dy(xi, xo)
                }) {
                    Ok(drift) => {
                        fetch_max_f64(&self.max_sum_drift, drift);
                        Ok((r, Vec::new(), own_fallback))
                    }
                    Err(second_drift) => {
                        Err(EngineError::Solve(SolveError::NotConverged {
                            iterations: 0,
                            detail: Some(format!(
                                "op_split_burn_sum_drift: zone {k} \
                                 first_drift={first_drift:.3e} \
                                 retry_drift={second_drift:.3e} > \
                                 {OPSPLIT_SUM_DRIFT_LIMIT:.1e}"
                            )),
                        }))
                    }
                }
            }
        }
    }

    /// The burns of the cells `hot` of `state` over `dt`, each from the
    /// states of the step's first try when this is a retry (same start
    /// age, shorter `dt`) and the cell starts as it did then, bit for bit
    /// (`#2205`); the first try of a step keeps its burns' states. Per
    /// cell, also the steps of its burn at MESA's tolerance if it fell
    /// back to it.
    fn burn_cells(
        &self,
        burner: &SplitBurner,
        state: &State,
        dt: f64,
        hot: &[usize],
    ) -> Result<(Vec<BurnedCell>, Vec<Option<usize>>), EngineError> {
        let ns = state.x.n_species();
        let starts: Vec<Vec<f64>> = hot
            .iter()
            .map(|&k| (0..ns).map(|s| state.x.get(s, k)).collect())
            .collect();
        let cache = self
            .retry
            .lock()
            .ok()
            .and_then(|mut c| c.take())
            .filter(|c| c.age == state.age.to_bits() && dt < c.dt);
        let keep = cache.is_none();
        let outs = hot
            .par_iter()
            .zip(starts.par_iter())
            .map(|(&k, x)| {
                self.burn_cell(
                    burner,
                    x,
                    (state.ln_t[k], state.ln_rho[k]),
                    k,
                    dt,
                    cache.as_ref().and_then(|c| c.states(state, k, x)),
                    keep,
                )
            })
            .collect::<Result<Vec<(BurnedCell, Vec<BurnSnap>, Option<usize>)>, _>>()?;
        let mut snaps = Vec::with_capacity(outs.len());
        let mut fell_back = Vec::with_capacity(outs.len());
        let outs: Vec<BurnedCell> = outs
            .into_iter()
            .map(|(b, sn, f)| {
                snaps.push(sn);
                fell_back.push(f);
                b
            })
            .collect();
        let next = if keep {
            Some(RetryCache::kept(state, dt, hot, starts, snaps))
        } else {
            cache
        };
        if let Ok(mut c) = self.retry.lock() {
            *c = next;
        }
        Ok((outs, fell_back))
    }

    /// Burns the cells of `state` at or above `min_t` alone for `dt` at
    /// the state's density and temperature (the try's start), writes the
    /// burned composition into `state` and records the try. The
    /// integrator steps of the cells are counted in `work` as
    /// [`WorkEvent::BurnSubsteps`].
    ///
    /// A cell that reaches `burn_steps_hard_limit` keeps the truncated
    /// burn and is counted in [`SplitTry::capped_cells`], for the limits
    /// to reject the try.
    ///
    /// # Errors
    /// A cell whose burn fails otherwise stops the run, as MESA's
    /// `mesa_error` after a failed `do_burn` does (`struct_burn_mix.f90:
    /// 106-110, 923-929`), and so does a table the burn cannot read.
    pub fn burn(
        &self,
        state: &mut State,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let burner = self
            .burner
            .get_or_init(|| {
                SplitBurner::new(Arc::clone(&self.net))
                    .map(|b| b.with_eos_config(self.eos_cfg))
            })
            .as_ref()
            .map_err(|e| EngineError::Component {
                component: "star-op-split-burn",
                message: e.clone(),
            })?;
        let nz = state.n_zones();
        // `T_start(k) >= op_split_burn_min_T` (`struct_burn_mix.f90:860,
        // 882`), `T = exp(lnT)`.
        let min_t = self.settings.min_t;
        let cells: Vec<bool> = state
            .ln_t
            .iter()
            .map(|lt| Exact::exp(*lt) >= min_t)
            .collect();
        let hot: Vec<usize> = (0..nz).filter(|&k| cells[k]).collect();
        if let Some(rc) = &self.receipts {
            let prev = self.receipt_state.load(Ordering::Acquire);
            let next = if hot.is_empty() { 1_u8 } else { 2_u8 };
            if next > prev {
                let at = "crates/spyres-next-star/src/opsplit.rs:463";
                rc.take(
                    "op_split_burn",
                    crate::receipts::ReceiptValue::Bool(true),
                    "OpSplit::burn",
                    at,
                );
                if hot.is_empty() {
                    rc.wait(
                        "op_split_burn_min_t",
                        "T_start >= op_split_burn_min_T",
                        "OpSplit::burn",
                        at,
                    );
                } else {
                    rc.take(
                        "op_split_burn_min_t",
                        crate::receipts::ReceiptValue::Float(min_t),
                        "OpSplit::burn",
                        at,
                    );
                }
                self.receipt_state.store(next, Ordering::Release);
            }
        }
        let x_start = state.x.clone();
        let (outs, fell_back) = self.burn_cells(burner, state, dt, &hot)?;
        let fallback_cells = fell_back.iter().flatten().count();
        let fallback_steps: usize = fell_back.iter().flatten().sum();
        self.fallback_cells.fetch_add(
            u64::try_from(fallback_cells).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.fallback_steps.fetch_add(
            u64::try_from(fallback_steps).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        let mut avg_eps = vec![0.0; nz];
        let mut avg_eps_neu = vec![0.0; nz];
        let mut num_iters = vec![0; nz];
        let (mut max_steps, mut max_integrator_steps) = (0, 0);
        let (mut evals, mut eos_calls, mut substeps) = ((0, 0), 0, 0);
        let (mut capped_cells, mut restarted_cells) = (0, 0);
        let mut max_dln_ye = 0.0_f64;
        for (&k, o) in hot.iter().zip(&outs) {
            for (s, v) in o.cell.x_end.iter().enumerate() {
                state.x.species_mut(s)[k] = *v;
            }
            avg_eps[k] = o.cell.avg_eps_nuc;
            avg_eps_neu[k] = o.cell.eps_neu_total;
            num_iters[k] = if o.capped {
                capped_cells += 1;
                self.settings.burn.max_steps.saturating_add(1)
            } else {
                o.cell.accepted
            };
            max_steps = max_steps.max(o.cell.accepted);
            max_integrator_steps = max_integrator_steps.max(o.steps);
            substeps += o.steps;
            evals = (evals.0 + o.evals.0, evals.1 + o.evals.1);
            eos_calls += o.eos_calls;
            max_dln_ye = max_dln_ye.max(o.max_dln_ye);
            restarted_cells += usize::from(o.restarted);
        }
        if restarted_cells > 0 && crate::diag::enabled() {
            crate::diag::set(
                "split_restart",
                format!(
                    "{restarted_cells} cell(s) burned again from MESA's \
                     first substep"
                ),
            );
        }
        if fallback_cells > 0 && crate::diag::enabled() {
            crate::diag::set(
                "split_fallback",
                format!(
                    "{fallback_cells} capped cell(s) burned again at MESA's \
                     tolerance"
                ),
            );
        }
        work.record(
            WorkEvent::BurnSubsteps,
            u64::try_from(substeps).unwrap_or(u64::MAX),
        );
        let x_burned = state.x.clone();
        let mut rec = self.record.lock().map_err(|_| poisoned())?;
        *rec = SplitTry {
            key: Some((state.age, dt)),
            cells,
            avg_eps,
            avg_eps_neu,
            x_burned,
            x_start,
            ln_rho: state.ln_rho.clone(),
            ln_t: state.ln_t.clone(),
            max_steps,
            max_integrator_steps,
            evals,
            eos_calls,
            max_dln_ye,
            num_iters,
            capped_cells,
            restarted_cells,
            fallback_cells,
        };
        Ok(())
    }

    /// The record of the last try.
    ///
    /// # Errors
    /// When the record is poisoned.
    pub fn record(&self) -> Result<SplitTry, EngineError> {
        self.record
            .lock()
            .map(|r| r.clone())
            .map_err(|_| poisoned())
    }

    /// Replaces the stored try record in unit tests without needing EOS tables.
    #[cfg(test)]
    pub(crate) fn set_record_for_test(&self, rec: SplitTry) {
        *self.record.lock().expect("lock") = rec;
    }

    /// `burn_avg_epsnuc` per cell and the cells it applies to, for the
    /// structure, when the last try burned a state of `nz` cells (a
    /// poisoned record is read as it stands).
    #[must_use]
    pub fn eps_of(&self, nz: usize) -> Option<(Vec<bool>, Vec<f64>)> {
        let r = self
            .record
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (r.cells.len() == nz).then(|| (r.cells.clone(), r.avg_eps.clone()))
    }
}

impl SplitTry {
    /// Total nuclear energy and reaction neutrino energy (erg) released by
    /// the cells burned alone in this try over step `dt` (s), weighted by
    /// cell masses `dm` (g).
    #[must_use]
    pub fn energies(&self, dm: &[f64], dt: f64) -> (f64, f64) {
        if self.cells.len() != dm.len() || self.avg_eps.len() != dm.len() {
            return (0.0, 0.0);
        }
        let (mut e, mut nu) = (0.0, 0.0);
        for (k, &hot) in self.cells.iter().enumerate() {
            if hot {
                e += dm[k] * self.avg_eps[k];
                nu += dm[k] * self.avg_eps_neu.get(k).copied().unwrap_or(0.0);
            }
        }
        (dt * e, dt * nu)
    }

    /// The EOS batch of the burned composition at the density and
    /// temperature of the burn, on species `sp`: MESA's `energy` after
    /// `do_burn` (`set_vars_if_needed`, `struct_burn_mix.f90:112`).
    #[must_use]
    pub fn burned_batch(
        &self,
        sp: &crate::species::Species,
    ) -> spyres_next_engine::micro::ThermoBatch {
        let nz = self.ln_t.len();
        let mut b = spyres_next_engine::micro::ThermoBatch {
            first_zone: 0,
            ln_rho: self.ln_rho.clone(),
            ln_t: self.ln_t.clone(),
            x: self.x_burned.clone(),
            ..Default::default()
        };
        b.abar.resize(nz, 0.0);
        b.zbar.resize(nz, 0.0);
        for k in 0..nz {
            (b.abar[k], b.zbar[k]) =
                crate::physics::abar_zbar(sp, &self.x_burned, k);
        }
        b
    }

    /// Compact EOS/network batch of only the `zones` burned alone, at their
    /// start `(ln_rho, ln_t)` and post-burn `x_burned` (matching MESA's
    /// post-burn category evaluation at `struct_burn_mix.f90:1075-1125`).
    #[must_use]
    pub fn burned_batch_zones(
        &self,
        sp: &crate::species::Species,
        zones: &[usize],
    ) -> spyres_next_engine::micro::ThermoBatch {
        let n = zones.len();
        let ns = self.x_burned.n_species();
        let mut x = SpeciesMajor::zeros(ns, n);
        let mut ln_rho = Vec::with_capacity(n);
        let mut ln_t = Vec::with_capacity(n);
        for (i, &k) in zones.iter().enumerate() {
            ln_rho.push(self.ln_rho[k]);
            ln_t.push(self.ln_t[k]);
            for s in 0..ns {
                x.set(s, i, self.x_burned.get(s, k));
            }
        }
        let mut b = spyres_next_engine::micro::ThermoBatch {
            first_zone: 0,
            ln_rho,
            ln_t,
            x,
            ..Default::default()
        };
        b.abar.resize(n, 0.0);
        b.zbar.resize(n, 0.0);
        for i in 0..n {
            (b.abar[i], b.zbar[i]) = crate::physics::abar_zbar(sp, &b.x, i);
        }
        b
    }
}

fn poisoned() -> EngineError {
    EngineError::Component {
        component: "star-op-split-burn",
        message: "poisoned split-burn record".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::SplitTry;

    #[test]
    fn energies_sums_only_split_burned_cells_without_double_counting() {
        let rec = SplitTry {
            cells: vec![false, true, true],
            avg_eps: vec![99.0, 2.0, 3.0],
            avg_eps_neu: vec![77.0, 0.25, 0.5],
            ..SplitTry::default()
        };
        let dm = [10.0, 4.0, 6.0];
        let (e, nu) = rec.energies(&dm, 5.0);
        assert_eq!(e.to_bits(), (5.0_f64 * (4.0 * 2.0 + 6.0 * 3.0)).to_bits());
        assert_eq!(
            nu.to_bits(),
            (5.0_f64 * (4.0 * 0.25 + 6.0 * 0.5)).to_bits()
        );
    }

    #[test]
    fn energies_returns_zero_on_shape_mismatch() {
        let rec = SplitTry {
            cells: vec![true],
            avg_eps: vec![1.0],
            avg_eps_neu: vec![0.1],
            ..SplitTry::default()
        };
        assert_eq!(rec.energies(&[1.0, 2.0], 10.0), (0.0, 0.0));
    }

    #[test]
    fn finalize_burned_sum_scales_to_1e15_recomputes_heat_and_refuses_1e6() {
        use spyres_next_net::split_burn::SplitBurnCell;
        // 1. Small drift (7.5e-8, matching 12M m=2610 k=2077): scales sum back
        //    to sum_in within 1e-15 and sets avg_eps_nuc = q_dy(scaled) / dt - neu.
        let x_in = [0.40_f64, 0.60];
        let mut cell = SplitBurnCell {
            x_end: vec![0.40 + 3.0e-8, 0.60 + 4.5e-8],
            avg_eps_nuc: 0.0,
            eps_neu_total: 1.0e9,
            accepted: 22,
        };
        let q_coeffs = [1.0e17_f64, 2.0e17];
        let q_fn = |xi: &[f64], xo: &[f64]| -> f64 {
            (xo[0] - xi[0]) * q_coeffs[0] + (xo[1] - xi[1]) * q_coeffs[1]
        };
        let drift = super::finalize_burned_sum(&x_in, 10.0, &mut cell, q_fn)
            .expect("7.5e-8 drift must scale cleanly");
        assert!((drift - 7.5e-8).abs() <= 1.0e-15, "drift={drift:e}");
        let sum_after: f64 = cell.x_end.iter().sum();
        assert!(
            (sum_after - 1.0).abs() <= 1.0e-15,
            "sum_after={sum_after:.16}"
        );
        let expected_eps = q_fn(&x_in, &cell.x_end) / 10.0 - 1.0e9;
        let rel_eps = (cell.avg_eps_nuc - expected_eps).abs()
            / expected_eps.abs().max(1.0);
        assert!(rel_eps <= 1.0e-12, "rel_eps={rel_eps:e}");

        // 2. Drift > 1e-6 (e.g. 2e-6) must return Err to refuse the try.
        let mut bad = SplitBurnCell {
            x_end: vec![0.40 + 1.0e-6, 0.60 + 1.0e-6],
            avg_eps_nuc: 0.0,
            eps_neu_total: 0.0,
            accepted: 10,
        };
        let err = super::finalize_burned_sum(&x_in, 10.0, &mut bad, q_fn)
            .expect_err("drift > 1e-6 must refuse");
        assert!(err > super::OPSPLIT_SUM_DRIFT_LIMIT, "err={err:e}");
    }

    #[test]
    fn burned_batch_zones_extracts_exact_subset_bit_for_bit() {
        let sp = crate::species::Species::new(
            vec!["h1".to_owned(), "he4".to_owned(), "si28".to_owned()],
            vec![1.0, 4.0, 28.0],
            vec![1.0, 2.0, 14.0],
        )
        .expect("species");
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(3, 4);
        for k in 0..4 {
            let a = 0.1 * f64::from(u32::try_from(k).expect("small k"));
            x.set(0, k, a);
            x.set(1, k, 0.5 - a);
            x.set(2, k, 0.5);
        }
        let rec = SplitTry {
            cells: vec![false, true, false, true],
            x_burned: x,
            ln_rho: vec![1.0, 2.0, 3.0, 4.0],
            ln_t: vec![18.0, 21.0, 19.0, 22.0],
            ..SplitTry::default()
        };
        let full = rec.burned_batch(&sp);
        let sub = rec.burned_batch_zones(&sp, &[1, 3]);
        assert_eq!(sub.ln_rho, vec![2.0, 4.0]);
        assert_eq!(sub.ln_t, vec![21.0, 22.0]);
        for (i, &k) in [1usize, 3].iter().enumerate() {
            assert_eq!(sub.abar[i].to_bits(), full.abar[k].to_bits());
            assert_eq!(sub.zbar[i].to_bits(), full.zbar[k].to_bits());
            for s in 0..3 {
                assert_eq!(
                    sub.x.get(s, i).to_bits(),
                    full.x.get(s, k).to_bits()
                );
            }
        }
    }
}
