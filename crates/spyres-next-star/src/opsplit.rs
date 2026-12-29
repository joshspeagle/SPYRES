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
//! - takes `energy_start` after the burn (`:302`), so the change of `e`
//!   with composition at the start density and temperature leaves the
//!   step's energy equation; MESA books it as
//!   `non_epsnuc_energy_change_from_split_burn` (`:100-117`,
//!   `evolve.f90:1320`).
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

use spyres_next_engine::error::EngineError;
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
    /// Per cell, MESA's `burn_num_iters`: total integrator steps of the
    /// cell (`o.steps`, including rejected substeps and any
    /// `split_restart` attempt; for a cell that fell back to MESA's
    /// tolerance, the winning fallback burn's own total steps; 0 outside
    /// `cells`), and `burn_steps_hard_limit + 1` for a cell whose burn
    /// reached the cap, so that `check_burn_steps_limit` sees it above the
    /// hard limit.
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

/// The run's split burn: settings, the network as a star sets it up, and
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
        let (b, snaps) = burner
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
        if !(b.capped && self.settings.mesa_fallback) {
            return Ok((b, snaps, None));
        }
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
        Ok((m, Vec::new(), Some(own)))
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
        for ((&k, o), &fb) in hot.iter().zip(&outs).zip(&fell_back) {
            for (s, v) in o.cell.x_end.iter().enumerate() {
                state.x.species_mut(s)[k] = *v;
            }
            avg_eps[k] = o.cell.avg_eps_nuc;
            avg_eps_neu[k] = o.cell.eps_neu_total;
            // Count total integrator steps (`o.steps`, including rejected
            // substeps and any `split_restart` attempt; or the winning
            // fallback burn's own total steps `fb`, not the abandoned capped
            // attempt) so MESA's `burn_steps_limit` (`10000`) /
            // `burn_steps_hard_limit` (`20000`) (`timestep.f90:411-424`) see
            // the real burn work per cell.
            num_iters[k] = if o.capped {
                capped_cells += 1;
                self.settings.burn.max_steps.saturating_add(1)
            } else {
                fb.unwrap_or(o.steps)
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
}
