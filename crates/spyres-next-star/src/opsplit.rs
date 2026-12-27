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
//! A cell whose burn reaches `burn_steps_hard_limit` at
//! [`TOLERANCE_FACTOR`] is burned once more from its start at
//! [`FALLBACK_TOLERANCE_FACTOR`] (`#2348`, `#2349`): the absolute
//! tolerance `eps odescal` can sit above a quasi-equilibrium neutron
//! abundance, and the clamp of a negative abundance to `1e-30` then puts a
//! kink into the trial states that stalls the integrator's step-size
//! control (see [`FALLBACK_TOLERANCE_FACTOR`]). A cell that reaches the
//! cap at both factors leaves a truncated burn in the try, which the
//! timestep limits always reject with MESA's documented retry
//! (`num_burn_solver_steps hard limit`, `star/private/timestep.f90:
//! 383-424`; [`crate::mesa_limits`]); MESA's own `netint` keeps the
//! truncated burn (`net/private/net_burn_support.f90:146-150`), so its
//! retry never fires.

use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use spyres_next_engine::error::EngineError;
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_net::provider::CompiledNetwork;
use spyres_next_net::split_burn::{
    BurnedCell, NeuLoss, SplitBurnControls, SplitBurner,
    FALLBACK_TOLERANCE_FACTOR, TOLERANCE_FACTOR,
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
    /// for a cell whose burn reached the cap at both tolerance factors, so
    /// that `check_burn_steps_limit` sees it above the hard limit.
    pub num_iters: Vec<usize>,
    /// Cells burned a second time at [`FALLBACK_TOLERANCE_FACTOR`].
    pub fallback_cells: usize,
    /// Cells whose burn reached the cap at both factors: the try holds a
    /// truncated burn and must not be accepted.
    pub capped_cells: usize,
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
        }
    }

    /// The settings.
    #[must_use]
    pub fn settings(&self) -> OpSplitSettings {
        self.settings
    }

    /// Burns cell `k` (start mass fractions `x`, `(ln T, ln rho)` at the
    /// start) over `dt` at [`TOLERANCE_FACTOR`]; when that burn reaches the
    /// step cap, burns it again from the same start at
    /// [`FALLBACK_TOLERANCE_FACTOR`] and returns that burn with the capped
    /// one, whose work was spent too.
    fn burn_cell(
        &self,
        burner: &SplitBurner,
        x: &[f64],
        (ln_t, ln_rho): (f64, f64),
        k: usize,
        dt: f64,
    ) -> Result<(BurnedCell, Option<BurnedCell>), EngineError> {
        let burn = |factor: f64| {
            let c = SplitBurnControls {
                eps: self.settings.burn.eps * factor,
                odescal: self.settings.burn.odescal * factor,
                ..self.settings.burn
            };
            burner
                .burn(x, ln_t, ln_rho, dt, &c, None, self.settings.neu)
                .map_err(|e| EngineError::Component {
                    component: "star-op-split-burn",
                    message: format!("zone {k}: {e}"),
                })
        };
        let first = burn(TOLERANCE_FACTOR)?;
        if !first.capped {
            return Ok((first, None));
        }
        Ok((burn(FALLBACK_TOLERANCE_FACTOR)?, Some(first)))
    }

    /// Burns the cells of `state` at or above `min_t` alone for `dt` at
    /// the state's density and temperature (the try's start), writes the
    /// burned composition into `state` and records the try. The
    /// integrator steps of the cells are counted in `work` as
    /// [`WorkEvent::BurnSubsteps`].
    ///
    /// A cell that reaches `burn_steps_hard_limit` is burned again from
    /// its start at [`FALLBACK_TOLERANCE_FACTOR`]; the work of both burns
    /// is counted. A cell that reaches it again keeps the truncated burn
    /// and is counted in [`SplitTry::capped_cells`], for the limits to
    /// reject the try.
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
            .get_or_init(|| SplitBurner::new(Arc::clone(&self.net)))
            .as_ref()
            .map_err(|e| EngineError::Component {
                component: "star-op-split-burn",
                message: e.clone(),
            })?;
        let nz = state.n_zones();
        let ns = state.x.n_species();
        // `T_start(k) >= op_split_burn_min_T` (`struct_burn_mix.f90:860,
        // 882`), `T = exp(lnT)`.
        let min_t = self.settings.min_t;
        let cells: Vec<bool> = state
            .ln_t
            .iter()
            .map(|lt| Exact::exp(*lt) >= min_t)
            .collect();
        let hot: Vec<usize> = (0..nz).filter(|&k| cells[k]).collect();
        let x_start = state.x.clone();
        let starts: Vec<Vec<f64>> = hot
            .iter()
            .map(|&k| (0..ns).map(|s| state.x.get(s, k)).collect())
            .collect();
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
                )
            })
            .collect::<Result<Vec<(BurnedCell, Option<BurnedCell>)>, _>>()?;
        let mut avg_eps = vec![0.0; nz];
        let mut avg_eps_neu = vec![0.0; nz];
        let mut num_iters = vec![0; nz];
        let (mut max_steps, mut max_integrator_steps) = (0, 0);
        let (mut evals, mut eos_calls, mut substeps) = ((0, 0), 0, 0);
        let (mut fallback_cells, mut capped_cells) = (0, 0);
        let mut max_dln_ye = 0.0_f64;
        for (&k, (o, wasted)) in hot.iter().zip(&outs) {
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
            for b in std::iter::once(o).chain(wasted) {
                substeps += b.steps;
                evals = (evals.0 + b.evals.0, evals.1 + b.evals.1);
                eos_calls += b.eos_calls;
                max_dln_ye = max_dln_ye.max(b.max_dln_ye);
            }
            fallback_cells += usize::from(wasted.is_some());
        }
        if fallback_cells > 0 && crate::diag::enabled() {
            crate::diag::set(
                "split_fallback",
                format!(
                    "{fallback_cells} cell(s) burned again at tolerance \
                     factor {FALLBACK_TOLERANCE_FACTOR}, {capped_cells} \
                     capped at both"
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
            fallback_cells,
            capped_cells,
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
