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
//! (`net/private/net_burn.f90:242-243`): fewer substeps, and as accurate on
//! the measured steps except one cell (`#2348`). The degeneracy comes from
//! one equation-of-state call per cell (`#2349`), and the reaction
//! neutrinos are integrated over the burn ([`OpSplitSettings::neu`],
//! `#2347`).

use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use spyres_next_engine::error::EngineError;
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_net::provider::CompiledNetwork;
use spyres_next_net::split_burn::{
    NeuLoss, SplitBurnControls, SplitBurner, TOLERANCE_FACTOR,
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
    /// Burned mass fractions, equal to the start composition outside
    /// `cells`.
    pub x_burned: SpeciesMajor,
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

    /// Burns the cells of `state` at or above `min_t` alone for `dt` at
    /// the state's density and temperature (the try's start), writes the
    /// burned composition into `state` and records the try. The
    /// integrator steps of the cells are counted in `work` as
    /// [`WorkEvent::BurnSubsteps`].
    ///
    /// # Errors
    /// A cell whose burn fails stops the run, as MESA's `mesa_error` after
    /// a failed `do_burn` does (`struct_burn_mix.f90:106-110, 923-929`),
    /// and so does a table the burn cannot read.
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
        let starts: Vec<Vec<f64>> = hot
            .iter()
            .map(|&k| (0..ns).map(|s| state.x.get(s, k)).collect())
            .collect();
        let ctl = SplitBurnControls {
            eps: self.settings.burn.eps * TOLERANCE_FACTOR,
            odescal: self.settings.burn.odescal * TOLERANCE_FACTOR,
            ..self.settings.burn
        };
        let outs = hot
            .par_iter()
            .zip(starts.par_iter())
            .map(|(&k, x)| {
                burner
                    .burn(
                        x,
                        state.ln_t[k],
                        state.ln_rho[k],
                        dt,
                        &ctl,
                        None,
                        self.settings.neu,
                    )
                    .map_err(|e| EngineError::Component {
                        component: "star-op-split-burn",
                        message: format!("zone {k}: {e}"),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut avg_eps = vec![0.0; nz];
        let (mut max_steps, mut max_integrator_steps) = (0, 0);
        let (mut evals, mut eos_calls, mut substeps) = ((0, 0), 0, 0);
        let mut max_dln_ye = 0.0_f64;
        for (&k, o) in hot.iter().zip(&outs) {
            for (s, v) in o.cell.x_end.iter().enumerate() {
                state.x.species_mut(s)[k] = *v;
            }
            avg_eps[k] = o.cell.avg_eps_nuc;
            max_steps = max_steps.max(o.cell.accepted);
            max_integrator_steps = max_integrator_steps.max(o.steps);
            substeps += o.steps;
            evals = (evals.0 + o.evals.0, evals.1 + o.evals.1);
            eos_calls += o.eos_calls;
            max_dln_ye = max_dln_ye.max(o.max_dln_ye);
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
            x_burned,
            ln_rho: state.ln_rho.clone(),
            ln_t: state.ln_t.clone(),
            max_steps,
            max_integrator_steps,
            evals,
            eos_calls,
            max_dln_ye,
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
