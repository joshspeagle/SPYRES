// SPDX-License-Identifier: GPL-3.0-or-later
//! Split burning: every zone is burned by backward Euler as an operator
//! split stage, before the structure solve.
//!
//! The burn runs at the start-of-step density and temperature. The
//! structure solve that follows evaluates `eps_nuc` at its own iterate
//! with the post-burn composition, so the thermostat feedback
//! (`d eps / d T`) stays implicit; the mismatch between the energy released
//! in the burn and in the structure solve is a first-order splitting error.
//!
//! The estimate that the step controller sees is a MESA-style abundance
//! change limit (dimensionless): the largest change over the step of the
//! hydrogen and helium-4 mass fractions, relative in the centre cell
//! (`|Delta X| / max(X, x_floor)`, like MESA's limits on the central
//! abundances) and absolute in every other cell (like MESA's
//! `dX_nuc_drop_limit`). A relative limit everywhere would let the thin
//! hydrogen-burning shell, where `X` passes through every small value,
//! hold the step to a few years for the whole shell-burning phase.

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorSource, EstimatorTerm};
use spyres_next_engine::burn::{
    BurnBatch, BurnCoupling, BurnIntegrator, BurnRegime, BurnResult,
};
use spyres_next_engine::error::EngineError;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::Component;
use spyres_next_num::{CostCounters, MathPolicy};

use std::sync::Arc;

use crate::network::NetBurn;
use crate::physics::thermo_batch;
use crate::species::StarNetwork;

/// The split burn component.
#[derive(Debug, Clone)]
pub struct SplitBurn {
    /// When true the composition is frozen (used to relax the starting
    /// model to thermal equilibrium): the split step does nothing.
    pub frozen: bool,
    /// Floor of the relative abundance change (dimensionless).
    pub x_floor: f64,
    regimes: Vec<BurnRegime>,
    last: f64,
    net: Arc<StarNetwork>,
    integrator: NetBurn,
}

impl SplitBurn {
    /// A split burn; `frozen` disables composition changes.
    #[must_use]
    pub fn new(frozen: bool, x_floor: f64, net: Arc<StarNetwork>) -> Self {
        Self {
            frozen,
            x_floor,
            regimes: Vec::new(),
            last: 0.0,
            integrator: NetBurn::new(Arc::clone(&net)),
            net,
        }
    }
}

impl Component for SplitBurn {
    fn name(&self) -> &'static str {
        "star-split-burn"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Burn]
    }
}

impl<P: MathPolicy> RowContributor<P> for SplitBurn {
    type Scratch = ();
}

impl<P: MathPolicy> BurnCoupling<P> for SplitBurn {
    fn prepare(
        &mut self,
        state: &State,
        _: &Derived,
    ) -> Result<(), EngineError> {
        let tag = if self.frozen {
            BurnRegime::Inert
        } else {
            BurnRegime::Split
        };
        self.regimes = vec![tag; state.n_zones()];
        Ok(())
    }

    fn regimes(&self) -> &[BurnRegime] {
        &self.regimes
    }

    fn split_step(
        &mut self,
        state: &mut State,
        _products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.last = 0.0;
        if self.frozen {
            return Ok(());
        }
        let sp = &self.net.species;
        let mut start = thermo_batch(sp, state);
        if self.net.network().reads_eta() {
            start.eta = self.net.eta_of(state).map_err(|message| {
                EngineError::Component {
                    component: "star-split-burn",
                    message,
                }
            })?;
        }
        let batch = BurnBatch {
            ln_rho_end: start.ln_rho.clone(),
            ln_t_end: start.ln_t.clone(),
            start,
            dt,
            sensitivities: false,
        };
        let mut out = BurnResult::default();
        BurnIntegrator::<P>::burn(&self.integrator, &batch, &mut out, work)?;
        let mut change: f64 = 0.0;
        let centre = state.n_zones() - 1;
        for k in 0..=centre {
            let floor = if k == centre { self.x_floor } else { 1.0 };
            for s in [sp.h1, sp.he4] {
                let (old, new) = (state.x.get(s, k), out.x_end.get(s, k));
                change = change.max((new - old).abs() / old.max(floor));
            }
        }
        state.x = out.x_end;
        self.last = change;
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm {
            source: ErrorSource::Burn,
            value: self.last,
        }
    }
}
