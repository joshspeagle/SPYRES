// SPDX-License-Identifier: GPL-3.0-or-later
//! Burning: per-zone regime choice, the shared batched burn integrator, and
//! the coupling of burning to the structure solve (prototype `P-BURN`).
//!
//! A [`RegimePolicy`] tags each zone `Coupled` (composition in the Newton
//! block), `Condensed` (burned along the step's linear path in `ln rho`,
//! `ln T` with sensitivities, feeding the structure solve) or `Split`
//! (operator split with a consistent `d eps / d T`). A [`BurnCoupling`]
//! carries out all three; the `Condensed` and `Split` arms share one
//! [`BurnIntegrator`].

use spyres_next_num::{CostCounters, MathPolicy};

use crate::assembly::RowContributor;
use crate::budget::EstimatorTerm;
use crate::error::{EngineError, MicroError};
use crate::micro::ThermoBatch;
use crate::products::StepProducts;
use crate::recipe::Component;
use crate::state::{Derived, SpeciesMajor, State};

/// How a zone's burning couples to the structure solve this step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BurnRegime {
    /// No burning worth integrating (rates below the policy's threshold).
    #[default]
    Inert,
    /// Composition unknowns inside the Newton block.
    Coupled,
    /// Burned per zone along the step path, with sensitivities.
    Condensed,
    /// Operator split with a consistent `d eps / d T`.
    Split,
}

/// Per-zone timescales the regime policy decides from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegimeInputs {
    /// ln(T / K).
    pub ln_t: f64,
    /// Shortest nuclear timescale of the zone (s).
    pub tau_nuc: f64,
    /// Mixing timescale across the zone (s); infinite when radiative.
    pub tau_mix: f64,
    /// Step length (s).
    pub dt: f64,
}

/// Chooses a regime per zone (prototype `P-BURN`; Damkohler screen from
/// `P-SPLIT`).
///
/// Contract: a deterministic function of its inputs, so regime choices are
/// reproducible under `exact`.
pub trait RegimePolicy: Send + Sync {
    /// The regime for one zone.
    fn classify(&self, zone: &RegimeInputs) -> BurnRegime;
}

/// A batch of per-zone burns over one step.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BurnBatch {
    /// State at the start of the burn (composition and thermodynamics).
    pub start: ThermoBatch,
    /// ln(rho / g cm^-3) at the end of the step; the path is linear in
    /// `ln rho` and `ln T` between start and end.
    pub ln_rho_end: Vec<f64>,
    /// ln(T / K) at the end of the step.
    pub ln_t_end: Vec<f64>,
    /// Burn duration (s).
    pub dt: f64,
    /// Whether to integrate sensitivities to the end-point `ln rho`, `ln T`.
    pub sensitivities: bool,
}

/// Results of a batch of burns.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BurnResult {
    /// Mass fractions at the end of the burn, species-major.
    pub x_end: SpeciesMajor,
    /// Mean specific energy generation over the burn (erg g^-1 s^-1).
    pub eps_mean: Vec<f64>,
    /// Sensitivities `d(eps_mean)/d(ln rho_end, ln T_end)` per zone, when
    /// requested.
    pub d_eps_mean: Vec<[f64; 2]>,
    /// Substeps taken per zone.
    pub substeps: Vec<u32>,
}

/// The shared batched burn integrator (prototype `P-BURN`; `P-GPU` arms
/// (b) to (d) implement it on the GPU).
///
/// Contract: each zone's result depends only on that zone's inputs and the
/// policy, never on batch composition, lane mates or thread count; the
/// integrator counts substeps in [`CostCounters::burn_substeps`]. A zone
/// that fails to converge is an error naming the zone, never a clamped
/// abundance; an integrator without sensitivities returns
/// [`MicroError::Unsupported`] when they are requested.
pub trait BurnIntegrator<P: MathPolicy>: Send + Sync {
    /// Burns every zone of `batch`.
    ///
    /// # Errors
    ///
    /// Returns [`MicroError`] for a zone the integrator cannot complete.
    fn burn(
        &self,
        batch: &BurnBatch,
        out: &mut BurnResult,
        work: &mut CostCounters,
    ) -> Result<(), MicroError>;
}

/// The burn component of a recipe (prototype `P-BURN`: coupled, condensed
/// and split arms, selected per zone).
///
/// Contract: `prepare` tags every zone once per step, before the first
/// try; coupled zones add
/// composition unknowns and rows through [`RowContributor`]; condensed
/// zones are burned inside the residual evaluation; `split_step` advances
/// split zones over a split stage. `estimate` reports the burn-integration
/// error of the last step ([`crate::budget::ErrorSource::Burn`]).
pub trait BurnCoupling<P: MathPolicy>: Component + RowContributor<P> {
    /// Tags each zone's regime for the coming step and keeps the tags.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when a timescale cannot be computed.
    fn prepare(
        &mut self,
        state: &State,
        derived: &Derived,
    ) -> Result<(), EngineError>;

    /// The regime tags of the current step, one per zone.
    fn regimes(&self) -> &[BurnRegime];

    /// Advances split zones of `state` by `dt` (s), with the products
    /// earlier stages of the try wrote (`products`: the mixing a burn
    /// regime reads).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when a zone's burn fails.
    fn split_step(
        &mut self,
        state: &mut State,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError>;

    /// Burn-error estimate of the last step.
    fn estimate(&self) -> EstimatorTerm;
    /// Writes the burn products of the last try ([`StepProducts`]: the
    /// energy a split burn released per cell). Called at the end of every
    /// try after transport; the default writes none.
    fn write_products(&self, _out: &mut StepProducts) {}
}
