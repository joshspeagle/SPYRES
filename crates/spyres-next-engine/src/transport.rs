// SPDX-License-Identifier: GPL-3.0-or-later
//! Mixing, element diffusion and angular-momentum transport (prototypes
//! `P-SPLIT` for mixing and `P-DIFF` for diffusion).
//!
//! Transport runs either inside the Newton solve (declaring composition or
//! `omega` unknowns through [`RowContributor`]) or as a split operator with
//! an optional corrector.

use spyres_next_num::{CostCounters, MathPolicy};

use crate::assembly::RowContributor;
use crate::budget::EstimatorTerm;
use crate::error::EngineError;
use crate::products::StepProducts;
use crate::recipe::Component;
use crate::state::{Derived, State};

/// Corrector applied to a split transport operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Corrector {
    /// Plain splitting.
    None,
    /// Spectral deferred correction with the given number of sweeps.
    Sdc(u8),
    /// Zones flagged by the Damkohler screen are solved as one coupled set.
    CoupledSet,
}

/// Where the transport operator runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportMode {
    /// Inside the Newton solve.
    InNewton,
    /// As a split operator.
    Split(Corrector),
}

/// The transport component of a recipe.
///
/// Contract: the operator conserves the mass of every species and the
/// total angular momentum to round-off; mass fractions stay in `[0, 1]`
/// and sum to one by construction of the scheme, not by clipping. In
/// [`TransportMode::InNewton`] it declares its unknowns and adds rows; in
/// [`TransportMode::Split`] the engine calls `split_step` at the stages the
/// splitting names, with `derived` fresh for the `state` it receives.
/// `estimate` reports the lag error it introduces
/// ([`crate::budget::ErrorSource::Lag`]) or, for a split operator whose
/// effect on the structure does not shrink with the step (instantaneous
/// mixing across a composition jump), the structure jump as a splitting
/// error ([`crate::budget::ErrorSource::Split`]); the engine then decides
/// by the stall rule of [`crate::engine`] whether shortening the step can
/// cure it.
pub trait Transport<P: MathPolicy>: Component + RowContributor<P> {
    /// Where the operator runs.
    fn mode(&self) -> TransportMode;

    /// Advances `state` by `dt` (s) with coefficients from `derived` and
    /// the products earlier stages of the try wrote (`products`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when a transport solve fails.
    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError>;

    /// At a [`crate::split::SplitOp::Premix`] stage: mixes the convective
    /// zones of the trial `state` into the cells next to them before the
    /// try's other stages, with `derived` fresh for `state` (`#2225`).
    /// The default does nothing; a recipe that uses it puts the stage in
    /// its sequence.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when premixing fails.
    fn premix(
        &mut self,
        _state: &mut State,
        _derived: &Derived,
        _dt: f64,
        _work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    /// Whether [`Transport::split_step`] reads `derived` (default `true`).
    /// When it does not, the engine does not refresh the shared
    /// microphysics before the split step, and the `derived` it passes may
    /// belong to an earlier state (`#2225`).
    fn reads_derived(&self) -> bool {
        true
    }

    /// Error estimate of the last step.
    fn estimate(&self) -> EstimatorTerm;
    /// Writes the mixing products of the last try ([`StepProducts`]: the
    /// coefficient and type per face, convective boundaries). Called at
    /// the end of every try into emptied lists; the default writes none.
    fn write_products(&self, _out: &mut StepProducts) {}

    /// During a remesh, before [`Component::on_remesh`]: hands the
    /// operator `carry`, which takes `ln rho`, `ln T` per cell of the old
    /// mesh through the same reconstruction as the state (the remesher's
    /// [`crate::mesh::Mesh::remap_vector`], energy-solve shift included)
    /// and returns them on the new mesh, or `None` when the mesh cannot
    /// carry them. `new_dm` (g) are the new cell masses. An operator that
    /// keeps states of its own between steps (for a prediction) carries
    /// them here, so that they share the current state's reconstruction
    /// error (`#2225`). The default carries nothing.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when `carry` fails.
    fn carry_through_remesh(
        &mut self,
        _new_dm: &[f64],
        _carry: &mut CarryFn<'_>,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    /// After a remesh, as [`Transport::carry_through_remesh`] for a
    /// composition the operator keeps of its own (a multistep method's
    /// previous start, `#2226`): `carry` takes old-mesh mass fractions
    /// through the remesher's reconstruction to the new mesh, `None` when
    /// it cannot. The default carries nothing.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when `carry` fails.
    fn carry_composition_through_remesh(
        &mut self,
        _carry: &mut CarryXFn<'_>,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    /// After each split structure solve, with the trial state: a split
    /// operator that corrects its result for the structure's change (for
    /// example a composition solved at predicted `rho`, `T`) does it here.
    /// Returns whether it changed `trial`, so the engine renews the
    /// microphysics of changed zones. The default changes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the correction fails.
    fn after_structure(
        &mut self,
        _trial: &mut State,
    ) -> Result<bool, EngineError> {
        Ok(false)
    }

    /// Once per try of `dt` (s), after its last stage and before the
    /// physics' end of the try: an operator that acts on the solved trial
    /// once (for example a transport MESA runs after its structure solve)
    /// does it here. It must not change the microphysics' inputs. The
    /// default changes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when it fails; a recoverable solve error
    /// retries the step.
    fn end_try(
        &mut self,
        _trial: &mut State,
        _dt: f64,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    /// Whether the structure stage that follows is to be skipped, because
    /// this operator's last pass left the state alone and judged another
    /// structure solve unnecessary. Reading clears the request; the
    /// default never skips.
    fn skip_structure(&mut self) -> bool {
        false
    }
}

/// New-mesh `(ln rho, ln T)`, `None` when they cannot be carried
/// ([`Transport::carry_through_remesh`]).
pub type Carried = Option<(Vec<f64>, Vec<f64>)>;

/// See [`Transport::carry_through_remesh`]: old-mesh `(ln rho, ln T)` to
/// new-mesh values.
pub type CarryFn<'a> =
    dyn FnMut(&[f64], &[f64]) -> Result<Carried, EngineError> + 'a;

/// See [`Transport::carry_composition_through_remesh`]: old-mesh mass
/// fractions to new-mesh ones.
pub type CarryXFn<'a> = dyn FnMut(
        &crate::state::SpeciesMajor,
    ) -> Result<Option<crate::state::SpeciesMajor>, EngineError>
    + 'a;
