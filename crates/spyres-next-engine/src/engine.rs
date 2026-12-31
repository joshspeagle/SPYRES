// SPDX-License-Identifier: GPL-3.0-or-later
//! The step driver: one generic engine over a recipe, extras and a math
//! policy.
//!
//! This is the skeleton every prototype plugs into (`I0.11` builds the toy
//! star on it). Data flow of one step:
//!
//! 1. start-of-step hook;
//! 2. mesh plan and conservative remap, if the mesh asks; the remap's
//!    error estimate is charged to every try of the step;
//! 3. per-step preparation: physics (regime tags, boundaries, lagged
//!    terms) and burn regimes;
//! 4. tries, each from a fresh copy of the accepted state: the split
//!    sequence runs transport and burn half-steps and the structure solve.
//!    Before the solve every row contributor's `prepare_structure` runs
//!    once; the solve runs one Newton solve per integrator stage over the
//!    system assembled from every row contributor, with microphysics
//!    refreshed at each iterate;
//! 5. the error budget assesses every estimate of the try; the step-size
//!    limits are computed; the controller proposes to accept or reject on
//!    the sources that shrink with the step; an event inside the step
//!    shortens it; the check-model hook may reject or terminate; only then
//!    does the controller record the acceptance;
//! 6. acceptance swaps the double buffer.
//!
//! **Fresh microphysics.** The shared microphysics ([`Derived`]) carry
//! per-zone stamps. Whenever the trial state changes outside a refresh (the
//! reset before a retry, a split operator, the end of a structure solve)
//! the engine marks them stale, and it refreshes them before handing them
//! to any component. Every `&Derived` a component receives therefore
//! belongs to the state it receives with it. A Newton iterate is evaluated
//! in one pass ([`NonlinearSystem::evaluate`]): microphysics are refreshed
//! once for the residual and the Jacobian.
//!
//! **Failures.** A recoverable solve failure ([`SolveError::is_recoverable`]:
//! no convergence, divergence, non-finite values, a singular factorization,
//! a provider input out of domain on a trial state) is retried with the
//! controller's failure step; an input out of domain is counted by provider
//! and zone ([`Engine::out_of_domain`]). On the accepted state (at
//! construction or after a remesh) it is fatal, as is every other failure:
//! shadow divergence, unsupported requests, oracle errors, shape and block
//! size errors. [`EngineError::TooManyTries`] and
//! [`EngineError::TimeStepTooSmall`] carry the last retry's cause.
//!
//! **Order in dt.** Each error source has an order in the step
//! ([`ErrorSource::dt_order`]). A source of order `0` (Newton termination,
//! inner solves, caches, the remap, mesh resolution) does not shrink when
//! the step is cut, so the controller never decides on it; when such a
//! source is over its share at acceptance, the step is recorded as a
//! [`BudgetExcess`] with the source's remedy. The remap in particular runs
//! once, before the tries, so its estimate is the same for every try.
//!
//! **Stall rule.** A source of order `q > 0` can still fail to shrink with
//! the step: instantaneous mixing across a composition jump reports a
//! splitting error that cutting cannot cure. When a try's ratio for such a
//! source exceeds one and an earlier, longer try of the same step reported
//! a positive estimate of it, the engine compares the two: with steps
//! `dt_b > dt_a` and estimates `e_b`, `e_a` (each the sum of the source's
//! terms), the source has **stalled** when
//!
//! `e_a > e_b * (dt_a / dt_b)^(q/2)`,
//!
//! that is, when its observed order `ln(e_a / e_b) / ln(dt_a / dt_b)` is
//! below `q/2`, halfway between the expected order and none. For the time
//! error `q` is the integrator's order. After a stall the controller
//! decides without that source for the rest of the step, and when a try is
//! accepted with its ratio still above one, the step is recorded as a
//! [`ModelApproximation`] in the [`ConfidenceReport`]. Every other source
//! keeps its vote, and the accepted [`StepOutcome::Accepted::assessment`]
//! still reports every ratio. A non-finite estimate never stalls. A stalled
//! source is accepted only while its ratio in the try that would be
//! accepted is at most [`STALL_RATIO_LIMIT`] (an estimate up to ten times
//! its share); above it, or when that estimate is not finite, the run stops
//! with [`EngineError::StallOverLimit`], naming the source, the ratio and
//! the step and estimate of every try. The cure for a stalled splitting
//! error belongs to `P-SPLIT`.
//!
//! **Restart.** [`Engine::snapshot`] holds everything between steps that
//! the next step reads: the accepted state, each component's own snapshot,
//! the predictor history, the products of the last try (the next
//! start-step hook sees them) and the external mass rate. The rest is
//! derived again by [`Engine::restore`]: the derived microphysics are
//! refreshed, the step's remap term is cleared (the next step sets it),
//! and a held factorization is dropped. Taking a snapshot drops the held
//! factorization in the running engine too, so a run that continues after
//! a photo and a run restarted from that photo both refactor at the next
//! step and continue bit for bit, whether or not the Newton solver reuses
//! its factorization across steps. For a recipe that does reuse it, the
//! photo cadence is therefore part of the trajectory: runs with different
//! cadences can differ in the last bits. Work counters, the
//! confidence report and the out-of-domain counts are records of the run,
//! not inputs to the next step: a restoring engine keeps its own.

use std::marker::PhantomData;
use std::ops::Range;

use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, MathPolicy,
    WorkEvent,
};

use crate::assembly::{AssemblyCtx, RowContributor};
use crate::budget::{
    Assessment, BudgetExcess, ConfidenceReport, ErrorBudget, ErrorSource,
    EstimatorTerm, ModelApproximation, N_SOURCES, STALL_RATIO_LIMIT,
};
use crate::burn::BurnCoupling;
use crate::dial::Dials;
use crate::error::{
    ConfigError, EngineError, MicroError, RetryCause, SolveError,
};
use crate::extras::{Extras, HookAction, StepView};
use crate::mesh::{MassRate, Mesh};
use crate::micro::{
    BatchKey, BatchOutput, EosOut, KapOut, NeuOut, Provider, ThermoBatch,
};
use crate::newton::{normalize, Newton, NonlinearSystem, ZoneSet};
use crate::physics::{OwnedFields, Physics};
use crate::products::StepProducts;
use crate::recipe::{Component, Components, Recipe};
use crate::split::{SplitOp, Splitting};
use crate::state::{
    Derived, DoubleBuffer, Layout, LayoutBuilder, SpeciesMajor, State,
    StructVar, VarClass, ZoneVersions,
};
use crate::time::{
    Controller, EventLocator, Integrator, LimitVerdict, PastStep, Rails,
    StageCoefficients, StepDecision, TimestepLimits,
};
use crate::timers::{self, Slot};
use crate::transport::{Carried, Transport, TransportMode};

/// Mass and charge numbers of one species, in state order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nuclide {
    /// Mass number `A` (dimensionless).
    pub a: f64,
    /// Charge number `Z` (dimensionless).
    pub z: f64,
}

/// Engine-level settings, resolved from the configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineSettings {
    /// Accuracy and fidelity.
    pub dials: Dials,
    /// Total tolerance at accuracy `1` (dimensionless).
    pub base_tolerance: f64,
    /// Each error source's share of the total.
    pub shares: Vec<(ErrorSource, f64)>,
    /// Time-step rails; their `limits` are replaced on every try by the
    /// recipe's [`TimestepLimits`].
    pub rails: Rails,
    /// Tries per step before the run fails.
    pub max_tries: u32,
    /// Species of the network, in composition order.
    pub species: Vec<Nuclide>,
}

/// Result of one call to [`Engine::step`].
#[derive(Debug, Clone, PartialEq)]
pub enum StepOutcome {
    /// A step was accepted.
    Accepted {
        /// Step taken (s).
        dt: f64,
        /// Step to attempt next (s).
        next_dt: f64,
        /// The budget assessment of the accepted try, with every source
        /// (including a splitting error recorded as a model approximation).
        assessment: Assessment,
    },
    /// A hook ended the run (after accepting the step, if one was taken).
    Terminated {
        /// The hook's reason.
        reason: String,
    },
}

/// What the engine does with the shared microphysics after a remesh
/// (`#2222`, `#2225`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RemeshRefresh {
    /// Evaluate every cell afresh.
    Full,
    /// Move the data of cells the mesh reports unchanged
    /// ([`crate::mesh::Mesh::moved_cells`], checked bit for bit) when they
    /// were evaluated at that state; evaluate the rest. The result is the
    /// full refresh's, bit for bit.
    #[default]
    Exact,
    /// As [`RemeshRefresh::Exact`], and also move cells whose data a cache
    /// kept from a nearby state, with their records (inputs, composition,
    /// bound), as the end-of-step refresh left them.
    Held,
}

struct MicroScratch<P: MathPolicy, R: Recipe<P>> {
    batch: ThermoBatch,
    eos: <R::Eos as Provider<P>>::Hints,
    opacity: <R::Opacity as Provider<P>>::Hints,
    neutrino: <R::Neutrino as Provider<P>>::Hints,
    /// Outputs of a partial refresh, copied into [`Derived`] afterwards.
    part_eos: <R::Eos as Provider<P>>::Output,
    part_kap: <R::Opacity as Provider<P>>::Output,
    part_neu: <R::Neutrino as Provider<P>>::Output,
}

impl<P: MathPolicy, R: Recipe<P>> MicroScratch<P, R> {
    fn new() -> Self {
        Self {
            batch: ThermoBatch::default(),
            eos: Default::default(),
            opacity: Default::default(),
            neutrino: Default::default(),
            part_eos: EosOut::default(),
            part_kap: KapOut::default(),
            part_neu: NeuOut::default(),
        }
    }
}

struct Micro<'a, P: MathPolicy, R: Recipe<P>> {
    eos: &'a R::Eos,
    opacity: &'a R::Opacity,
    neutrino: &'a R::Neutrino,
    species: &'a [Nuclide],
}

impl<P: MathPolicy, R: Recipe<P>> Micro<'_, P, R> {
    /// Fills the batch with zones `zones` of `state`.
    fn fill(
        &self,
        b: &mut ThermoBatch,
        state: &State,
        zones: Range<usize>,
    ) -> Result<(), MicroError> {
        let n = zones.len();
        b.first_zone = zones.start;
        b.ln_rho.clear();
        b.ln_rho.extend_from_slice(&state.ln_rho[zones.clone()]);
        b.ln_t.clear();
        b.ln_t.extend_from_slice(&state.ln_t[zones.clone()]);
        if zones.start == 0 && zones.end == state.n_zones() {
            b.x.clone_from(&state.x);
        } else {
            b.x = SpeciesMajor::zeros(state.x.n_species(), n);
            for s in 0..state.x.n_species() {
                b.x.species_mut(s)
                    .copy_from_slice(&state.x.species(s)[zones.clone()]);
            }
        }
        b.abar.resize(n, 0.0);
        b.zbar.resize(n, 0.0);
        for (i, k) in zones.enumerate() {
            let (mut inv_a, mut z_over_a) = (0.0, 0.0);
            for (s, nuc) in self.species.iter().enumerate() {
                let x = state.x.get(s, k);
                inv_a += x / nuc.a;
                z_over_a += x * nuc.z / nuc.a;
            }
            if inv_a.is_nan() || inv_a <= 0.0 {
                return Err(MicroError::OutOfDomain {
                    provider: "composition",
                    zone: k,
                });
            }
            b.abar[i] = 1.0 / inv_a;
            b.zbar[i] = z_over_a / inv_a;
        }
        Ok(())
    }

    /// Evaluates the shared providers on the zones of `ranges` (sorted and
    /// disjoint) of `state` into `derived` and stamps those zones fresh;
    /// unless the ranges cover the whole star, every other zone is marked
    /// stale. The batch is chunk `0` for now; the common core drives
    /// fixed-size zone chunks in one fused pass (RFC Q4).
    fn refresh(
        &self,
        scratch: &mut MicroScratch<P, R>,
        state: &State,
        derived: &mut Derived,
        ranges: &[Range<usize>],
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let nz = state.n_zones();
        if derived.versions.0.len() != nz || ranges.len() <= 1 {
            let zones = ranges.first().cloned().unwrap_or(0..nz);
            return self
                .refresh_range(scratch, state, derived, zones, true, work);
        }
        for (i, r) in ranges.iter().enumerate() {
            self.refresh_range(
                scratch,
                state,
                derived,
                r.clone(),
                i == 0,
                work,
            )?;
        }
        Ok(())
    }

    /// [`Micro::refresh`] of one range; a partial refresh marks the other
    /// zones stale first when `invalidate` is set.
    fn refresh_range(
        &self,
        scratch: &mut MicroScratch<P, R>,
        state: &State,
        derived: &mut Derived,
        zones: Range<usize>,
        invalidate: bool,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let nz = state.n_zones();
        let whole = (zones.start == 0 && zones.end == nz)
            || derived.versions.0.len() != nz;
        let zones = if whole { 0..nz } else { zones };
        let key = BatchKey::new(state.model_number, 0);
        self.fill(&mut scratch.batch, state, zones.clone())?;
        let b = &scratch.batch;
        if whole {
            self.eos.eval_batch(
                key,
                b,
                &mut derived.eos,
                &mut scratch.eos,
                work,
            )?;
            self.opacity.eval_batch(
                key,
                b,
                &mut derived.kap,
                &mut scratch.opacity,
                work,
            )?;
            self.neutrino.eval_batch(
                key,
                b,
                &mut derived.neu,
                &mut scratch.neutrino,
                work,
            )?;
            derived.versions.0.resize(nz, 0);
        } else {
            self.eos.eval_batch(
                key,
                b,
                &mut scratch.part_eos,
                &mut scratch.eos,
                work,
            )?;
            self.opacity.eval_batch(
                key,
                b,
                &mut scratch.part_kap,
                &mut scratch.opacity,
                work,
            )?;
            self.neutrino.eval_batch(
                key,
                b,
                &mut scratch.part_neu,
                &mut scratch.neutrino,
                work,
            )?;
            scratch.part_eos.copy_into(&mut derived.eos, zones.start);
            scratch.part_kap.copy_into(&mut derived.kap, zones.start);
            scratch.part_neu.copy_into(&mut derived.neu, zones.start);
            if invalidate {
                derived.versions.invalidate();
            }
        }
        if !derived.extrapolated.is_empty() {
            derived.extrapolated.resize(nz, 0.0);
            derived.extrapolated[zones.clone()].fill(0.0);
        }
        if !derived.kept_inputs.is_empty() {
            derived.kept_inputs.resize(nz, [f64::NAN; 2]);
            derived.kept_inputs[zones.clone()].fill([f64::NAN; 2]);
        }
        clear_kept_x(derived, nz, state.x.n_species(), zones.clone());
        for k in zones {
            derived.versions.bump(k);
        }
        Ok(())
    }
}

/// The inputs of the shared microphysics (`ln rho`, `ln T`, composition)
/// of a state before a split operator, to invalidate afterwards only the
/// zones the operator changed (`#2225`). The providers are deterministic
/// per zone, so data of a zone whose inputs are bit-identical stay exact
/// (and a kept zone keeps its bound); a change of zone count invalidates
/// everything.
struct MicroInputs {
    ln_rho: Vec<f64>,
    ln_t: Vec<f64>,
    x: SpeciesMajor,
}

impl MicroInputs {
    fn of(s: &State) -> Self {
        Self {
            ln_rho: s.ln_rho.clone(),
            ln_t: s.ln_t.clone(),
            x: s.x.clone(),
        }
    }

    /// With `comp = Some((sens, tol))`, a zone whose `ln rho` and `ln T`
    /// are bit-identical and whose composition changed keeps its data
    /// when its bound plus `sens * sum_i |X_i - X_i^eval|` is at most
    /// `tol`, recording the composition its data were evaluated at
    /// ([`Derived::kept_x`]) and charging the term to the cache share.
    fn invalidate_changed(
        &self,
        derived: &mut Derived,
        s: &State,
        comp: Option<(f64, f64)>,
    ) {
        let nz = s.n_zones();
        let ns = s.x.n_species();
        if self.ln_rho.len() != nz
            || self.x.n_species() != ns
            || derived.versions.0.len() != nz
        {
            derived.invalidate();
            return;
        }
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
        for k in 0..nz {
            let same_thermo = same(self.ln_rho[k], s.ln_rho[k])
                && same(self.ln_t[k], s.ln_t[k]);
            if same_thermo
                && (0..ns).all(|i| same(self.x.get(i, k), s.x.get(i, k)))
            {
                continue;
            }
            if let Some((sens, tol)) = comp {
                if same_thermo
                    && derived.versions.0[k] != 0
                    && keep_composition(derived, &self.x, s, k, sens, tol)
                {
                    continue;
                }
            }
            derived.versions.0[k] = 0;
        }
    }
}

/// Clears the composition records of `zones` ([`Derived::kept_x`]).
fn clear_kept_x(d: &mut Derived, nz: usize, ns: usize, zones: Range<usize>) {
    if !d.kept_x.is_empty() {
        d.kept_x.resize(nz * ns, f64::NAN);
        d.kept_x[zones.start * ns..zones.end * ns].fill(f64::NAN);
    }
    if !d.comp_bound.is_empty() {
        d.comp_bound.resize(nz, 0.0);
        d.comp_bound[zones].fill(0.0);
    }
}

/// Keeps the data of zone `k` across a composition change from `before`
/// to `s` when the bound allows (see [`MicroInputs::invalidate_changed`]);
/// returns whether it kept them.
fn keep_composition(
    d: &mut Derived,
    before: &SpeciesMajor,
    s: &State,
    k: usize,
    sens: f64,
    tol: f64,
) -> bool {
    let (nz, ns) = (s.n_zones(), s.x.n_species());
    d.kept_x.resize(nz * ns, f64::NAN);
    d.comp_bound.resize(nz, 0.0);
    d.extrapolated.resize(nz, 0.0);
    d.kept_inputs.resize(nz, [f64::NAN; 2]);
    let row = k * ns..(k + 1) * ns;
    let recorded = !d.kept_x[row.start].is_nan();
    let eval = |i: usize| {
        if recorded {
            d.kept_x[row.start + i]
        } else {
            before.get(i, k)
        }
    };
    let b = sens
        * (0..ns)
            .map(|i| (s.x.get(i, k) - eval(i)).abs())
            .sum::<f64>();
    let thermo = d.extrapolated[k] - d.comp_bound[k];
    let total = thermo + b;
    if total.is_nan() || total > tol {
        return false;
    }
    if !recorded {
        for i in 0..ns {
            d.kept_x[row.start + i] = before.get(i, k);
        }
    }
    if d.kept_inputs[k][0].is_nan() {
        d.kept_inputs[k] = [s.ln_rho[k], s.ln_t[k]];
    }
    d.comp_bound[k] = b;
    d.extrapolated[k] = total;
    true
}

/// Per zone, a first-order bound on how far the microphysics held in
/// `derived` (evaluated at the state `from`) are from their values at the
/// unknowns `x`: the largest of `|d f / d ln rho| |d ln rho| + |d f / d ln
/// T| |d ln T|` over the fields, absolute for `ln P` and relative to
/// `|f|` for the others (dimensionless). Composition is fixed in the
/// structure solve, so `ln rho` and `ln T` are the only moving inputs.
fn input_moves(
    layout: &Layout,
    from: &State,
    derived: &Derived,
    x: &[f64],
) -> Vec<f64> {
    use crate::micro::Field;
    let nb = layout.block_size();
    let col = |v| layout.offset(VarClass::Structure(v));
    let (cr, ct) = (col(StructVar::LnRho), col(StructVar::LnT));
    let eos = &derived.eos;
    let rel: [&Field; 7] = [
        &eos.e,
        &eos.s,
        &eos.grad_ad,
        &eos.cp,
        &eos.chi_rho,
        &eos.chi_t,
        &derived.kap.kap,
    ];
    (0..from.n_zones())
        .map(|k| {
            let dr = cr.map_or(0.0, |i| (x[k * nb + i] - from.ln_rho[k]).abs());
            let dt = ct.map_or(0.0, |i| (x[k * nb + i] - from.ln_t[k]).abs());
            let first =
                |f: &Field| f.d_ln_rho[k].abs() * dr + f.d_ln_t[k].abs() * dt;
            // `ln P` is held absolute: its bound carries a rounding floor
            // of 8 ulp of `|ln P|` (one ulp is 7e-15 at `|ln P| ~ 40`).
            let mut m =
                first(&eos.ln_p) + 8.0 * f64::EPSILON * eos.ln_p.val[k].abs();
            for f in rel {
                let v = f.val[k].abs();
                let d = first(f);
                m = m.max(if v > 0.0 {
                    d / v
                } else if d > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                });
            }
            if m.is_nan() {
                f64::INFINITY
            } else {
                m
            }
        })
        .collect()
}

/// Moves the start of a solve `x` to the integrator's prediction from
/// `past` (nothing when `past` is empty) and returns its weighted RMS
/// displacement, in the Newton correction norm, when the prediction is
/// `trusted` for a one-iteration estimate (`#2225`: not in a retry, not
/// right after a remesh); `None` otherwise or when nothing moved.
fn predict<I: Integrator + ?Sized>(
    integrator: &I,
    past: &[PastStep],
    trusted: bool,
    layout: &Layout,
    dt: f64,
    x: &mut [f64],
) -> Option<f64> {
    if past.is_empty() {
        return None;
    }
    let x0 = x.to_vec();
    integrator.predict(past, dt, x);
    if !trusted {
        return None;
    }
    let mut w = vec![0.0; x.len()];
    integrator.weights(layout, x, &mut w);
    let d: Vec<f64> = x.iter().zip(&x0).map(|(a, b)| a - b).collect();
    Some(crate::budget::weighted_rms(layout, &d, &w)).filter(|d| *d > 0.0)
}

/// After a structure solve with unknowns `x`, keeps the microphysics of
/// the last evaluated iterate (in `from`) in zones whose bound from
/// [`input_moves`] is at most `cache_tol`, recording the bound in
/// [`Derived::extrapolated`], and marks every other zone stale. With no
/// cache share or no current data, marks every zone stale.
fn keep_settled(
    layout: &Layout,
    from: &State,
    derived: &mut Derived,
    x: &[f64],
    cache_tol: f64,
) {
    let nz = from.n_zones();
    if !(cache_tol > 0.0 && derived.is_current(nz)) {
        derived.invalidate();
        return;
    }
    let bounds = input_moves(layout, from, derived, x);
    derived.extrapolated.resize(nz, 0.0);
    derived.kept_inputs.resize(nz, [f64::NAN; 2]);
    let ns = from.x.n_species();
    for (k, b) in bounds.iter().enumerate() {
        let c = derived.comp_bound.get(k).copied().unwrap_or(0.0);
        if *b + c <= cache_tol {
            derived.extrapolated[k] = *b + c;
            derived.kept_inputs[k] = [from.ln_rho[k], from.ln_t[k]];
        } else {
            derived.versions.0[k] = 0;
            derived.kept_inputs[k] = [f64::NAN; 2];
            clear_kept_x(derived, nz, ns, k..k + 1);
        }
    }
}

/// The scratch of every row contributor, owned by the engine.
struct RowScratch<P: MathPolicy, R: Recipe<P>> {
    physics: <R::Physics as RowContributor<P>>::Scratch,
    transport: <R::Transport as RowContributor<P>>::Scratch,
    mesh: <R::Mesh as RowContributor<P>>::Scratch,
    burn: <R::Burn as RowContributor<P>>::Scratch,
    /// The zone ranges and halos of the current evaluation, kept to reuse
    /// their allocation.
    ranges: Vec<Range<usize>>,
    halos: Vec<Range<usize>>,
}

impl<P: MathPolicy, R: Recipe<P>> RowScratch<P, R> {
    fn new() -> Self {
        Self {
            physics: Default::default(),
            transport: Default::default(),
            mesh: Default::default(),
            burn: Default::default(),
            ranges: Vec::new(),
            halos: Vec::new(),
        }
    }
}

/// The nonlinear system of one integrator stage, assembled from the
/// recipe's row contributors.
struct StageSystem<'a, P: MathPolicy, R: Recipe<P>, E: Extras> {
    layout: &'a Layout,
    start: &'a State,
    trial: &'a mut State,
    derived: &'a mut Derived,
    micro: Micro<'a, P, R>,
    scratch: &'a mut MicroScratch<P, R>,
    physics: &'a R::Physics,
    mesh: &'a R::Mesh,
    burn: &'a R::Burn,
    transport: Option<&'a R::Transport>,
    integrator: &'a R::Integrator,
    stage: &'a StageCoefficients,
    history: &'a [Vec<f64>],
    /// The iterate's low parts ([`NonlinearSystem::low_parts`]).
    low: &'a mut Vec<f64>,
    dt: f64,
    extras: &'a E,
    products: &'a StepProducts,
    rows: &'a mut RowScratch<P, R>,
}

/// The assembly context of a [`StageSystem`] over zones `$z`, borrowing
/// only the fields it needs so the row scratch stays mutably borrowable.
macro_rules! assembly_ctx {
    ($s:expr, $z:expr) => {
        AssemblyCtx {
            layout: $s.layout,
            start: $s.start,
            trial: &*$s.trial,
            derived: &*$s.derived,
            stage: $s.stage,
            history: $s.history,
            low: &$s.low[..],
            dt: $s.dt,
            extras: $s.extras,
            products: $s.products,
            zones: $z,
        }
    };
}

impl<P: MathPolicy, R: Recipe<P>, E: Extras> StageSystem<'_, P, R, E> {
    /// Refreshes `halos` and assembles the rows of `ranges` (both sorted
    /// and disjoint); `prepare_iterate` sees the hull of the ranges.
    fn assemble(
        &mut self,
        x: &[f64],
        ranges: &[Range<usize>],
        halos: &[Range<usize>],
        f: &mut [f64],
        mut jac: Option<&mut BlockTridiagonal>,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let nb = self.layout.block_size();
        let (Some(first), Some(last)) = (ranges.first(), ranges.last()) else {
            return Ok(());
        };
        let hull = first.start..last.end;
        self.micro.refresh(
            self.scratch,
            self.trial,
            self.derived,
            halos,
            work,
        )?;
        let (nv, scaled) = (self.layout.n_vars(), self.layout.is_scaled());
        let ctx = assembly_ctx!(self, hull);
        let rows = &mut *self.rows;
        let t = self.transport;
        self.physics
            .prepare_iterate(&ctx, &mut rows.physics, work)?;
        if let Some(t) = t {
            t.prepare_iterate(&ctx, &mut rows.transport, work)?;
        }
        self.mesh.prepare_iterate(&ctx, &mut rows.mesh, work)?;
        self.burn.prepare_iterate(&ctx, &mut rows.burn, work)?;
        for range in ranges {
            let ctx = AssemblyCtx {
                zones: range.clone(),
                ..ctx
            };
            f[range.start * nb..range.end * nb].fill(0.0);
            // The structure's residual and Jacobian in one pass when both
            // are wanted (its rows come first in `f` and `jac` either way).
            if let Some(jac) = jac.as_deref_mut() {
                jac.clear_zones(range.clone());
                self.physics.residual_and_jacobian(
                    &ctx,
                    x,
                    f,
                    jac,
                    &mut rows.physics,
                    work,
                )?;
            } else {
                self.physics.residual(&ctx, x, f, &mut rows.physics, work)?;
            }
            if let Some(t) = t {
                t.residual(&ctx, x, f, &mut rows.transport, work)?;
            }
            self.mesh.residual(&ctx, x, f, &mut rows.mesh, work)?;
            self.burn.residual(&ctx, x, f, &mut rows.burn, work)?;
            if scaled {
                for k in range.clone() {
                    for i in 0..nv {
                        f[k * nb + i] *= self.layout.row_scale(i);
                    }
                }
            }
            let Some(jac) = jac.as_deref_mut() else {
                continue;
            };
            if let Some(t) = t {
                t.jacobian(&ctx, x, jac, &mut rows.transport, work)?;
            }
            self.mesh.jacobian(&ctx, x, jac, &mut rows.mesh, work)?;
            self.burn.jacobian(&ctx, x, jac, &mut rows.burn, work)?;
            for k in range.clone() {
                if scaled {
                    for i in 0..nv {
                        let s = self.layout.row_scale(i);
                        for j in 0..nb {
                            let idx = jac.index(k, i, j);
                            jac.lower[idx] *= s;
                            jac.diag[idx] *= s;
                            jac.upper[idx] *= s;
                        }
                    }
                }
                // Identity rows on padding keep the padded system
                // non-singular.
                for i in nv..nb {
                    let idx = jac.index(k, i, i);
                    jac.diag[idx] = 1.0;
                }
            }
        }
        Ok(())
    }
}

impl<P: MathPolicy, R: Recipe<P>, E: Extras> NonlinearSystem
    for StageSystem<'_, P, R, E>
{
    fn layout(&self) -> &Layout {
        self.layout
    }

    fn n_zones(&self) -> usize {
        self.trial.n_zones()
    }

    fn restart(&mut self) {
        self.physics.restart_solve();
        if let Some(t) = self.transport {
            t.restart_solve();
        }
        self.mesh.restart_solve();
        self.burn.restart_solve();
    }

    fn evaluate(
        &mut self,
        x: &[f64],
        zones: &ZoneSet,
        f: &mut [f64],
        jac: Option<&mut BlockTridiagonal>,
        work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let nz = self.trial.n_zones();
        let nb = self.layout.block_size();
        if f.len() != nz * nb {
            return Err(SolveError::Shape {
                expected: nz * nb,
                got: f.len(),
            });
        }
        self.layout
            .scatter(x, self.trial)
            .map_err(|_| SolveError::Shape {
                expected: nz * nb,
                got: x.len(),
            })?;
        let mut ranges = std::mem::take(&mut self.rows.ranges);
        let mut halos = std::mem::take(&mut self.rows.halos);
        zones.ranges_into(nz, &mut ranges);
        // Rows of a range read their stencil neighbours, so microphysics
        // are refreshed one zone further on each side, with overlapping
        // halos merged.
        halos.clone_from(&ranges);
        normalize(&mut halos, nz, 1);
        let result = self.assemble(x, &ranges, &halos, f, jac, work);
        self.rows.ranges = ranges;
        self.rows.halos = halos;
        result
    }

    fn weights(&self, x: &[f64], w: &mut [f64]) {
        self.integrator.weights(self.layout, x, w);
        self.physics.newton_weights(self.layout, x, w);
    }

    fn has_jacobian_rest(&self) -> bool {
        self.physics.has_jacobian_rest()
    }

    fn jacobian_rest(&self, v: &[f64], out: &mut [f64]) -> bool {
        self.physics.jacobian_rest(self.layout, self.trial, v, out)
    }

    fn low_parts(&mut self) -> Option<&mut [f64]> {
        Some(&mut self.low[..])
    }
}

/// The `spyres` engine for recipe `R`, extras `E` and math policy `P`.
pub struct Engine<P: MathPolicy, R: Recipe<P>, E: Extras> {
    components: Components<P, R>,
    extras: E,
    state: DoubleBuffer<State>,
    derived: Derived,
    scratch: MicroScratch<P, R>,
    rows: RowScratch<P, R>,
    remap_term: Option<EstimatorTerm>,
    confidence: ConfidenceReport,
    out_of_domain: Vec<DomainMiss>,
    products: StepProducts,
    mass_rate: Option<MassRate>,
    past: Vec<PastStep>,
    poisoned: Option<String>,
    /// Whether the current try follows a rejected or failed one.
    retrying: bool,
    /// The shared microphysics and products at the start of the current
    /// step, put back before every retry so that a retry starts from what
    /// the first try started from (a rejected try's last iterate would
    /// otherwise stay in the kept zones, `#2225`). Reused between steps.
    step_start: (Derived, StepProducts),
    /// Structure solves run so far in the current try. Only the first
    /// starts from the integrator's prediction; a later one (a corrector
    /// pass) starts from the trial state the earlier passes left.
    structure_solves: usize,
    /// The low parts of the last structure solve's iterate
    /// ([`NonlinearSystem::low_parts`]), laid out as its unknowns; read by
    /// [`Physics::end_velocities`].
    x_low: Vec<f64>,
    layout: Layout,
    budget: ErrorBudget,
    rails: Rails,
    dials: Dials,
    species: Vec<Nuclide>,
    /// Inner-boundary velocity (`cm s^-1`, `v_center`). Non-zero moves
    /// `trial.inner.r = start.inner.r + dt * v_center` on each try
    /// (`evolve.f90:571-579`).
    v_center: f64,
    max_tries: u32,
    /// Composition sensitivity `S` of the cached microphysics (`#2225`);
    /// `0` keeps no zone across a composition change.
    comp_sensitivity: f64,
    remesh_refresh: RemeshRefresh,
    /// When true, capture the pre-remesh snapshot before a remesh so a retry
    /// restores the pre-remesh mesh (MESA `restore_mesh_on_retry`,
    /// `evolve.f90:2192`).
    restore_mesh_on_retry: bool,
    /// Pre-remesh snapshot held for the current step when
    /// `restore_mesh_on_retry` is enabled and the step remeshed.
    pre_remesh: Option<EngineSnapshot>,
    /// Cells whose microphysics a remesh moved instead of evaluating.
    moved_cells: u64,
    /// The state the current step began from after a remesh, with its
    /// shared microphysics; `None` when the step did not remesh.
    remesh_start: Option<(State, Derived)>,
    work: CostCounters,
    wasted: CostCounters,
    /// The part of `wasted` done in tries abandoned by
    /// [`Engine::repeat_try`].
    redone: CostCounters,
    retries: RetryCounts,
    redos: u64,
    eval_backoffs: u64,
    /// Newton second attempts made and converged over the run.
    second_attempts: (u64, u64),
    /// Each rolled-back try of the current step: its step (s) and cause,
    /// in order ([`Engine::step_rejections`]).
    step_rejections: Vec<(f64, RetryCause)>,
    _policy: PhantomData<P>,
}

/// Rejected tries by cause, over a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RetryCounts {
    /// Over the budget.
    pub budget: u64,
    /// A recoverable solve failure (Newton or a split stage), other than
    /// an evaluation failure.
    pub solve: u64,
    /// A provider failure at a Newton iterate
    /// ([`SolveError::Evaluation`]).
    pub evaluation: u64,
    /// An event inside the step.
    pub event: u64,
    /// The check-model hook.
    pub hook: u64,
    /// A hard step-size limit.
    pub limit: u64,
}

impl RetryCounts {
    fn record(&mut self, cause: &RetryCause) {
        match cause {
            RetryCause::Budget { .. } => self.budget += 1,
            RetryCause::Solve(SolveError::Evaluation { .. }) => {
                self.evaluation += 1;
            }
            RetryCause::Solve(_) => self.solve += 1,
            RetryCause::Event { .. } => self.event += 1,
            RetryCause::Hook { .. } => self.hook += 1,
            RetryCause::Limit { .. } => self.limit += 1,
        }
    }

    /// All rejected tries.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.budget
            + self.solve
            + self.evaluation
            + self.event
            + self.hook
            + self.limit
    }
}

impl<P: MathPolicy, R: Recipe<P>, E: Extras> Engine<P, R, E> {
    /// Builds an engine, refusing configurations it cannot honour.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Config`] when the state is invalid, a
    /// component may not run at the requested fidelity, a component's error
    /// source has no budget share, the species list does not match the
    /// state, or the layout cannot be built; [`EngineError::Micro`] when the
    /// initial microphysics evaluation fails.
    pub fn new(
        components: Components<P, R>,
        extras: E,
        initial: State,
        settings: EngineSettings,
    ) -> Result<Self, EngineError> {
        initial.validate()?;
        if settings.species.len() != initial.x.n_species() {
            return Err(ConfigError::InvalidState(format!(
                "{} species named for {} in the state",
                settings.species.len(),
                initial.x.n_species()
            ))
            .into());
        }
        let budget = ErrorBudget::new(
            settings.base_tolerance,
            settings.dials.accuracy,
            &settings.shares,
        )?;
        for (name, allowed, sources) in components.inventory() {
            if settings.dials.fidelity > allowed {
                return Err(ConfigError::Fidelity {
                    component: name,
                    allowed,
                    requested: settings.dials.fidelity,
                }
                .into());
            }
            if let Some(s) =
                sources.iter().find(|s| budget.tolerance(**s) <= 0.0)
            {
                return Err(ConfigError::Budget(format!(
                    "{name} estimates {s:?}, which has no share"
                ))
                .into());
            }
        }
        let layout = Self::build_layout(&components)?;
        let mut probe = vec![0.0; initial.n_zones() * layout.block_size()];
        layout.gather(&initial, &mut probe)?;
        let mut engine = Self {
            components,
            extras,
            state: DoubleBuffer::new(initial),
            derived: Derived::default(),
            scratch: MicroScratch::new(),
            rows: RowScratch::new(),
            remap_term: None,
            confidence: ConfidenceReport::default(),
            out_of_domain: Vec::new(),
            products: StepProducts::default(),
            mass_rate: None,
            past: Vec::new(),
            poisoned: None,
            retrying: false,
            step_start: (Derived::default(), StepProducts::default()),
            structure_solves: 0,
            x_low: Vec::new(),
            layout,
            budget,
            rails: settings.rails,
            dials: settings.dials,
            species: settings.species,
            v_center: 0.0,
            max_tries: settings.max_tries,
            comp_sensitivity: 0.0,
            remesh_refresh: RemeshRefresh::default(),
            restore_mesh_on_retry: false,
            pre_remesh: None,
            moved_cells: 0,
            remesh_start: None,
            work: CostCounters::default(),
            wasted: CostCounters::default(),
            redone: CostCounters::default(),
            retries: RetryCounts::default(),
            redos: 0,
            eval_backoffs: 0,
            second_attempts: (0, 0),
            step_rejections: Vec::new(),
            _policy: PhantomData,
        };
        engine.refresh_current()?;
        Ok(engine)
    }

    fn build_layout(c: &Components<P, R>) -> Result<Layout, ConfigError> {
        let mut b = LayoutBuilder::default();
        c.physics.declare(&mut b)?;
        if c.transport.mode() == TransportMode::InNewton {
            c.transport.declare(&mut b)?;
        }
        c.mesh.declare(&mut b)?;
        c.burn.declare(&mut b)?;
        Ok(b.build(|n| c.linear.block_size(n)))
    }

    fn refresh_current(&mut self) -> Result<(), MicroError> {
        let c = &self.components;
        let micro = Micro::<P, R> {
            eos: &c.eos,
            opacity: &c.opacity,
            neutrino: &c.neutrino,
            species: &self.species,
        };
        micro.refresh(
            &mut self.scratch,
            self.state.current(),
            &mut self.derived,
            std::slice::from_ref(&(0..self.state.current().n_zones())),
            &mut self.work,
        )
    }

    /// The shared microphysics of the accepted state right after a remesh
    /// (the old state is in the trial): each new cell that `map` names
    /// takes the old cell's data when its `ln rho`, `ln T` and composition
    /// are bit-identical and the data qualify under the engine's
    /// [`RemeshRefresh`]; every other cell is evaluated afresh. The
    /// providers are deterministic per zone, so a moved cell evaluated at
    /// its state holds exactly what a fresh evaluation gives.
    fn refresh_moved(
        &mut self,
        map: &[Option<usize>],
    ) -> Result<(), MicroError> {
        let (new, old) = (self.state.current(), self.state.trial());
        let (nz, onz, ns) = (new.n_zones(), old.n_zones(), new.x.n_species());
        let d = &self.derived;
        if map.len() != nz
            || d.versions.0.len() != onz
            || old.x.n_species() != ns
        {
            return self.refresh_current();
        }
        let held = self.remesh_refresh == RemeshRefresh::Held;
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
        let exact = |k: usize| {
            d.extrapolated.get(k).is_none_or(|v| *v == 0.0)
                && d.kept_inputs.get(k).is_none_or(|v| v[0].is_nan())
                && d.kept_x.get(k * ns).is_none_or(|v| v.is_nan())
        };
        let src: Vec<Option<usize>> = (0..nz)
            .map(|i| {
                map[i].filter(|&k| {
                    k < onz
                        && d.versions.0[k] != 0
                        && same(old.ln_rho[k], new.ln_rho[i])
                        && same(old.ln_t[k], new.ln_t[i])
                        && (0..ns)
                            .all(|s| same(old.x.get(s, k), new.x.get(s, i)))
                        && (held || exact(k))
                })
            })
            .collect();
        let gather = |v: &[f64], fill: f64| -> Vec<f64> {
            if v.is_empty() {
                return Vec::new();
            }
            src.iter().map(|k| k.map_or(fill, |k| v[k])).collect()
        };
        let mut kept_x = Vec::new();
        if !d.kept_x.is_empty() {
            kept_x = vec![f64::NAN; nz * ns];
            for (i, k) in src.iter().enumerate() {
                if let Some(k) = k {
                    kept_x[i * ns..(i + 1) * ns]
                        .copy_from_slice(&d.kept_x[k * ns..(k + 1) * ns]);
                }
            }
        }
        let moved = Derived {
            eos: d.eos.gather(&src),
            kap: d.kap.gather(&src),
            neu: d.neu.gather(&src),
            versions: ZoneVersions(
                src.iter().map(|k| u32::from(k.is_some())).collect(),
            ),
            extrapolated: gather(&d.extrapolated, 0.0),
            kept_inputs: if d.kept_inputs.is_empty() {
                Vec::new()
            } else {
                src.iter()
                    .map(|k| k.map_or([f64::NAN; 2], |k| d.kept_inputs[k]))
                    .collect()
            },
            kept_x,
            comp_bound: gather(&d.comp_bound, 0.0),
        };
        self.derived = moved;
        self.moved_cells += src.iter().filter(|k| k.is_some()).count() as u64;
        let c = &self.components;
        let micro = Micro::<P, R> {
            eos: &c.eos,
            opacity: &c.opacity,
            neutrino: &c.neutrino,
            species: &self.species,
        };
        let mut stale: Vec<Range<usize>> = Vec::new();
        for (k, s) in src.iter().enumerate() {
            if s.is_some() {
                continue;
            }
            match stale.last_mut() {
                Some(r) if r.end == k => r.end = k + 1,
                _ => stale.push(k..k + 1),
            }
        }
        for r in stale {
            micro.refresh_range(
                &mut self.scratch,
                self.state.current(),
                &mut self.derived,
                r,
                false,
                &mut self.work,
            )?;
        }
        Ok(())
    }

    /// Refreshes the shared microphysics for the trial state unless they
    /// are already fresh. An input out of domain on a trial state is
    /// recoverable (a shorter step may cure it, RFC §7), and so is a
    /// provider's oracle failure ([`SolveError::Evaluation`] at iteration
    /// 0); every other provider failure stops the run.
    fn ensure_trial_derived(&mut self) -> Result<(), EngineError> {
        let nz = self.state.trial().n_zones();
        if self.derived.is_current(nz) {
            return Ok(());
        }
        let c = &self.components;
        let micro = Micro::<P, R> {
            eos: &c.eos,
            opacity: &c.opacity,
            neutrino: &c.neutrino,
            species: &self.species,
        };
        // Only the stale zones when some are still fresh (a selective
        // end-of-step refresh, `#2225`); every zone otherwise.
        let v = &self.derived.versions.0;
        let mut stale: Vec<Range<usize>> = Vec::new();
        if v.len() == nz && v.iter().any(|s| *s != 0) {
            for (k, s) in v.iter().enumerate() {
                if *s != 0 {
                    continue;
                }
                match stale.last_mut() {
                    Some(r) if r.end == k => r.end = k + 1,
                    _ => stale.push(k..k + 1),
                }
            }
        } else {
            stale.push(0..nz);
        }
        stale
            .iter()
            .try_for_each(|r| {
                micro.refresh_range(
                    &mut self.scratch,
                    self.state.trial(),
                    &mut self.derived,
                    r.clone(),
                    false,
                    &mut self.work,
                )
            })
            .map_err(|e| match e {
                MicroError::OutOfDomain { .. } => SolveError::Micro(e).into(),
                MicroError::Oracle { .. } => SolveError::Evaluation {
                    iteration: 0,
                    source: e,
                }
                .into(),
                other => EngineError::Micro(other),
            })
    }

    /// The accepted state.
    pub fn state(&self) -> &State {
        self.state.current()
    }

    /// The trial state of the current try. Valid between
    /// [`Engine::try_step`] returning [`TryResult::Finished`] and
    /// [`Engine::commit`], [`Engine::roll_back`] or [`Engine::redo`].
    #[must_use]
    pub fn trial_state(&self) -> &State {
        self.state.trial()
    }

    /// The shared microphysics held for the accepted state. Zones with a
    /// non-zero [`Derived::extrapolated`] entry hold data of a nearby
    /// state within that bound (`#2225`).
    #[must_use]
    pub const fn derived(&self) -> &Derived {
        &self.derived
    }

    /// The shared microphysics held for the trial state. Valid between
    /// [`Engine::try_step`] returning [`TryResult::Finished`] and
    /// [`Engine::commit`], [`Engine::roll_back`] or [`Engine::redo`].
    #[must_use]
    pub const fn trial_derived(&self) -> &Derived {
        &self.derived
    }

    /// The physics row contributor's scratch as the last solve left it
    /// (its last iterate), for drivers that read what the solve evaluated.
    #[must_use]
    pub const fn physics_scratch(
        &self,
    ) -> &<R::Physics as RowContributor<P>>::Scratch {
        &self.rows.physics
    }

    /// Work counters so far.
    pub const fn work(&self) -> &CostCounters {
        &self.work
    }

    /// The part of [`Engine::work`] done in tries that were not accepted
    /// (rejected by the controller, event locator or a hook, or ended by a
    /// failed solve). Work lost to an unrecoverable error is not included.
    /// See [`CostCounters::wasted_fraction`].
    pub const fn wasted_work(&self) -> &CostCounters {
        &self.wasted
    }

    /// The part of [`Engine::wasted_work`] done in tries abandoned by
    /// [`Engine::repeat_try`], which a record of the step's own tries
    /// leaves out.
    pub const fn redone_work(&self) -> &CostCounters {
        &self.redone
    }

    /// Rejected tries so far, by cause.
    #[must_use]
    pub const fn retries(&self) -> &RetryCounts {
        &self.retries
    }

    /// The rolled-back tries of the current (or last finished) step, in
    /// order: each try's step (s) and why it was rolled back. Cleared when
    /// the next step is prepared.
    #[must_use]
    pub fn step_rejections(&self) -> &[(f64, RetryCause)] {
        &self.step_rejections
    }

    /// Redos so far over the run (separate from [`Engine::retries`]).
    #[must_use]
    pub const fn redos(&self) -> u64 {
        self.redos
    }

    /// Recoverable Newton iterate evaluation back-offs so far over the run.
    #[must_use]
    pub const fn eval_backoffs(&self) -> u64 {
        self.eval_backoffs
    }

    /// Newton second attempts with backtracking so far over the run, and
    /// how many of them converged (`#2382`).
    #[must_use]
    pub const fn second_attempts(&self) -> (u64, u64) {
        self.second_attempts
    }

    /// The confidence report so far: every step accepted with an error
    /// recorded as a model approximation (stall rule) or with a source of
    /// order `0` over its share (module docs).
    pub const fn confidence(&self) -> &ConfidenceReport {
        &self.confidence
    }

    /// Every provider input found out of domain on a trial state (and
    /// recovered by a shorter step), by provider and zone, in order of
    /// first occurrence.
    pub fn out_of_domain(&self) -> &[DomainMiss] {
        &self.out_of_domain
    }

    /// The shared products of the last try ([`StepProducts`]).
    pub const fn products(&self) -> &StepProducts {
        &self.products
    }

    /// Sets the composition sensitivity `S` (largest `|d f / d X|` of the
    /// cached fields, relative, with `ln P` absolute) with which a zone's
    /// microphysics are kept across a split stage that changes only its
    /// composition, charged as `S * sum_i |dX_i|` to the cache share;
    /// `0` (default) re-evaluates every changed zone (`#2225`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Component`] for a negative or non-finite
    /// value.
    pub fn set_composition_sensitivity(
        &mut self,
        s: f64,
    ) -> Result<(), EngineError> {
        if !(s.is_finite() && s >= 0.0) {
            return Err(EngineError::Component {
                component: "cache",
                message: format!("composition sensitivity {s}"),
            });
        }
        self.comp_sensitivity = s;
        Ok(())
    }

    /// The state the last step began from when it began with a remesh,
    /// with the shared microphysics held for it then (zones a cache kept
    /// carry their [`Derived::kept_inputs`]); `None` when it did not. A
    /// driver's energy balance of that step starts from here (`#2225`).
    #[must_use]
    pub fn remeshed_start(&self) -> Option<(&State, &Derived)> {
        self.remesh_start.as_ref().map(|(s, d)| (s, d))
    }

    /// Cells whose microphysics remeshes moved to their new index instead
    /// of evaluating them ([`RemeshRefresh`]), over the run.
    #[must_use]
    pub const fn moved_cells(&self) -> u64 {
        self.moved_cells
    }

    /// Sets what happens to the shared microphysics after a remesh
    /// ([`RemeshRefresh`], default [`RemeshRefresh::Exact`]).
    pub fn set_remesh_refresh(&mut self, r: RemeshRefresh) {
        self.remesh_refresh = r;
    }

    /// When enabled, snapshots the state before a step's remesh and restores
    /// it on retry so the next try runs on the pre-remesh mesh with the cut
    /// step size (MESA `restore_mesh_on_retry`, `evolve.f90:2192`).
    pub fn set_restore_mesh_on_retry(&mut self, on: bool) {
        self.restore_mesh_on_retry = on;
    }

    /// Sets the moving inner boundary velocity `v_center` (`cm s^-1`,
    /// `evolve.f90:571-579`). When non-zero, each try advances
    /// `trial.inner.r = start.inner.r + dt * v_center` and retries if
    /// `R_center < 0`.
    ///
    /// # Errors
    /// Returns [`EngineError::Component`] if `v_center` is not finite.
    pub fn set_v_center(&mut self, v_center: f64) -> Result<(), EngineError> {
        if !v_center.is_finite() {
            return Err(EngineError::Component {
                component: "engine",
                message: format!(
                    "invalid inner boundary velocity v_center={v_center}: \
                     must be finite"
                ),
            });
        }
        self.v_center = v_center;
        Ok(())
    }

    /// Writes or updates a component-owned [`crate::state::ZoneField`] on the
    /// accepted state without disturbing predictor history.
    ///
    /// # Errors
    /// Returns [`EngineError::Component`] if `values.len()` does not match the
    /// accepted state's zone count.
    pub fn set_accepted_field(
        &mut self,
        name: &'static str,
        owner: &'static str,
        policy: crate::state::RemapPolicy,
        values: Vec<f64>,
    ) -> Result<(), EngineError> {
        let cur = self.state.current_mut();
        if values.len() != cur.n_zones() {
            return Err(EngineError::Component {
                component: "engine",
                message: format!(
                    "set_accepted_field({name}): length {} != nz {}",
                    values.len(),
                    cur.n_zones()
                ),
            });
        }
        if let Some(f) = cur.fields.iter_mut().find(|f| f.name == name) {
            f.values = values;
            f.owner = owner;
            f.policy = policy;
        } else {
            cur.fields.push(crate::state::ZoneField {
                name,
                owner,
                policy,
                values,
            });
        }
        Ok(())
    }

    /// Replaces the accepted state (e.g. after a post-step inner core cut),
    /// clearing predictor history and refreshing shared microphysics.
    ///
    /// # Errors
    /// Returns [`EngineError`] if refreshing derived data fails.
    pub fn replace_accepted_state(
        &mut self,
        state: State,
    ) -> Result<(), EngineError> {
        self.state = DoubleBuffer::new(state);
        self.past.clear();
        self.refresh_current()?;
        Ok(())
    }

    /// Sets the external mass-change rate (a binary driver's transfer
    /// rate), used by the recipe's mass-change stage in place of the mesh's
    /// own rate; `None` returns to the mesh's.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Component`] when the recipe has no mass-change
    /// stage or the rate is not valid ([`MassRate::validate`]).
    pub fn set_mass_rate(
        &mut self,
        rate: Option<MassRate>,
    ) -> Result<(), EngineError> {
        if let Some(r) = &rate {
            let has_stage = self
                .components
                .splitting
                .stages()
                .iter()
                .any(|s| s.op == SplitOp::MassChange);
            if !has_stage {
                return Err(EngineError::Component {
                    component: "mass-change",
                    message: "the recipe has no mass-change stage".to_owned(),
                });
            }
            r.validate(self.state.current().x.n_species())?;
        }
        self.mass_rate = rate;
        Ok(())
    }

    fn count_out_of_domain(&mut self, e: &SolveError) {
        let SolveError::Micro(MicroError::OutOfDomain { provider, zone }) = *e
        else {
            return;
        };
        match self
            .out_of_domain
            .iter_mut()
            .find(|m| m.provider == provider && m.zone == zone)
        {
            Some(m) => m.count += 1,
            None => self.out_of_domain.push(DomainMiss {
                provider,
                zone,
                count: 1,
            }),
        }
    }

    /// The dials this engine runs at.
    pub const fn dials(&self) -> Dials {
        self.dials
    }

    /// The unknown layout built from the recipe.
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Takes one step: [`Engine::prepare_step`], then tries until one is
    /// accepted ([`Engine::try_step`], [`Engine::assess_try`],
    /// [`Engine::roll_back`]), then [`Engine::commit`].
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when a component fails in a way a shorter
    /// step cannot cure ([`SolveError::is_recoverable`]), a component
    /// proposes an invalid step, the step size falls below the minimum
    /// rail, or no try is accepted within the try limit; the last two carry
    /// the cause of the last retry.
    pub fn step(&mut self) -> Result<StepOutcome, EngineError> {
        let mut plan = match self.prepare_step()? {
            Prepared::Ready(plan) => plan,
            Prepared::Terminated { reason } => {
                return Ok(StepOutcome::Terminated { reason })
            }
        };
        loop {
            let (dt, cause) = match self.try_step(&mut plan)? {
                TryResult::Finished(terms) => {
                    match self.assess_try(&mut plan, &terms)? {
                        TryVerdict::Accept(acceptance) => {
                            return self.commit(plan, acceptance)
                        }
                        TryVerdict::Retry { dt, cause } => (dt, cause),
                    }
                }
                TryResult::Retry { dt, cause } => (dt, cause),
            };
            self.roll_back(&mut plan, dt, cause)?;
        }
    }

    /// Opens a step: the start-step hook, a remesh when the mesh asks for
    /// one, and the per-step preparation of physics and burn. Returns the
    /// plan the tries of this step share.
    ///
    /// Redo snapshots are not captured here; a driver that may call
    /// [`Engine::redo`] opts in via [`Engine::enable_redo`] before the
    /// first try.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the accepted state's step or the hook's
    /// factor is not valid, the remesh or a preparation fails, or a failed
    /// restore poisoned the engine ([`Engine::restore`]);
    /// [`EngineError::TimeStepTooSmall`] when the accepted state's step is
    /// below the minimum rail.
    pub fn prepare_step(&mut self) -> Result<Prepared, EngineError> {
        self.prepare_step_inner(None)
    }

    /// [`Engine::prepare_step`], capping the step to at most `max_dt` (s)
    /// before the minimum-rail check and keeping it at most `max_dt` after
    /// the start-step hook. Redo snapshots remain opt-in via
    /// [`Engine::enable_redo`].
    ///
    /// # Errors
    ///
    /// As [`Engine::prepare_step`], and [`EngineError::InvalidStep`] when
    /// `max_dt` is not positive and finite.
    pub fn prepare_step_at_most(
        &mut self,
        max_dt: f64,
    ) -> Result<Prepared, EngineError> {
        let max_dt = valid_dt(max_dt, "step maximum")?;
        self.prepare_step_inner(Some(max_dt))
    }

    fn prepare_step_inner(
        &mut self,
        max_dt: Option<f64>,
    ) -> Result<Prepared, EngineError> {
        self.step_rejections.clear();
        if let Some(message) = &self.poisoned {
            return Err(EngineError::Component {
                component: "engine",
                message: message.clone(),
            });
        }
        let mut dt = valid_dt(self.state.current().dt, "state")?;
        if let Some(cap) = max_dt {
            dt = dt.min(cap);
        }
        // MESA stops before a step below the minimum (`dt_next <
        // min_timestep_limit`, evolve.f90:1845).
        if dt < self.rails.min_dt {
            return Err(EngineError::TimeStepTooSmall {
                dt,
                min_dt: self.rails.min_dt,
                last_cause: None,
            });
        }
        let mut last_cause = None;
        let view = StepView {
            state: self.state.current(),
            derived: &self.derived,
            products: &self.products,
            dt,
        };
        match self.extras.start_step(&view) {
            HookAction::Continue => {}
            HookAction::Reject { dt_factor } => {
                dt *= valid_factor(dt_factor, "start_step")?;
                last_cause = Some(RetryCause::Hook {
                    hook: "start_step",
                    dt_factor,
                });
            }
            HookAction::Terminate { reason } => {
                return Ok(Prepared::Terminated { reason })
            }
        }
        if let Some(cap) = max_dt {
            dt = dt.min(cap);
        }
        self.remesh_if_needed()?;
        let _prep = timers::guard(Slot::StepPrepare);
        let c = &mut self.components;
        c.physics.prepare(
            self.state.current(),
            &self.derived,
            &mut self.work,
        )?;
        c.burn.prepare(self.state.current(), &self.derived)?;
        Ok(Prepared::Ready(StepPlan {
            dt,
            tries: 0,
            retried: 0,
            redos: 0,
            attempted: false,
            last_cause,
            watch: StallWatch::default(),
            mark: self.work,
            redo: false,
            watch_before: None,
        }))
    }

    /// Opts an open step plan into [`Engine::redo`]. The shared
    /// microphysics and products a redo restores are those the engine
    /// keeps at the start of every step (for retries, `#2225`).
    ///
    /// Idempotent when called more than once before the first try.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Component`] when a try has already been run,
    /// rolled back, or redone on `plan`.
    pub fn enable_redo(&self, plan: &mut StepPlan) -> Result<(), EngineError> {
        if plan.attempted
            || plan.tries > 0
            || plan.retried > 0
            || plan.redos > 0
        {
            return Err(EngineError::Component {
                component: "engine",
                message: "cannot enable redo after a try has been run, rolled back, or redone".to_owned(),
            });
        }
        plan.redo = true;
        Ok(())
    }

    /// Puts back the shared microphysics and products the step started
    /// with, once a try of `plan` has run (before that they are still the
    /// step's own).
    fn restore_step_start(&mut self, plan: &StepPlan) {
        if plan.attempted {
            self.derived.clone_from(&self.step_start.0);
            self.products.clone_from(&self.step_start.1);
        }
    }

    /// Lowers an open plan's step (s) to at most `max_dt` before any try
    /// has been run, rolled back, or redone on it; never raises it.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidStep`] when `max_dt` is not positive
    /// and finite, [`EngineError::Component`] when a try has already been
    /// run, rolled back, or redone on `plan`, and
    /// [`EngineError::TimeStepTooSmall`] when the lowered step falls below
    /// the minimum rail.
    pub fn lower_plan_dt(
        &self,
        plan: &mut StepPlan,
        max_dt: f64,
    ) -> Result<(), EngineError> {
        let max_dt = valid_dt(max_dt, "plan step maximum")?;
        if plan.attempted
            || plan.tries > 0
            || plan.retried > 0
            || plan.redos > 0
        {
            return Err(EngineError::Component {
                component: "engine",
                message: "cannot lower plan dt after a try has been run, rolled back, or redone".to_owned(),
            });
        }
        let dt = plan.dt.min(max_dt);
        if dt < self.rails.min_dt {
            return Err(EngineError::TimeStepTooSmall {
                dt,
                min_dt: self.rails.min_dt,
                last_cause: plan.last_cause.clone(),
            });
        }
        plan.dt = dt;
        Ok(())
    }

    /// Runs one try of `plan.dt` from the accepted state: the split stages,
    /// the structure solve and the end-of-try refresh. A recoverable solve
    /// failure comes back as a retry with the controller's failure step.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::TooManyTries`] when the plan has used its
    /// tries, and any failure a shorter step cannot cure.
    pub fn try_step(
        &mut self,
        plan: &mut StepPlan,
    ) -> Result<TryResult, EngineError> {
        if plan.tries >= self.max_tries {
            return Err(EngineError::TooManyTries {
                tries: self.max_tries,
                dt: plan.dt,
                last_cause: plan.last_cause.clone(),
            });
        }
        if !plan.attempted {
            self.step_start.0.clone_from(&self.derived);
            self.step_start.1.clone_from(&self.products);
        }
        plan.attempted = true;
        plan.mark = self.work;
        self.work.record(WorkEvent::Try, 1);
        self.state.reset_trial();
        if self.v_center != 0.0 {
            let (start, trial) = self.state.split();
            let r_new = start.inner.r + plan.dt * self.v_center;
            if !r_new.is_finite() || r_new < 0.0 {
                let cause = SolveError::Micro(MicroError::OutOfDomain {
                    provider: "moving inner boundary (R_center < 0)",
                    zone: start.n_zones().saturating_sub(1),
                });
                self.count_out_of_domain(&cause);
                let dt = self.components.controller.on_failure(
                    plan.dt,
                    &cause,
                    &self.rails,
                );
                return Ok(TryResult::Retry {
                    dt,
                    cause: RetryCause::Solve(cause),
                });
            }
            trial.inner.r = r_new;
        }
        // Any earlier try of this step, whatever its cause, left derived
        // data and predictor trust that belong to its abandoned state.
        self.retrying = plan.retried > 0;
        if self.retrying {
            // The derived data and products of the abandoned try are
            // replaced by those the step started with.
            self.derived.clone_from(&self.step_start.0);
            self.products.clone_from(&self.step_start.1);
        }
        match self.attempt(plan.dt, &plan.watch) {
            Ok(res) => Ok(res),
            Err(EngineError::Solve(e)) if e.is_recoverable() => {
                self.count_out_of_domain(&e);
                let dt = self.components.controller.on_failure(
                    plan.dt,
                    &e,
                    &self.rails,
                );
                Ok(TryResult::Retry {
                    dt,
                    cause: RetryCause::Solve(e),
                })
            }
            Err(e) => Err(e),
        }
    }

    /// Ends a try that was not accepted: counts its work as wasted, tells
    /// every component ([`Component::on_reject`]), and sets the plan's next
    /// step to `dt`. The accepted state is untouched; the next try starts
    /// from it. A driver may roll back a try that [`Engine::assess_try`]
    /// accepted.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidStep`] when `dt` is not positive and
    /// finite, [`EngineError::TimeStepTooSmall`] when the try that failed was
    /// at or below the minimum rail, and
    /// [`EngineError::TooManyTries`] after the last try; both carry `cause`.
    pub fn roll_back(
        &mut self,
        plan: &mut StepPlan,
        dt: f64,
        cause: RetryCause,
    ) -> Result<(), EngineError> {
        self.wasted.accumulate(&self.work.since(&plan.mark));
        // A failed solve is a rejected try like any other: the step is cut
        // until the solve converges or the step reaches the minimum. It
        // does not count towards `max_tries`, which bounds the controller's
        // own rejections.
        let solve = matches!(cause, RetryCause::Solve(_));
        self.retries.record(&cause);
        self.step_rejections.push((plan.dt, cause.clone()));
        plan.retried += 1;
        if !solve {
            plan.tries += 1;
        }
        // MESA stops when the try that failed was at or below the minimum
        // (`dt <= min_timestep_limit` before the cut, evolve.f90:2240).
        let failed = plan.dt;
        let next_dt = match valid_dt(dt, "retry step") {
            Ok(d) => d,
            Err(e) => {
                self.pre_remesh = None;
                self.for_each_component(|c| c.on_reject());
                return Err(e);
            }
        };
        plan.dt = next_dt;
        plan.last_cause = Some(cause);
        if failed <= self.rails.min_dt {
            self.pre_remesh = None;
            self.for_each_component(|c| c.on_reject());
            return Err(EngineError::TimeStepTooSmall {
                dt: failed,
                min_dt: self.rails.min_dt,
                last_cause: plan.last_cause.clone(),
            });
        }
        if plan.tries >= self.max_tries {
            self.pre_remesh = None;
            self.for_each_component(|c| c.on_reject());
            return Err(EngineError::TooManyTries {
                tries: self.max_tries,
                dt: plan.dt,
                last_cause: plan.last_cause.clone(),
            });
        }
        // Restore the pre-remesh snapshot before `on_reject` so rejection
        // flags recorded by components (e.g. `MesaLimits::rejected`) survive.
        let restored = if let Some(snap) = self.pre_remesh.take() {
            self.restore(&snap)?;
            true
        } else {
            false
        };
        self.for_each_component(|c| c.on_reject());
        if restored {
            self.remap_term = None;
            self.remesh_start = None;
            self.step_start.0.clone_from(&self.derived);
            self.step_start.1.clone_from(&self.products);
            let _prep = timers::guard(Slot::StepPrepare);
            let c = &mut self.components;
            c.physics.prepare(
                self.state.current(),
                &self.derived,
                &mut self.work,
            )?;
            c.burn.prepare(self.state.current(), &self.derived)?;
        }
        Ok(())
    }

    /// Abandons the current try and prepares to run the same step again
    /// without counting a retry or changing `plan.dt` (for a coupled driver
    /// repeating a step with an updated external input).
    ///
    /// Requires [`Engine::enable_redo`] to have been called on `plan`
    /// before the first try. Counts the abandoned try's work as wasted,
    /// calls [`Component::on_reject`] on every component, restores the
    /// shared microphysics and products to those the step started with,
    /// and drops any held Newton factorization.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Component`] when redo was not enabled on
    /// `plan` (without mutating counters, components, or state), and
    /// [`EngineError::TooManyTries`] when `plan.redos` exceeds `max_redos`.
    pub fn redo(
        &mut self,
        plan: &mut StepPlan,
        max_redos: u32,
    ) -> Result<(), EngineError> {
        if !plan.redo {
            return Err(EngineError::Component {
                component: "engine",
                message: "cannot redo a step plan without redo enabled; call Engine::enable_redo before the first try".to_owned(),
            });
        }
        self.wasted.accumulate(&self.work.since(&plan.mark));
        self.for_each_component(|c| c.on_reject());
        self.restore_step_start(plan);
        self.components.newton.invalidate();
        self.redos += 1;
        plan.redos += 1;
        if plan.redos > max_redos {
            return Err(EngineError::TooManyTries {
                tries: max_redos,
                dt: plan.dt,
                last_cause: plan.last_cause.clone(),
            });
        }
        Ok(())
    }

    /// Abandons an assessed try and runs the same step again, leaving no
    /// trace of the abandoned try: MESA's `prepare_to_redo`
    /// (`star/private/evolve.f90:2148-2173`), which restores the
    /// start-of-step state and keeps `dt`, the retry count and the retry
    /// hold as they were. As [`Engine::redo`], except that each component
    /// is told by [`Component::on_redo`] rather than
    /// [`Component::on_reject`], and the stall history loses the abandoned
    /// try, so the next try sees what the abandoned one saw.
    ///
    /// Requires [`Engine::enable_redo`] on `plan` before its first try.
    ///
    /// # Errors
    ///
    /// As [`Engine::redo`] (`max_redos` is MESA's `redo_limit`).
    pub fn repeat_try(
        &mut self,
        plan: &mut StepPlan,
        max_redos: u32,
    ) -> Result<(), EngineError> {
        if !plan.redo {
            return Err(EngineError::Component {
                component: "engine",
                message: "cannot repeat a try of a step plan without redo enabled; call Engine::enable_redo before the first try".to_owned(),
            });
        }
        let abandoned = self.work.since(&plan.mark);
        self.wasted.accumulate(&abandoned);
        self.redone.accumulate(&abandoned);
        self.for_each_component(|c| c.on_redo());
        self.restore_step_start(plan);
        self.components.newton.invalidate();
        if let Some(w) = plan.watch_before.take() {
            plan.watch = w;
        }
        self.redos += 1;
        plan.redos += 1;
        if plan.redos > max_redos {
            return Err(EngineError::TooManyTries {
                tries: max_redos,
                dt: plan.dt,
                last_cause: plan.last_cause.clone(),
            });
        }
        Ok(())
    }

    /// Calls `f` on every component that is not a provider, in recipe
    /// order.
    fn for_each_component(&mut self, f: impl FnMut(&mut dyn Component)) {
        each_component(&mut self.components, f);
    }

    /// Everything between steps that the next step reads, for a restart
    /// photo: the accepted state, every component's snapshot in recipe
    /// order ([`Component::snapshot`]), the predictor history, the shared
    /// products of the last try and the external mass rate. What the engine
    /// derives again is left out (module documentation).
    ///
    /// Taking the snapshot drops the held factorization
    /// ([`Newton::invalidate`]), as a restore from it would, so the running
    /// engine and one restarted from the snapshot continue bit for bit. For
    /// a recipe that reuses its factorization across steps the photo cadence
    /// therefore changes the last bits of the trajectory.
    pub fn snapshot(&mut self) -> EngineSnapshot {
        self.components.newton.invalidate();
        self.capture()
    }

    /// [`Engine::snapshot`] without touching the engine, for the backup a
    /// restore puts back when it fails.
    fn capture(&self) -> EngineSnapshot {
        let components = self
            .component_list()
            .into_iter()
            .map(|x| (x.name(), x.snapshot()))
            .collect();
        EngineSnapshot {
            state: self.state.current().clone(),
            components,
            past: self.past.clone(),
            products: self.products.clone(),
            mass_rate: self.mass_rate.clone(),
            kept: self.kept_zones(),
        }
    }

    /// The kept zones of the accepted state's microphysics.
    fn kept_zones(&self) -> Vec<KeptZone> {
        let d = &self.derived;
        let nz = self.state.current().n_zones();
        if !d.is_current(nz) || d.kept_inputs.len() != nz {
            return Vec::new();
        }
        d.kept_inputs
            .iter()
            .enumerate()
            .filter(|(_, v)| !v[0].is_nan())
            .map(|(zone, v)| {
                let ns = self.state.current().x.n_species();
                let x = d
                    .kept_x
                    .get(zone * ns..(zone + 1) * ns)
                    .filter(|r| !r[0].is_nan())
                    .map_or_else(Vec::new, <[f64]>::to_vec);
                KeptZone {
                    zone,
                    ln_rho: v[0],
                    ln_t: v[1],
                    bound: d.extrapolated.get(zone).copied().unwrap_or(0.0),
                    x,
                    comp_bound: d.comp_bound.get(zone).copied().unwrap_or(0.0),
                }
            })
            .collect()
    }

    /// Rebuilds the accepted state's microphysics after a restore: every
    /// zone at the state, except kept zones, evaluated at their recorded
    /// inputs, so a restored run continues bit for bit like the run that
    /// took the snapshot.
    fn refresh_restored(
        &mut self,
        kept: &[KeptZone],
    ) -> Result<(), EngineError> {
        if kept.is_empty() {
            return Ok(self.refresh_current()?);
        }
        let nz = self.state.current().n_zones();
        let mut at = self.state.current().clone();
        for z in kept {
            if z.zone >= nz {
                return Err(EngineError::Component {
                    component: "snapshot",
                    message: format!("kept zone {} beyond {nz} zones", z.zone),
                });
            }
            at.ln_rho[z.zone] = z.ln_rho;
            at.ln_t[z.zone] = z.ln_t;
            if !z.x.is_empty() {
                if z.x.len() != at.x.n_species() {
                    return Err(EngineError::Component {
                        component: "snapshot",
                        message: format!(
                            "kept zone {} has {} mass fractions",
                            z.zone,
                            z.x.len()
                        ),
                    });
                }
                for (i, v) in z.x.iter().enumerate() {
                    at.x.set(i, z.zone, *v);
                }
            }
        }
        let c = &self.components;
        let micro = Micro::<P, R> {
            eos: &c.eos,
            opacity: &c.opacity,
            neutrino: &c.neutrino,
            species: &self.species,
        };
        micro.refresh(
            &mut self.scratch,
            &at,
            &mut self.derived,
            std::slice::from_ref(&(0..nz)),
            &mut self.work,
        )?;
        let d = &mut self.derived;
        d.extrapolated.resize(nz, 0.0);
        d.kept_inputs.resize(nz, [f64::NAN; 2]);
        let ns = at.x.n_species();
        for z in kept {
            d.extrapolated[z.zone] = z.bound;
            d.kept_inputs[z.zone] = [z.ln_rho, z.ln_t];
            if !z.x.is_empty() {
                d.kept_x.resize(nz * ns, f64::NAN);
                d.comp_bound.resize(nz, 0.0);
                d.kept_x[z.zone * ns..(z.zone + 1) * ns].copy_from_slice(&z.x);
                d.comp_bound[z.zone] = z.comp_bound;
            }
        }
        Ok(())
    }

    fn snapshot_names(&self) -> Vec<&'static str> {
        self.component_list()
            .into_iter()
            .map(Component::name)
            .collect()
    }

    /// Every component that is not a provider, in recipe order.
    ///
    /// Order matters on restore: `mesh` must precede `transport` so that
    /// `StarMesh::restore` resets the shared mesh `generation` counter before
    /// `transport.restore` reads it to tag restored start states.
    fn component_list(&self) -> [&dyn Component; 10] {
        let c = &self.components;
        [
            &c.physics,
            &c.mesh,
            &c.integrator,
            &c.controller,
            &c.limits,
            &c.events,
            &c.newton,
            &c.splitting,
            &c.burn,
            &c.transport,
        ]
    }

    /// Restores a snapshot ([`Engine::snapshot`]) into this engine, which
    /// may have moved on to another zone count. The derived data are
    /// refreshed and any held factorization is dropped.
    ///
    /// A restore that fails leaves the engine as it was: the snapshot is
    /// checked first, and if a component then refuses its data or the
    /// refresh fails, the engine's own snapshot taken beforehand is put
    /// back. If even that fails, the engine is poisoned: every later step
    /// returns an error until a restore succeeds, which defines every input
    /// of the next step again and clears the poison.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Component`] when the snapshot's components
    /// differ from this engine's, a predictor vector does not match the
    /// state, or a component refuses its data, and any error of validating
    /// or refreshing the state or of [`Engine::set_mass_rate`].
    pub fn restore(
        &mut self,
        snap: &EngineSnapshot,
    ) -> Result<(), EngineError> {
        snap.state.validate()?;
        let live = self.snapshot_names();
        let saved: Vec<&str> = snap.components.iter().map(|c| c.0).collect();
        if live != saved {
            return Err(EngineError::Component {
                component: "snapshot",
                message: format!("components {saved:?} differ from {live:?}"),
            });
        }
        let n = snap.state.n_zones() * self.layout.block_size();
        if snap.past.iter().any(|p| p.x.len() != n) {
            return Err(EngineError::Component {
                component: "snapshot",
                message: "a predictor vector does not match the state"
                    .to_owned(),
            });
        }
        let backup = self.capture();
        match self.apply_snapshot(snap) {
            Ok(()) => {
                self.components.newton.invalidate();
                self.poisoned = None;
                Ok(())
            }
            Err(e) => {
                if let Err(again) = self.apply_snapshot(&backup) {
                    self.poisoned = Some(format!(
                        "a failed restore ({e}) could not be undone: {again}"
                    ));
                }
                Err(e)
            }
        }
    }

    /// Writes a checked snapshot into the engine.
    fn apply_snapshot(
        &mut self,
        snap: &EngineSnapshot,
    ) -> Result<(), EngineError> {
        let mut i = 0;
        let mut err = None;
        self.for_each_component(|c| {
            if err.is_none() {
                if let Err(message) = c.restore(&snap.components[i].1) {
                    err = Some(EngineError::Component {
                        component: c.name(),
                        message,
                    });
                }
            }
            i += 1;
        });
        if let Some(e) = err {
            return Err(e);
        }
        let (_, trial) = self.state.split();
        trial.clone_from(&snap.state);
        self.state.accept();
        self.state.reset_trial();
        self.set_mass_rate(snap.mass_rate.clone())?;
        self.past.clone_from(&snap.past);
        self.products.clone_from(&snap.products);
        self.remap_term = None;
        self.refresh_restored(&snap.kept)?;
        Ok(())
    }

    /// Runs one remesh pass on the current accepted state (used to flush a
    /// deferred remesh once at the end of a relax).
    ///
    /// # Errors
    /// As the remesh planner and remap component.
    pub fn remesh_now(&mut self) -> Result<(), EngineError> {
        self.remesh_if_needed()
    }

    fn remesh_if_needed(&mut self) -> Result<(), EngineError> {
        self.remap_term = None;
        self.remesh_start = None;
        self.pre_remesh = None;
        let _whole = timers::guard(Slot::StepRemesh);
        let planned = {
            let _t = timers::guard(Slot::RemeshPlan);
            self.components
                .mesh
                .plan(self.state.current(), &self.budget)?
        };
        if let Some(plan) = planned {
            carries_u(
                self.state.current(),
                self.components.mesh.carries_cell_velocity(),
            )?;
            if self.restore_mesh_on_retry {
                self.pre_remesh = Some(self.capture());
            }
            let old = {
                let _t = timers::guard(Slot::RemeshCopy);
                self.state.current().clone()
            };
            let c = &mut self.components;
            let (cur, trial) = self.state.split();
            let term = {
                let _t = timers::guard(Slot::RemeshRemap);
                c.mesh.remap(&plan, cur, trial, &mut self.work)?
            };
            if c.mesh.last_remap_deferred() {
                self.pre_remesh = None;
                return Ok(());
            }
            trial.validate()?;
            let carry_timer = timers::guard(Slot::RemeshCarry);
            // The transport's own start states go through the same
            // reconstruction as the state (`#2225`).
            {
                let new = trial.clone();
                let (mesh, layout) = (&c.mesh, &self.layout);
                let mut carry =
                    |lr: &[f64], lt: &[f64]| -> Result<Carried, EngineError> {
                        let nz = old.n_zones();
                        if lr.len() != nz || lt.len() != nz {
                            return Ok(None);
                        }
                        let mut s = old.clone();
                        s.ln_rho.copy_from_slice(lr);
                        s.ln_t.copy_from_slice(lt);
                        let mut v = vec![0.0; nz * layout.block_size()];
                        layout.gather(&s, &mut v)?;
                        let Some(out) = mesh.remap_vector(&plan, layout, &v)?
                        else {
                            return Ok(None);
                        };
                        let mut n = new.clone();
                        layout.scatter(&out, &mut n)?;
                        Ok(Some((n.ln_rho, n.ln_t)))
                    };
                c.transport.carry_through_remesh(&new.dm, &mut carry)?;
                // And a composition it keeps (`#2226`).
                let mut carry_x = |x: &SpeciesMajor| -> Result<
                    Option<SpeciesMajor>,
                    EngineError,
                > {
                    if x.n_zones() != old.n_zones()
                        || x.n_species() != old.x.n_species()
                    {
                        return Ok(None);
                    }
                    mesh.remap_composition(&plan, x)
                };
                c.transport.carry_composition_through_remesh(&mut carry_x)?;
            }
            // The held factorization belongs to the old zones, also when
            // the count is unchanged: after a split and a merge the zones
            // between them sit one index further on (`#2222`).
            c.newton.invalidate();
            let carried: Option<Vec<Vec<f64>>> = self
                .past
                .iter()
                .map(|p| c.mesh.remap_vector(&plan, &self.layout, &p.x))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .collect();
            match carried {
                Some(xs) => {
                    for (p, x) in self.past.iter_mut().zip(xs) {
                        p.x = x;
                    }
                }
                None => self.past.clear(),
            }
            drop(carry_timer);
            let refresh_timer = timers::guard(Slot::RemeshRefresh);
            let moved = match self.remesh_refresh {
                RemeshRefresh::Full => None,
                _ => c.mesh.moved_cells(),
            };
            self.state.accept();
            match moved {
                Some(map) => self.refresh_moved(&map)?,
                None => self.refresh_current()?,
            }
            drop(refresh_timer);
            self.for_each_component(|c| c.on_remesh());
            self.remap_term = Some(term);
            let _t = timers::guard(Slot::RemeshCopy);
            self.remesh_start =
                Some((self.state.current().clone(), self.derived.clone()));
        }
        Ok(())
    }

    /// Empties every cache the engine holds, as a remesh does: the shared
    /// microphysics are evaluated afresh for the accepted state (no kept
    /// or extrapolated zone), the held factorization is dropped, and the
    /// providers' and row contributors' working storage starts empty.
    /// Component memory and past solutions are kept. Results of later
    /// steps change only through the caches' own tolerances, so a run
    /// that calls this right before a remesh must give the same bits as
    /// one that does not (`#2222`).
    ///
    /// # Errors
    /// On a provider failure for the accepted state.
    pub fn clear_caches(&mut self) -> Result<(), EngineError> {
        self.components.newton.invalidate();
        self.scratch = MicroScratch::new();
        self.rows = RowScratch::new();
        self.derived.invalidate();
        self.refresh_current()?;
        Ok(())
    }

    /// The transport's correction after a split structure solve
    /// ([`Transport::after_structure`]), renewing the microphysics of the
    /// zones it changed.
    fn after_structure(
        &mut self,
        comp: Option<(f64, f64)>,
    ) -> Result<(), EngineError> {
        let before = MicroInputs::of(self.state.trial());
        let (_, trial) = self.state.split();
        if self.components.transport.after_structure(trial)? {
            before.invalidate_changed(&mut self.derived, trial, comp);
        }
        Ok(())
    }

    /// Runs the split sequence of one try and collects its estimates.
    ///
    /// The shared products are cleared at the start of the try, and each
    /// stage that makes one writes it as soon as it has run: transport
    /// after its split step (or after the structure solve, when it runs in
    /// Newton), burn after its split step. A stage therefore reads the
    /// products of the stages before it in this try, and nothing from an
    /// earlier try.
    /// The [`SplitOp::Premix`] stage of a try of `h` (s): premixes the
    /// trial with fresh microphysics and renews them in the zones it
    /// changed (`comp` as in [`MicroInputs::invalidate_changed`]).
    fn premix_stage(
        &mut self,
        h: f64,
        comp: Option<(f64, f64)>,
    ) -> Result<(), EngineError> {
        let _t = timers::guard(Slot::StepTransport);
        self.ensure_trial_derived()?;
        let before = MicroInputs::of(self.state.trial());
        let (_, trial) = self.state.split();
        self.components.transport.premix(
            trial,
            &self.derived,
            h,
            &mut self.work,
        )?;
        before.invalidate_changed(&mut self.derived, trial, comp);
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn attempt(
        &mut self,
        dt: f64,
        watch: &StallWatch,
    ) -> Result<TryResult, EngineError> {
        let mut terms = Vec::new();
        self.structure_solves = 0;
        let tol = self.budget.tolerance(ErrorSource::Cache);
        let comp = (self.comp_sensitivity > 0.0 && tol > 0.0)
            .then_some((self.comp_sensitivity, tol));
        self.products.clear();
        self.components.splitting.reset_adaptive_pass();
        let stages = self.components.splitting.stages().to_vec();
        let mut early_stopped_structure = false;
        for (stage_idx, stage) in stages.iter().enumerate() {
            let h = stage.fraction * dt;
            match stage.op {
                SplitOp::Transport => {
                    let _t = timers::guard(Slot::StepTransport);
                    if self.components.transport.reads_derived() {
                        self.ensure_trial_derived()?;
                    }
                    let before = MicroInputs::of(self.state.trial());
                    let (_, trial) = self.state.split();
                    self.components.transport.split_step(
                        trial,
                        &self.derived,
                        &self.products,
                        h,
                        &mut self.work,
                    )?;
                    before.invalidate_changed(&mut self.derived, trial, comp);
                    self.components
                        .transport
                        .write_products(&mut self.products);
                    self.check_products()?;
                }
                SplitOp::Burn => {
                    let before = MicroInputs::of(self.state.trial());
                    let (_, trial) = self.state.split();
                    self.components.burn.split_step(
                        trial,
                        &self.products,
                        h,
                        &mut self.work,
                    )?;
                    before.invalidate_changed(&mut self.derived, trial, comp);
                    self.components.burn.write_products(&mut self.products);
                    self.check_products()?;
                }
                SplitOp::Premix => self.premix_stage(h, comp)?,
                SplitOp::MassChange => {
                    let _t = timers::guard(Slot::StepMass);
                    let (_, trial) = self.state.split();
                    let rate = self
                        .mass_rate
                        .clone()
                        .or_else(|| self.components.mesh.mass_rate(trial));
                    if let Some(rate) = rate {
                        let before = MicroInputs::of(trial);
                        terms.push(self.components.mesh.change_mass(
                            trial,
                            rate.mdot * h,
                            &rate,
                            &mut self.work,
                        )?);
                        if let Some(mut map) =
                            self.components.mesh.take_mass_map()
                        {
                            map.mdot = rate.mdot;
                            self.products.mass_map = Some(map);
                        }
                        before.invalidate_changed(
                            &mut self.derived,
                            trial,
                            comp,
                        );
                    }
                }
                SplitOp::Structure => {
                    if self.components.transport.skip_structure()
                        && !early_stopped_structure
                    {
                        // Only a later structure solve may be skipped: a
                        // try without one would be accepted unsolved
                        // (`#2226`).
                        if self.structure_solves == 0 {
                            return Err(EngineError::Component {
                                component: "transport",
                                message: "asked to skip the first structure \
                                          solve of the try; only a later one \
                                          may be skipped"
                                    .into(),
                            });
                        }
                        continue;
                    }
                    let _t = timers::guard(Slot::StepStructure);
                    let has_later_structure = stages[stage_idx + 1..]
                        .iter()
                        .any(|s| s.op == SplitOp::Structure);
                    let subsequent_sweep = self.structure_solves > 0;
                    self.structure_solve(
                        h,
                        has_later_structure,
                        subsequent_sweep,
                        &mut terms,
                    )?;
                    early_stopped_structure =
                        self.components.newton.last_stopped_early();
                    self.after_structure(comp)?;
                    if self.components.transport.mode()
                        == TransportMode::InNewton
                    {
                        self.components
                            .transport
                            .write_products(&mut self.products);
                        self.check_products()?;
                    }
                }
            }
        }
        // Run adaptive `(Transport, Structure)` corrector passes BEFORE
        // `end_try`, `ensure_trial_derived`, and `finish_try` so those hooks
        // and `assess_try` (`limits`, `controller`, `events`, `check_model`)
        // each execute once on the final refined state with every pass's terms.
        let preview_split = self.components.splitting.estimate();
        let split_assessment = self.budget.assess(&[preview_split]);
        let split_ratio = split_assessment.ratio_of(ErrorSource::Split);
        if !within_stall_limit(split_ratio) {
            let mut preview_watch = watch.clone();
            preview_watch.observe(
                dt,
                &[preview_split],
                &split_assessment,
                self.components.integrator.order(),
            );
            if preview_watch.has_stalled(ErrorSource::Split) {
                let limit = STALL_RATIO_LIMIT
                    * self.budget.tolerance(ErrorSource::Split);
                if let Some(retry) =
                    self.adaptive_split_refine(dt, comp, &mut terms, limit)?
                {
                    return Ok(retry);
                }
            }
        }
        let _end = timers::guard(Slot::StepTryEnd);
        let (_, trial) = self.state.split();
        self.components.transport.end_try(trial, dt)?;
        let c = &self.components;
        terms.extend([
            c.splitting.estimate(),
            c.transport.estimate(),
            c.burn.estimate(),
            c.mesh.estimate(),
        ]);
        terms.extend(self.remap_term);
        self.ensure_trial_derived()?;
        self.finish_try(dt)?;
        terms.extend(self.derived.cache_term());
        Ok(TryResult::Finished(terms))
    }

    /// The physics' end of the try ([`Physics::finish_try`]) on the solved
    /// trial and its microphysics. The trial's fields are lent to the hook
    /// (moved, not copied) and put back whatever it returns.
    fn finish_try(&mut self, dt: f64) -> Result<(), EngineError> {
        let (start, trial) = self.state.split();
        let physics = &mut self.components.physics;
        let nb = self.layout.block_size();
        let ln_r_low: Vec<f64> = self
            .layout
            .offset(VarClass::Structure(StructVar::LnR))
            .filter(|_| self.x_low.len() == trial.n_zones() * nb)
            .map_or_else(Vec::new, |o| {
                self.x_low.iter().skip(o).step_by(nb).copied().collect()
            });
        if let Some(v) = physics.end_velocities(start, trial, &ln_r_low, dt)? {
            trial.vel = Some(v);
        }
        let mut fields = std::mem::take(&mut trial.fields);
        let owner = physics.name();
        let out = physics.finish_try(
            start,
            trial,
            &self.derived,
            dt,
            &mut OwnedFields::new(owner, trial.n_zones(), &mut fields),
        );
        trial.fields = fields;
        out
    }

    /// Checks the lengths of the shared products against the trial state.
    fn check_products(&self) -> Result<(), EngineError> {
        self.products
            .validate(self.state.trial().n_zones())
            .map_err(|message| EngineError::Component {
                component: "products",
                message,
            })
    }

    /// One Newton solve per integrator stage over the assembled system.
    /// The first structure solve of a try starts from the prediction; a
    /// later one starts from the trial state as the earlier passes left it
    /// (their solution with the composition solved again), with no
    /// one-iteration estimate.
    fn structure_solve(
        &mut self,
        dt: f64,
        has_later_structure: bool,
        subsequent_sweep: bool,
        terms: &mut Vec<EstimatorTerm>,
    ) -> Result<(), EngineError> {
        let Self {
            components,
            state,
            derived,
            scratch,
            rows,
            layout,
            budget,
            extras,
            species,
            work,
            past,
            products,
            retrying,
            remap_term,
            structure_solves,
            eval_backoffs,
            second_attempts,
            x_low,
            ..
        } = self;
        let Components {
            eos,
            opacity,
            neutrino,
            physics,
            mesh,
            integrator,
            linear,
            newton,
            burn,
            transport,
            ..
        } = components;
        let (layout, budget, extras, species) =
            (&*layout, &*budget, &*extras, &species[..]);
        let (start, trial) = state.split();
        let coupled = transport.mode() == TransportMode::InNewton;
        let products = &*products;
        physics.prepare_structure(start, trial, products, dt, work)?;
        if coupled {
            transport.prepare_structure(start, trial, products, dt, work)?;
        }
        mesh.prepare_structure(start, trial, products, dt, work)?;
        burn.prepare_structure(start, trial, products, dt, work)?;
        let (physics, mesh, burn, integrator) =
            (&*physics, &*mesh, &*burn, &*integrator);
        let n = trial.n_zones() * layout.block_size();
        let mut history = Vec::with_capacity(integrator.n_stages() + 1);
        let mut x = vec![0.0; n];
        layout.gather(trial, &mut x)?;
        history.push(x.clone());
        x_low.splice(.., std::iter::repeat_n(0.0, n));
        // Only the first structure solve of the try reads the past.
        *structure_solves += 1;
        let past = &past[..past.len() * usize::from(*structure_solves == 1)];
        let trust = remap_term.is_none() && !*retrying;
        newton.predicted(predict(integrator, past, trust, layout, dt, &mut x));
        newton.eval_backoff_context(*retrying, work.steps == 0);
        let coupled_transport = coupled.then_some(&*transport);
        for i in 0..integrator.n_stages() {
            let stage = integrator.stage(i);
            let outcome = {
                let mut system = StageSystem::<P, R, E> {
                    layout,
                    start,
                    trial: &mut *trial,
                    derived: &mut *derived,
                    micro: Micro {
                        eos: &*eos,
                        opacity: &*opacity,
                        neutrino: &*neutrino,
                        species,
                    },
                    scratch: &mut *scratch,
                    physics,
                    mesh,
                    burn,
                    transport: coupled_transport,
                    integrator,
                    stage: &stage,
                    history: &history,
                    low: &mut *x_low,
                    dt,
                    extras,
                    products,
                    rows: &mut *rows,
                };
                newton.solve_context(has_later_structure);
                newton.set_subsequent_sweep(subsequent_sweep);
                let res = newton.solve(
                    &mut system,
                    linear,
                    &mut x,
                    budget.tolerance(ErrorSource::Newton),
                    work,
                );
                *eval_backoffs += newton.take_eval_backoffs();
                let (made, converged) = newton.take_second_attempts();
                second_attempts.0 += made;
                second_attempts.1 += converged;
                res?
            };
            terms.push(outcome.error);
            history.push(x.clone());
        }
        let cache_tol = budget.tolerance(ErrorSource::Cache);
        keep_settled(layout, trial, derived, &x, cache_tol);
        layout.scatter(&x, trial)?;
        let mut w = vec![0.0; n];
        integrator.weights(layout, &x, &mut w);
        terms.push(integrator.estimate(&history, &w, dt));
        Ok(())
    }

    /// Applies the budget, the stall rule, the step-size limits, the
    /// controller, the event locator and the check-model hook to a
    /// finished try of `plan.dt`. Nothing is recorded: the controller
    /// records an acceptance only in [`Engine::commit`], after the event
    /// locator and the hook have also passed the try.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidStep`] when the controller proposes a
    /// step that is not positive and finite or the hook a factor outside
    /// `(0, 1)`.
    pub fn assess_try(
        &mut self,
        plan: &mut StepPlan,
        terms: &[EstimatorTerm],
    ) -> Result<TryVerdict, EngineError> {
        let _t = timers::guard(Slot::StepAssess);
        let dt = plan.dt;
        if plan.redo {
            plan.watch_before = Some(plan.watch.clone());
        }
        let watch = &mut plan.watch;
        let c = &mut self.components;
        let time_order = c.integrator.order();
        let assessment = self.budget.assess(terms);
        watch.observe(dt, terms, &assessment, time_order);
        let basis = self
            .budget
            .assess_where(terms, |s| s.dt_order() > 0 && !watch.has_stalled(s));
        self.rails.limits.clear();
        c.limits.limits(
            self.state.current(),
            self.state.trial(),
            dt,
            &mut self.rails.limits,
        );
        match c.limits.verdict() {
            LimitVerdict::Keep => {}
            LimitVerdict::Retry { control, dt_factor } => {
                return Ok(TryVerdict::Retry {
                    dt: dt * valid_factor(dt_factor, control)?,
                    cause: RetryCause::Limit { control, dt_factor },
                });
            }
            LimitVerdict::Stop { control, message } => {
                return Err(EngineError::Component {
                    component: control,
                    message,
                });
            }
        }
        let controller = c.controller.name();
        let next_dt =
            match c.controller.decide(dt, &basis, time_order, &self.rails) {
                StepDecision::Accept { next_dt } => valid_dt(
                    limited_next(&c.controller, dt, &assessment, next_dt),
                    controller,
                )?,
                StepDecision::Reject { retry_dt } => {
                    return Ok(TryVerdict::Retry {
                        dt: valid_dt(retry_dt, controller)?,
                        cause: RetryCause::Budget {
                            limiting: basis.limiting,
                            ratio: basis.ratio,
                        },
                    })
                }
            };
        let age = self.state.current().age;
        if let Some(hit) =
            c.events
                .locate(self.state.current(), self.state.trial(), age, dt)
        {
            if event_inside(hit.fraction, age, dt) {
                return Ok(TryVerdict::Retry {
                    dt: dt * hit.fraction,
                    cause: RetryCause::Event { name: hit.name },
                });
            }
        }
        let view = StepView {
            state: self.state.trial(),
            derived: &self.derived,
            products: &self.products,
            dt,
        };
        let terminate = match self.extras.check_model(&view) {
            HookAction::Continue => None,
            HookAction::Reject { dt_factor } => {
                let f = valid_factor(dt_factor, "check_model")?;
                return Ok(TryVerdict::Retry {
                    dt: dt * f,
                    cause: RetryCause::Hook {
                        hook: "check_model",
                        dt_factor,
                    },
                });
            }
            HookAction::Terminate { reason } => Some(reason),
        };
        for stall in watch.stalls() {
            let ratio = assessment.ratio_of(stall.source);
            if !within_stall_limit(ratio) {
                return Err(EngineError::StallOverLimit {
                    source: stall.source,
                    ratio,
                    limit: STALL_RATIO_LIMIT,
                    model_number: self.state.current().model_number + 1,
                    tries: watch.tries_of(stall.source),
                });
            }
        }
        Ok(TryVerdict::Accept(Acceptance {
            next_dt,
            basis,
            assessment,
            terminate,
        }))
    }

    /// Runs extra `(Transport, Structure)` corrector passes only when
    /// `ErrorSource::Split` would stall above [`STALL_RATIO_LIMIT`], before
    /// `end_try`, `finish_try`, and `assess_try` run, so normal steps stay
    /// bit-identical and end-of-try hooks never run twice.
    ///
    /// Every extra pass pushes its `Newton`/`Time` terms directly into `terms`,
    /// matching a fixed-pass run of the same total pass count.
    ///
    /// If the splitting component requests a `0.5 * dt` retry, this returns
    /// `Ok(Some(TryResult::Retry { cause: RetryCause::Limit { .. }, .. }))`
    /// without calling `end_try` or `finish_try`; repeated retries terminate
    /// through [`Engine::roll_back`] / [`Engine::try_step`] at `self.max_tries`
    /// (`EngineError::TooManyTries`) or `self.rails.min_dt`
    /// (`EngineError::TimeStepTooSmall`). A poisoned lock fails fatally with
    /// `EngineError::Component`.
    fn adaptive_split_refine(
        &mut self,
        dt: f64,
        comp: Option<(f64, f64)>,
        terms: &mut Vec<EstimatorTerm>,
        limit: f64,
    ) -> Result<Option<TryResult>, EngineError> {
        use crate::split::AdaptiveRetryReason;
        self.components.splitting.reset_adaptive_pass();
        loop {
            let pass = self.structure_solves;
            match self.components.splitting.adaptive_pass(pass, limit) {
                Ok(true) => {}
                Ok(false) => return Ok(None),
                Err(AdaptiveRetryReason::Poisoned) => {
                    return Err(EngineError::Component {
                        component: "splitting",
                        message: "adaptive splitting state poisoned".to_owned(),
                    });
                }
                Err(reason) => {
                    return Ok(Some(TryResult::Retry {
                        dt: 0.5 * dt,
                        cause: RetryCause::Limit {
                            control: reason.control(),
                            dt_factor: 0.5,
                        },
                    }));
                }
            }
            {
                let _t = timers::guard(Slot::StepTransport);
                if self.components.transport.reads_derived() {
                    self.ensure_trial_derived()?;
                }
                let before = MicroInputs::of(self.state.trial());
                let (_, trial) = self.state.split();
                self.components.transport.split_step(
                    trial,
                    &self.derived,
                    &self.products,
                    dt,
                    &mut self.work,
                )?;
                before.invalidate_changed(&mut self.derived, trial, comp);
                self.components.transport.write_products(&mut self.products);
                self.check_products()?;
            }
            {
                let _t = timers::guard(Slot::StepStructure);
                self.structure_solve(
                    dt,
                    false,
                    self.structure_solves > 0,
                    terms,
                )?;
                self.after_structure(comp)?;
                if self.components.transport.mode() == TransportMode::InNewton {
                    self.components
                        .transport
                        .write_products(&mut self.products);
                    self.check_products()?;
                }
            }
        }
    }

    /// Commits an accepted try: the controller records it
    /// ([`Controller::accepted`]), stalls and order-0 excesses enter the
    /// confidence report, the trial becomes the accepted state with its age,
    /// model number and next step, and every component is told
    /// ([`Component::on_accept`]).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the accepted state cannot be gathered
    /// for the predictor's history (a layout mismatch).
    pub fn commit(
        &mut self,
        plan: StepPlan,
        acceptance: Acceptance,
    ) -> Result<StepOutcome, EngineError> {
        let _t = timers::guard(Slot::StepCommit);
        let Acceptance {
            next_dt,
            basis,
            assessment,
            terminate,
        } = acceptance;
        let StepPlan { dt, watch, .. } = plan;
        let c = &mut self.components;
        c.controller.accepted(dt, &basis);
        let next_dt = self.rails.clamp(next_dt, dt);
        let (_, trial) = self.state.split();
        trial.age += dt;
        trial.dt = next_dt;
        trial.model_number += 1;
        let model_number = trial.model_number;
        for stall in watch.stalls() {
            let ratio = assessment.ratio_of(stall.source);
            if ratio > 1.0 {
                self.confidence.approximations.push(ModelApproximation {
                    model_number,
                    ratio,
                    ..stall
                });
            }
        }
        for source in ErrorSource::ALL {
            let ratio = assessment.ratio_of(source);
            if source.dt_order() == 0 && ratio > 1.0 {
                self.confidence.excesses.push(BudgetExcess {
                    model_number,
                    source,
                    ratio,
                    remedy: source.remedy(),
                });
            }
        }
        self.state.accept();
        self.pre_remesh = None;
        self.work.record(WorkEvent::Step, 1);
        let depth = self.components.integrator.predictor_depth();
        if depth > 0 {
            let mut x = vec![
                0.0;
                self.layout.block_size()
                    * self.state.current().n_zones()
            ];
            self.layout.gather(self.state.current(), &mut x)?;
            self.past.insert(0, PastStep { dt, x });
            self.past.truncate(depth);
        }
        let accepted = self.state.current();
        each_component(&mut self.components, |c| c.on_accept(accepted));
        Ok(match terminate {
            Some(reason) => StepOutcome::Terminated { reason },
            None => StepOutcome::Accepted {
                dt,
                next_dt,
                assessment,
            },
        })
    }
}

/// Calls `f` on every component of `c` that is not a provider, in recipe
/// order.
fn each_component<P: MathPolicy, R: Recipe<P>>(
    c: &mut Components<P, R>,
    mut f: impl FnMut(&mut dyn Component),
) {
    f(&mut c.physics);
    f(&mut c.mesh);
    f(&mut c.integrator);
    f(&mut c.controller);
    f(&mut c.limits);
    f(&mut c.events);
    f(&mut c.newton);
    f(&mut c.splitting);
    f(&mut c.burn);
    f(&mut c.transport);
}

/// What [`Engine::prepare_step`] opened.
// Returned once per step and unpacked at once; boxing the plan would add
// an allocation per step.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum Prepared {
    /// A step is open; its tries share the plan.
    Ready(StepPlan),
    /// The start-step hook ended the run before a step.
    Terminated {
        /// The hook's reason.
        reason: String,
    },
}

/// The state shared by the tries of one step: the step to try next, the
/// tries used, the last retry's cause and the stall history.
#[derive(Debug)]
pub struct StepPlan {
    dt: f64,
    /// Rolled-back tries that count towards `max_tries` (every cause but a
    /// failed solve).
    tries: u32,
    /// Every rolled-back try of this step, failed solves included: the next
    /// try is a retry and must not trust what the abandoned try left.
    retried: u32,
    /// Redos performed on this plan (separate from `tries` and `retried`).
    redos: u32,
    /// Whether `try_step` has been called on this plan.
    attempted: bool,
    last_cause: Option<RetryCause>,
    watch: StallWatch,
    mark: CostCounters,
    /// Whether the driver opted into redo via [`Engine::enable_redo`].
    redo: bool,
    /// The stall history before the last assessed try, kept only on a
    /// plan opted into redo, so [`Engine::repeat_try`] can take that try
    /// back out of it.
    watch_before: Option<StallWatch>,
}

impl StepPlan {
    /// The step the next try takes (s).
    #[must_use]
    pub const fn dt(&self) -> f64 {
        self.dt
    }

    /// Tries rolled back so far in this step that count towards the
    /// engine's `max_tries`: every cause but a failed solve.
    #[must_use]
    pub const fn tries(&self) -> u32 {
        self.tries
    }

    /// Every try rolled back so far in this step, failed solves included.
    #[must_use]
    pub const fn retried(&self) -> u32 {
        self.retried
    }

    /// Redos performed so far on this plan (separate from
    /// [`StepPlan::tries`] and [`StepPlan::retried`]).
    #[must_use]
    pub const fn redos(&self) -> u32 {
        self.redos
    }

    /// Whether [`Engine::enable_redo`] has opted this plan into redo.
    #[must_use]
    pub const fn redo_enabled(&self) -> bool {
        self.redo
    }
}

/// What [`Engine::try_step`] produced.
#[derive(Debug)]
pub enum TryResult {
    /// The try ran to the end; its estimates go to [`Engine::assess_try`].
    Finished(Vec<EstimatorTerm>),
    /// A recoverable solve failure; roll back and retry with `dt` (s).
    Retry {
        /// The controller's failure step (s).
        dt: f64,
        /// The failure.
        cause: RetryCause,
    },
}

/// The verdict of [`Engine::assess_try`].
#[derive(Debug)]
pub enum TryVerdict {
    /// The try passed; [`Engine::commit`] makes it the accepted state.
    Accept(Acceptance),
    /// Roll back and retry with `dt` (s).
    Retry {
        /// The step to try next (s).
        dt: f64,
        /// Why.
        cause: RetryCause,
    },
}

/// An accepted try waiting for [`Engine::commit`].
#[derive(Debug)]
pub struct Acceptance {
    next_dt: f64,
    basis: Assessment,
    assessment: Assessment,
    terminate: Option<String>,
}

impl Acceptance {
    /// The budget assessment of the try, with every source.
    #[must_use]
    pub const fn assessment(&self) -> &Assessment {
        &self.assessment
    }

    /// The next step proposed for the accepted try (s), before
    /// [`Engine::commit`] clamps it to the engine's rails.
    #[must_use]
    pub const fn next_dt(&self) -> f64 {
        self.next_dt
    }

    /// Lowers the next step proposed for the accepted try (s) to at most
    /// `max_dt`; never raises it.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidStep`] when `max_dt` is not positive
    /// and finite.
    pub fn cap_next_dt(&mut self, max_dt: f64) -> Result<(), EngineError> {
        let max_dt = valid_dt(max_dt, "next_dt cap")?;
        self.next_dt = self.next_dt.min(max_dt);
        Ok(())
    }
}

/// `#2225`: a remesher that does not carry the cell velocity `u` refuses a
/// state that has it, by name, rather than drop it.
fn carries_u(state: &State, carries: bool) -> Result<(), EngineError> {
    if state.u.is_some() && !carries {
        return Err(EngineError::Component {
            component: "remesh",
            message: "this remesher does not carry the cell velocity u \
                      (u_flag); MESA's split_merge_amr does"
                .into(),
        });
    }
    Ok(())
}

/// The accepted state and every component's internal state
/// ([`Engine::snapshot`]).
#[derive(Debug, Clone, PartialEq)]
pub struct EngineSnapshot {
    /// The accepted state.
    pub state: State,
    /// Each component's name and snapshot, in recipe order.
    pub components: Vec<(&'static str, Vec<f64>)>,
    /// The predictor history ([`Integrator::predict`]).
    pub past: Vec<PastStep>,
    /// The shared products of the last try (seen by the next start-step
    /// hook).
    pub products: StepProducts,
    /// The external mass rate ([`Engine::set_mass_rate`]).
    pub mass_rate: Option<MassRate>,
    /// Zones whose microphysics were kept from the last Newton iterate
    /// rather than evaluated at the state (`#2225`), with the inputs they
    /// were evaluated at, so a restore rebuilds them exactly.
    pub kept: Vec<KeptZone>,
}

/// A zone whose microphysics were kept from the last Newton iterate
/// ([`EngineSnapshot::kept`]).
#[derive(Debug, Clone, PartialEq)]
pub struct KeptZone {
    /// Zone index.
    pub zone: usize,
    /// `ln rho` the data were evaluated at.
    pub ln_rho: f64,
    /// `ln T` the data were evaluated at.
    pub ln_t: f64,
    /// The error bound charged for them ([`Derived::extrapolated`]).
    pub bound: f64,
    /// The mass fractions they were evaluated at, when a split stage
    /// changed the composition under them ([`Derived::kept_x`]); empty
    /// for the state's composition.
    pub x: Vec<f64>,
    /// The part of `bound` charged for that change.
    pub comp_bound: f64,
}

/// A provider input found out of domain on a trial state, recovered by a
/// shorter step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomainMiss {
    /// Provider name.
    pub provider: &'static str,
    /// Global zone index.
    pub zone: usize,
    /// How many tries failed there.
    pub count: u64,
}

/// Relative part of the event landing tolerance (fraction of the step).
pub const EVENT_LANDING_TOL: f64 = 1e-9;

/// Whether an event at `fraction` of a step of length `dt` (s) from age
/// `age` (s) lies inside the step, so the step is cut to land on it.
///
/// An event within `EVENT_LANDING_TOL * dt + 4 eps (|age| + dt)` of either
/// end counts as landed: the retry step `dt * fraction` and the age sum
/// round, so a locator asked again on the shortened step may report a
/// fraction just below one (or an event already landed may report one
/// just above zero), and cutting again would walk the step to the minimum.
#[must_use]
pub fn event_inside(fraction: f64, age: f64, dt: f64) -> bool {
    let slack = EVENT_LANDING_TOL * dt + 4.0 * f64::EPSILON * (age.abs() + dt);
    fraction * dt > slack && (1.0 - fraction) * dt > slack
}

/// The controller's proposal `next_dt` (s) bounded by every limit source
/// ([`ErrorSource::is_limit`]) of `assessment` (`#2226`): a limit only
/// shortens the next step. A NaN proposal or a NaN bound gives NaN, which
/// `valid_dt` refuses naming the controller: a bound is never ignored.
fn limited_next<C: Controller + ?Sized>(
    controller: &C,
    dt: f64,
    assessment: &Assessment,
    next_dt: f64,
) -> f64 {
    ErrorSource::ALL
        .into_iter()
        .filter(|s| s.is_limit())
        .map(|s| controller.limit(dt, assessment.ratio_of(s)))
        .fold(next_dt, |a, b| if b < a || b.is_nan() { b } else { a })
}

/// `dt` if it is a positive, finite step (s).
fn valid_dt(dt: f64, from: &'static str) -> Result<f64, EngineError> {
    if dt.is_finite() && dt > 0.0 {
        Ok(dt)
    } else {
        Err(EngineError::InvalidStep { value: dt, from })
    }
}

/// `f` if it is a step multiplier in `(0, 1)`.
fn valid_factor(f: f64, from: &'static str) -> Result<f64, EngineError> {
    if f > 0.0 && f < 1.0 {
        Ok(f)
    } else {
        Err(EngineError::InvalidStep { value: f, from })
    }
}

/// The per-source error history of one step, for the stall rule (module
/// documentation).
#[derive(Debug, Clone, Default)]
struct StallWatch {
    /// Step and estimate (sum of the source's terms) of the last finished
    /// try, per source.
    last: [Option<(f64, f64)>; N_SOURCES],
    /// Set once a source has stalled in this step; the model number and
    /// ratio are filled in at acceptance.
    stalled: [Option<ModelApproximation>; N_SOURCES],
    /// Step and per-source estimates of every finished try, for
    /// [`EngineError::StallOverLimit`].
    tries: Vec<(f64, [f64; N_SOURCES])>,
}

impl StallWatch {
    /// Records a finished try of length `dt` and applies the stall test to
    /// every source whose error should shrink with the step.
    fn observe(
        &mut self,
        dt: f64,
        terms: &[EstimatorTerm],
        assessment: &Assessment,
        time_order: u32,
    ) {
        let mut sums = [0.0; N_SOURCES];
        for t in terms {
            sums[t.source.slot()] += t.value;
        }
        self.tries.push((dt, sums));
        for (slot, source) in ErrorSource::ALL.into_iter().enumerate() {
            let order = match source {
                ErrorSource::Time => time_order.max(1),
                s => s.dt_order(),
            };
            // A limit is not an error: it never stalls (`#2226`).
            if order == 0 || source.is_limit() {
                continue;
            }
            let e_a = sums[slot];
            if self.stalled[slot].is_none() && assessment.ratio_of(source) > 1.0
            {
                if let Some((dt_b, e_b)) = self.last[slot] {
                    if stalled(order, dt_b, e_b, dt, e_a) {
                        self.stalled[slot] = Some(ModelApproximation {
                            model_number: 0,
                            source,
                            ratio: 0.0,
                            dt_before: dt_b,
                            estimate_before: e_b,
                            dt_after: dt,
                            estimate_after: e_a,
                        });
                    }
                }
            }
            self.last[slot] = Some((dt, e_a));
        }
    }

    fn has_stalled(&self, source: ErrorSource) -> bool {
        ErrorSource::ALL
            .iter()
            .position(|s| *s == source)
            .is_some_and(|i| self.stalled[i].is_some())
    }

    fn stalls(&self) -> impl Iterator<Item = ModelApproximation> + '_ {
        self.stalled.iter().flatten().copied()
    }

    /// Step and estimate of `source` in every try so far.
    fn tries_of(&self, source: ErrorSource) -> Vec<(f64, f64)> {
        self.tries
            .iter()
            .map(|(dt, sums)| (*dt, sums[source.slot()]))
            .collect()
    }
}

/// Whether a stalled source's ratio may be accepted: at most
/// [`STALL_RATIO_LIMIT`], with a NaN or infinite ratio over the limit.
fn within_stall_limit(ratio: f64) -> bool {
    ratio.is_finite() && ratio <= STALL_RATIO_LIMIT
}

/// Whether an estimate `e_b` at step `dt_b` that became `e_a` at the
/// shorter step `dt_a` has stalled for a source of order `q` in the step:
/// `e_a > e_b (dt_a / dt_b)^(q/2)`, tested as `e_a^2 dt_b^q > e_b^2 dt_a^q`
/// (observed order below half the expected one).
fn stalled(q: u32, dt_b: f64, e_b: f64, dt_a: f64, e_a: f64) -> bool {
    let (mut pb, mut pa) = (1.0, 1.0);
    for _ in 0..q {
        pb *= dt_b;
        pa *= dt_a;
    }
    dt_a < dt_b
        && e_b > 0.0
        && e_b.is_finite()
        && e_a.is_finite()
        && e_a * e_a * pb > e_b * e_b * pa
}

#[cfg(test)]
mod tests {
    use spyres_next_num::{BlockTridiagonal, CostCounters, Exact};

    use super::{
        event_inside, stalled, within_stall_limit, Engine, Micro, MicroScratch,
        RowScratch, StageSystem, STALL_RATIO_LIMIT,
    };
    use crate::dial::Fidelity;
    use crate::extras::NoExtras;
    use crate::newton::{NonlinearSystem, ZoneSet};
    use crate::noop::{components, initial_state, NoopRecipe, NZ};
    use crate::products::StepProducts;
    use crate::state::Derived;
    use crate::time::StageCoefficients;
    use crate::Nuclide;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn one_evaluation_serves_residual_and_jacobian_and_a_partial_one_keeps_other_rows(
    ) {
        let c = components::<Exact>(0, Fidelity::Full);
        let layout =
            Engine::<Exact, NoopRecipe, NoExtras>::build_layout(&c).unwrap();
        let nb = layout.block_size();
        let start = initial_state();
        let mut trial = start.clone();
        let mut x = vec![0.0; NZ * nb];
        layout.gather(&start, &mut x).unwrap();
        let history = vec![x.clone()];
        let (mut derived, mut scratch, mut rows) =
            (Derived::default(), MicroScratch::new(), RowScratch::new());
        let species = [Nuclide { a: 1.0, z: 1.0 }];
        let stage = StageCoefficients::backward_euler();
        let scaled = layout
            .clone()
            .with_row_scales(vec![2.0; layout.n_vars()])
            .unwrap();
        let mut low = vec![0.0; NZ * nb];
        let mut sys = StageSystem::<Exact, NoopRecipe, NoExtras> {
            layout: &layout,
            start: &start,
            trial: &mut trial,
            derived: &mut derived,
            micro: Micro {
                eos: &c.eos,
                opacity: &c.opacity,
                neutrino: &c.neutrino,
                species: &species,
            },
            scratch: &mut scratch,
            physics: &c.physics,
            mesh: &c.mesh,
            burn: &c.burn,
            transport: None,
            integrator: &c.integrator,
            stage: &stage,
            history: &history,
            low: &mut low,
            dt: 1.0,
            extras: &NoExtras,
            products: &StepProducts::default(),
            rows: &mut rows,
        };
        let mut work = CostCounters::default();
        let x2: Vec<f64> = x.iter().map(|v| v + 0.5).collect();
        let (mut f_a, mut f_b) = (vec![9.0; NZ * nb], vec![9.0; NZ * nb]);
        let mut jac = BlockTridiagonal::zeros(NZ, nb);
        sys.evaluate(&x2, &ZoneSet::All, &mut f_a, Some(&mut jac), &mut work)
            .unwrap();
        sys.evaluate(&x2, &ZoneSet::All, &mut f_b, None, &mut work)
            .unwrap();
        assert_eq!(f_a, f_b, "the Jacobian pass does not change the residual");
        let diff: Vec<f64> = x2.iter().zip(&x).map(|(a, b)| a - b).collect();
        assert_eq!(f_a, diff);
        // One refresh of three providers over NZ zones per evaluation.
        assert_eq!(work.provider_zones, 2 * 3 * NZ as u64);
        // A partial evaluation of zone 2 rewrites only its rows, refreshes
        // its stencil (zones 1 to 3) and leaves the other zones stale.
        let mut x3 = x2.clone();
        x3[2 * nb] += 1.0;
        let mut f_c = f_a.clone();
        let before = work.provider_zones;
        jac.diag.fill(7.0);
        sys.evaluate(
            &x3,
            &ZoneSet::Range(2..3),
            &mut f_c,
            Some(&mut jac),
            &mut work,
        )
        .unwrap();
        assert_eq!(work.provider_zones - before, 3 * 3);
        for (r, (c3, a)) in f_c.iter().zip(&f_a).enumerate() {
            let expected = if r == 2 * nb { 1.5 } else { *a };
            assert_eq!(*c3, expected, "row {r}");
        }
        let bs = nb * nb;
        let untouched =
            |v: &[f64]| v.iter().all(|e| e.to_bits() == 7.0_f64.to_bits());
        assert!(untouched(&jac.diag[..2 * bs]));
        assert!(untouched(&jac.diag[3 * bs..]));
        assert_eq!(jac.diag[jac.index(2, 0, 0)], 1.0);
        assert_eq!(
            sys.derived.versions.0.iter().filter(|v| **v != 0).count(),
            3
        );
        // Two separated ranges, given out of order: zones 0 and 4 are
        // rewritten as a full evaluation would, their halos 0..2 and 3..5
        // refreshed, and zone 2 and every other row left as they were.
        let mut x4 = x3.clone();
        x4[0] += 2.0;
        x4[4 * nb] += 3.0;
        let mut f_full = vec![0.0; NZ * nb];
        let mut jac_full = BlockTridiagonal::zeros(NZ, nb);
        sys.evaluate(
            &x4,
            &ZoneSet::All,
            &mut f_full,
            Some(&mut jac_full),
            &mut work,
        )
        .unwrap();
        let mut f_d = f_c.clone();
        jac.diag.fill(7.0);
        let before = work.provider_zones;
        sys.evaluate(
            &x4,
            &ZoneSet::Ranges(vec![4..5, 0..1]),
            &mut f_d,
            Some(&mut jac),
            &mut work,
        )
        .unwrap();
        assert_eq!(work.provider_zones - before, 3 * 4);
        for (r, (d, c)) in f_d.iter().zip(&f_c).enumerate() {
            let zone = r / nb;
            let expected = if zone == 0 || zone == 4 {
                f_full[r]
            } else {
                *c
            };
            assert_eq!(d.to_bits(), expected.to_bits(), "row {r}");
        }
        assert!(untouched(&jac.diag[bs..4 * bs]));
        assert_eq!(&jac.diag[..bs], &jac_full.diag[..bs]);
        assert_eq!(&jac.diag[4 * bs..], &jac_full.diag[4 * bs..]);
        assert_eq!(
            sys.derived.versions.0.iter().filter(|v| **v != 0).count(),
            4
        );
        assert_eq!(sys.derived.versions.0[2], 0);
        // The layout's row scales multiply every real residual row and the
        // same rows of the Jacobian blocks; padding keeps identity rows.
        sys.layout = &scaled;
        let mut f_s = vec![9.0; NZ * nb];
        sys.evaluate(&x2, &ZoneSet::All, &mut f_s, Some(&mut jac), &mut work)
            .unwrap();
        let nv = layout.n_vars();
        for (r, (s, a)) in f_s.iter().zip(&f_a).enumerate() {
            let expected = if r % nb < nv { 2.0 * a } else { *a };
            assert_eq!(s.to_bits(), expected.to_bits(), "row {r}");
        }
        for k in 0..NZ {
            for i in 0..nb {
                let expected = if i < nv { 2.0 } else { 1.0 };
                assert_eq!(jac.diag[jac.index(k, i, i)], expected);
            }
        }
    }

    #[test]
    fn a_stalled_ratio_is_accepted_up_to_the_limit_and_never_when_not_finite() {
        assert!(within_stall_limit(3.0));
        assert!(within_stall_limit(STALL_RATIO_LIMIT));
        assert!(!within_stall_limit(
            STALL_RATIO_LIMIT * (1.0 + f64::EPSILON)
        ));
        assert!(!within_stall_limit(f64::NAN));
        assert!(!within_stall_limit(f64::INFINITY));
    }

    #[test]
    fn stall_test_separates_first_order_convergence_from_a_fixed_jump() {
        // Halving the step: first order halves the estimate, a jump keeps
        // it; the threshold is the factor sqrt(1/2) = 0.707.
        assert!(!stalled(1, 2.0, 1.0, 1.0, 0.5));
        assert!(!stalled(1, 2.0, 1.0, 1.0, 0.70));
        assert!(stalled(1, 2.0, 1.0, 1.0, 0.71));
        assert!(stalled(1, 2.0, 1.0, 1.0, 1.0));
        // Second order: halving must cut by 4; the threshold is 1/2.
        assert!(!stalled(2, 2.0, 1.0, 1.0, 0.49));
        assert!(stalled(2, 2.0, 1.0, 1.0, 0.51));
        // No cut, no earlier estimate, or a non-finite estimate: no stall.
        assert!(!stalled(1, 1.0, 1.0, 1.0, 1.0));
        assert!(!stalled(1, 2.0, 0.0, 1.0, 1.0));
        assert!(!stalled(1, 2.0, 1.0, 1.0, f64::INFINITY));
    }

    #[test]
    fn an_event_within_the_landing_tolerance_of_either_end_has_landed() {
        let dt = 1e7;
        assert!(event_inside(0.5, 0.0, dt));
        assert!(!event_inside(1.0 - 1e-12, 0.0, dt));
        assert!(!event_inside(1e-12, 0.0, dt));
        // Far into a run the age's rounding dominates the slack.
        assert!(!event_inside(1.0 - 1e-7, 1e17, 1e3));
        assert!(event_inside(1.0 - 1e-7, 0.0, 1e3));
    }
}
