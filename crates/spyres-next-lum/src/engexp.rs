// SPDX-License-Identifier: GPL-3.0-or-later
//! The luminosity increment run through the engine (`#2224`, experiment
//! `p-lum-2224-v2`).
//!
//! [`LumRecipe`] is the toy recipe with two changes: its structure
//! component carries the luminosity in the form and with the row scaling an
//! arm asks for ([`LumForm`], [`EnergyScale`]), and its Newton solver stops
//! by a [`StopRule`] that also logs every solve's residuals and rounding
//! floors. Everything else (providers, mesh, burn, mixing, integrator,
//! controller) is the toy's.

use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use spyres_next_engine::budget::EstimatorTerm;
use spyres_next_engine::newton::{
    IterationRecord, ModularNewton, ResidualRecord, ReusePolicy, Termination,
    Verdict,
};
use spyres_next_engine::noop::{AlwaysRefresh, NoEvents, NoLimits};
use spyres_next_engine::state::{Layout, State};
use spyres_next_engine::time::{Integrator, PastStep, StageCoefficients};
use spyres_next_engine::{Component, Components, Recipe};
use spyres_next_num::MathPolicy;
use spyres_next_toy::atm::ZeroNeutrino;
use spyres_next_toy::burn::SplitBurn;
use spyres_next_toy::eos::ToyEos;
use spyres_next_toy::linear::BlockThomas;
use spyres_next_toy::mesh::SplitMerge;
use spyres_next_toy::mixing::ConvectiveMixing;
use spyres_next_toy::opacity::ToyOpacity;
use spyres_next_toy::physics::{EnergyScale, LumForm, ToyStructure};
use spyres_next_toy::time::{
    BeVarcontrol, LieSplitting, MesaController, RemainingError, TrustRegion,
};
use spyres_next_toy::ToyConfig;

/// How a solve stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// The engine's correction-based rule ([`RemainingError`]).
    Correction,
    /// MESA's gold2 residual schedule on `max |F|` and `mean |F|`.
    Residual,
    /// The gold2 schedule where a row within twice its computed rounding
    /// floor counts as met (the floor-aware safety net).
    ResidualFloor,
    /// Exactly this many iterations (floor measurement).
    Fixed(u32),
}

/// MESA's gold2 residual tolerances `(max, mean)` at `iteration`
/// (`controls.defaults` at tag `26.4.1`: `gold_tol_max_residual{,2,3}` and
/// `gold_tol_residual_norm{,2,3}`, switching at `gold_iter_for_resid_tol2 =
/// 5` and `..._tol3 = 10`).
#[must_use]
pub const fn gold2(iteration: u32) -> (f64, f64) {
    if iteration < 5 {
        (1e-9, 1e-11)
    } else if iteration < 10 {
        (1e-8, 1e-10)
    } else {
        (1e-5, 1e-8)
    }
}

/// What one solve did.
#[derive(Debug, Clone, Default)]
pub struct SolveRec {
    /// Iterations taken (the last one checked).
    pub iterations: u32,
    /// Whether the rule declared convergence.
    pub converged: bool,
    /// Residual sizes at each iteration's starting iterate.
    pub residuals: Vec<ResidualRecord>,
}

impl SolveRec {
    /// Whether the residual met the gold2 iteration-5-to-9 tolerance at
    /// some iteration of the solve (`floor_aware`: rows within twice their
    /// floor count as met).
    #[must_use]
    pub fn met_gold2_tight(&self, floor_aware: bool) -> bool {
        self.residuals.iter().any(|r| {
            let (m, n) = if floor_aware {
                (r.max_above_floor, r.mean_above_floor)
            } else {
                (r.max, r.mean)
            };
            m <= 1e-8 && n <= 1e-10
        })
    }
}

/// The shared solve log of one run.
pub type SolveLog = Arc<Mutex<Vec<SolveRec>>>;

/// A [`Termination`] that applies a [`Rule`] and logs every solve.
#[derive(Debug, Clone)]
pub struct StopRule {
    /// The rule.
    pub rule: Rule,
    inner: RemainingError,
    log: SolveLog,
}

impl StopRule {
    /// A rule logging into `log`.
    #[must_use]
    pub fn new(rule: Rule, log: SolveLog) -> Self {
        Self {
            rule,
            inner: RemainingError::default(),
            log,
        }
    }
}

impl Termination for StopRule {
    fn check(&mut self, rec: &IterationRecord, tol: f64) -> Verdict {
        let inner = self.inner.check(rec, tol);
        let corr = rec.correction_norm;
        let verdict = match self.rule {
            Rule::Correction => inner,
            Rule::Fixed(n) => {
                if !corr.is_finite() {
                    Verdict::Diverged
                } else if rec.iteration >= n {
                    Verdict::Converged
                } else {
                    Verdict::Continue
                }
            }
            Rule::Residual | Rule::ResidualFloor => {
                // Growth of a correction already below tolerance is
                // rounding noise of a stalled solve, not divergence.
                let q = rec.contraction.unwrap_or(1.0);
                let growing = rec.iteration >= 3 && q > 2.0 && corr > tol;
                if !corr.is_finite() || growing {
                    Verdict::Diverged
                } else {
                    let r = rec.residual.unwrap_or(ResidualRecord {
                        max: f64::INFINITY,
                        mean: f64::INFINITY,
                        max_zone: 0,
                        floor_at_max: 0.0,
                        max_above_floor: f64::INFINITY,
                        mean_above_floor: f64::INFINITY,
                        max_floor: 0.0,
                    });
                    let (m, n) = if self.rule == Rule::ResidualFloor {
                        (r.max_above_floor, r.mean_above_floor)
                    } else {
                        (r.max, r.mean)
                    };
                    let (mt, nt) = gold2(rec.iteration);
                    if m <= mt && n <= nt {
                        Verdict::Converged
                    } else {
                        Verdict::Continue
                    }
                }
            }
        };
        if let Ok(mut log) = self.log.lock() {
            if rec.iteration == 1 || log.is_empty() {
                log.push(SolveRec::default());
            }
            if let Some(s) = log.last_mut() {
                s.iterations = rec.iteration;
                s.converged = verdict == Verdict::Converged;
                if let Some(r) = rec.residual {
                    s.residuals.push(r);
                }
            }
        }
        verdict
    }

    fn remaining_error(&self) -> f64 {
        self.inner.remaining_error()
    }

    fn wants_residual(&self) -> bool {
        true
    }
}

/// The Newton solver of [`LumRecipe`] with reuse policy `U`.
pub type LumNewton<U = AlwaysRefresh> =
    ModularNewton<BlockThomas, StopRule, U, TrustRegion>;

/// The toy recipe with an arm's luminosity form, row scaling and stopping
/// rule, over integrator `I` and Newton reuse policy `U`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LumRecipe<I = BeVarcontrol, U = AlwaysRefresh>(PhantomData<(I, U)>);

impl<P: MathPolicy, I: Integrator, U: ReusePolicy> Recipe<P>
    for LumRecipe<I, U>
{
    const NAME: &'static str = "toy-lum-2224";
    type Eos = ToyEos;
    type Opacity = ToyOpacity;
    type Neutrino = ZeroNeutrino;
    type Physics = ToyStructure;
    type Mesh = SplitMerge;
    type Integrator = I;
    type Controller = MesaController;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = BlockThomas;
    type Newton = LumNewton<U>;
    type Splitting = LieSplitting;
    type Burn = SplitBurn;
    type Transport = ConvectiveMixing;
}

/// One arm of the experiment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmSpec {
    /// Ledger name.
    pub name: &'static str,
    /// Luminosity form.
    pub form: LumForm,
    /// Row scaling.
    pub scale: EnergyScale,
    /// Stopping rule.
    pub rule: Rule,
    /// Newton tolerance override (the toy's `newton_target`).
    pub newton_target: Option<f64>,
}

/// The registered arms.
pub const ARMS: [ArmSpec; 10] = {
    use EnergyScale::{Mesa, Unit};
    use LumForm::{Face, Increment};
    const fn a(
        name: &'static str,
        form: LumForm,
        scale: EnergyScale,
        rule: Rule,
        newton_target: Option<f64>,
    ) -> ArmSpec {
        ArmSpec {
            name,
            form,
            scale,
            rule,
            newton_target,
        }
    }
    [
        a("stock", Face, Unit, Rule::Correction, None),
        a("face-corr", Face, Mesa, Rule::Correction, None),
        a("incr-corr", Increment, Mesa, Rule::Correction, None),
        a("face-resid", Face, Mesa, Rule::Residual, None),
        a("incr-resid", Increment, Mesa, Rule::Residual, None),
        a("face-resid-floor", Face, Mesa, Rule::ResidualFloor, None),
        a(
            "incr-resid-floor",
            Increment,
            Mesa,
            Rule::ResidualFloor,
            None,
        ),
        a("ref-tight", Increment, Mesa, Rule::Correction, Some(1e-11)),
        a("face-fixed8", Face, Mesa, Rule::Fixed(8), None),
        a("incr-fixed8", Increment, Mesa, Rule::Fixed(8), None),
    ]
};

/// The arm named `name`.
///
/// # Errors
///
/// Returns a message when no arm has that name.
pub fn arm(name: &str) -> Result<ArmSpec, String> {
    ARMS.iter()
        .find(|a| a.name == name)
        .copied()
        .ok_or_else(|| format!("unknown arm `{name}`"))
}

/// The configuration of `arm` from the toy baseline `cfg`.
#[must_use]
pub fn arm_config(cfg: &ToyConfig, arm: &ArmSpec) -> ToyConfig {
    let mut c = cfg.clone();
    if let Some(t) = arm.newton_target {
        c.newton_target = t;
    }
    c
}

/// The components of `arm` with integrator `integrator`, logging solves
/// into `log`.
#[must_use]
pub fn components<P: MathPolicy, I: Integrator>(
    cfg: &ToyConfig,
    arm: &ArmSpec,
    integrator: I,
    log: SolveLog,
) -> Components<P, LumRecipe<I>> {
    components_with(cfg, arm, integrator, AlwaysRefresh, log)
}

/// [`components`] with Newton reuse policy `reuse`.
#[must_use]
pub fn components_with<P: MathPolicy, I: Integrator, U: ReusePolicy>(
    cfg: &ToyConfig,
    arm: &ArmSpec,
    integrator: I,
    reuse: U,
    log: SolveLog,
) -> Components<P, LumRecipe<I, U>> {
    Components {
        eos: ToyEos,
        opacity: ToyOpacity,
        neutrino: ZeroNeutrino,
        physics: ToyStructure::new(cfg.conv).with_lum(arm.form, arm.scale),
        mesh: SplitMerge::new(cfg.mesh, cfg.conv),
        integrator,
        controller: MesaController::default(),
        limits: NoLimits,
        events: NoEvents,
        linear: BlockThomas,
        newton: ModularNewton::new(
            StopRule::new(arm.rule, log),
            reuse,
            TrustRegion::default(),
            cfg.max_newton_iterations,
        ),
        splitting: LieSplitting::default(),
        burn: SplitBurn::new(false, cfg.x_floor),
        transport: ConvectiveMixing::new(cfg.conv),
    }
}

/// An integrator that runs `I`'s single stage `n` times over the whole
/// step, each stage starting from the last one's result (a test of the
/// per-stage lifecycle of eliminated unknowns; the toy's rows ignore the
/// stage coefficients, so later stages re-solve the converged system).
#[derive(Debug, Clone, Copy)]
pub struct Repeated<I> {
    /// The wrapped integrator.
    pub inner: I,
    /// Stages per step.
    pub n: usize,
}

impl<I: Component> Component for Repeated<I> {
    fn name(&self) -> &'static str {
        "repeated-stage"
    }

    fn error_sources(
        &self,
    ) -> &'static [spyres_next_engine::budget::ErrorSource] {
        self.inner.error_sources()
    }
}

impl<I: Integrator> Integrator for Repeated<I> {
    fn n_stages(&self) -> usize {
        self.n
    }

    fn stage(&self, _i: usize) -> StageCoefficients {
        self.inner.stage(0)
    }

    fn order(&self) -> u32 {
        self.inner.order()
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        self.inner.weights(layout, x, w);
    }

    fn estimate(
        &self,
        history: &[Vec<f64>],
        weights: &[f64],
        dt: f64,
    ) -> EstimatorTerm {
        // The inner estimate over the first stage only.
        self.inner
            .estimate(&history[..2.min(history.len())], weights, dt)
    }

    fn predictor_depth(&self) -> usize {
        self.inner.predictor_depth()
    }

    fn predict(&self, past: &[PastStep], dt: f64, x: &mut [f64]) {
        self.inner.predict(past, dt, x);
    }
}

/// Largest differences between two states on the same mesh: `ln rho`,
/// `ln T`, `ln r` (absolute) and `L` relative to the largest `|L|` of `a`;
/// `None` when the meshes differ.
#[must_use]
pub fn state_diff(a: &State, b: &State) -> Option<[f64; 4]> {
    if a.n_zones() != b.n_zones() {
        return None;
    }
    let md = |u: &[f64], v: &[f64]| {
        u.iter()
            .zip(v)
            .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()))
    };
    let lmax = a
        .lum
        .iter()
        .fold(0.0_f64, |m, l| m.max(l.abs()))
        .max(1e-300);
    Some([
        md(&a.ln_rho, &b.ln_rho),
        md(&a.ln_t, &b.ln_t),
        md(&a.ln_r, &b.ln_r),
        md(&a.lum, &b.lum) / lmax,
    ])
}

/// One evolution of an arm.
#[derive(Debug, Clone)]
pub struct EvolveOut {
    /// Accepted steps.
    pub steps: u64,
    /// The engine's cost counters (tries, iterations, ...).
    pub work: spyres_next_num::CostCounters,
    /// Wall time of the evolution (s), excluding the starting model.
    pub wall_s: f64,
    /// Every solve, in order.
    pub solves: Vec<SolveRec>,
    /// History rows, from the start.
    pub history: Vec<spyres_next_toy::run::HistoryRow>,
    /// States kept every `keep_every` accepted steps (with the step's dt
    /// in `State::dt` as the next step).
    pub kept: Vec<State>,
    /// Failure message, when the run stopped early.
    pub error: Option<String>,
}

/// Evolves `start` with `arm` until the central hydrogen falls to
/// [`spyres_next_toy::run::XC_TAMS`] (the end of the main sequence),
/// keeping every `keep_every`-th state (0 keeps none).
#[must_use]
pub fn evolve_arm<P: MathPolicy>(
    cfg: &ToyConfig,
    arm: &ArmSpec,
    start: &State,
    keep_every: u64,
) -> EvolveOut {
    use spyres_next_engine::{Engine, StepOutcome};
    use spyres_next_toy::run::{HistoryRow, XC_TAMS};
    let cfg = arm_config(cfg, arm);
    let log: SolveLog = Arc::default();
    let mut out = EvolveOut {
        steps: 0,
        work: spyres_next_num::CostCounters::default(),
        wall_s: 0.0,
        solves: Vec::new(),
        history: Vec::new(),
        kept: Vec::new(),
        error: None,
    };
    let t0 = std::time::Instant::now();
    let result = (|| -> Result<(), String> {
        let settings = cfg.engine_settings().map_err(|e| e.to_string())?;
        let mut engine = Engine::new(
            components::<P, _>(&cfg, arm, BeVarcontrol, Arc::clone(&log)),
            spyres_next_engine::extras::NoExtras,
            start.clone(),
            settings,
        )
        .map_err(|e| e.to_string())?;
        out.history.push(
            HistoryRow::of::<P>(start, start.dt, cfg.conv)
                .map_err(|e| e.to_string())?,
        );
        loop {
            let dt = match engine.step().map_err(|e| e.to_string())? {
                StepOutcome::Accepted { dt, .. } => dt,
                StepOutcome::Terminated { reason } => {
                    return Err(format!("terminated: {reason}"))
                }
            };
            out.work = *engine.work();
            let s = engine.state();
            out.steps += 1;
            let row = HistoryRow::of::<P>(s, dt, cfg.conv)
                .map_err(|e| e.to_string())?;
            out.history.push(row);
            if keep_every > 0 && out.steps.is_multiple_of(keep_every) {
                out.kept.push(s.clone());
            }
            if row.center_h1 <= XC_TAMS {
                return Ok(());
            }
            if s.model_number >= cfg.max_steps {
                return Err(format!("step limit at age {}", row.star_age));
            }
        }
    })();
    out.wall_s = t0.elapsed().as_secs_f64();
    out.error = result.err();
    out.solves = log.lock().map_or_else(|_| Vec::new(), |v| v.clone());
    out
}

/// One engine step of `arm` from `state` (at `state.dt`): the new state,
/// the accepted step (s), the tries and the solves.
///
/// # Errors
///
/// Returns a message when the engine fails.
pub fn one_step<P: MathPolicy>(
    cfg: &ToyConfig,
    arm: &ArmSpec,
    state: &State,
) -> Result<(State, f64, u64, Vec<SolveRec>), String> {
    use spyres_next_engine::{Engine, StepOutcome};
    let cfg = arm_config(cfg, arm);
    let log: SolveLog = Arc::default();
    let mut engine = Engine::new(
        components::<P, _>(&cfg, arm, BeVarcontrol, Arc::clone(&log)),
        spyres_next_engine::extras::NoExtras,
        state.clone(),
        cfg.engine_settings().map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let dt = match engine.step().map_err(|e| e.to_string())? {
        StepOutcome::Accepted { dt, .. } => dt,
        StepOutcome::Terminated { reason } => {
            return Err(format!("terminated: {reason}"))
        }
    };
    let tries = engine.work().tries;
    let solves = log.lock().map_or_else(|_| Vec::new(), |v| v.clone());
    Ok((engine.state().clone(), dt, tries, solves))
}

/// Linear interpolation of history column `f` at central hydrogen `xc`
/// (rows in order of decreasing `center_h1`); `None` outside the range.
#[must_use]
pub fn at_xc(
    rows: &[spyres_next_toy::run::HistoryRow],
    xc: f64,
    f: impl Fn(&spyres_next_toy::run::HistoryRow) -> f64,
) -> Option<f64> {
    rows.windows(2).find_map(|w| {
        let (a, b) = (w[0].center_h1, w[1].center_h1);
        (a >= xc && b <= xc && a > b).then(|| {
            let t = (a - xc) / (a - b);
            f(&w[0]) + t * (f(&w[1]) - f(&w[0]))
        })
    })
}

/// The toy structure rows at one state, assembled outside the engine with
/// the engine's own contributor (for the condensation tests).
#[derive(Debug)]
pub struct Assembled {
    /// The structure component, prepared for the step.
    pub physics: ToyStructure,
    /// The layout (block size 4).
    pub layout: Layout,
    /// The start state.
    pub start: State,
    /// Step (s).
    pub dt: f64,
}

impl Assembled {
    /// Prepares `ToyStructure` with `form` and `scale` for a step of `dt`
    /// from `start`.
    ///
    /// # Errors
    ///
    /// Returns a message when a provider or the preparation fails.
    pub fn new(
        cfg: &ToyConfig,
        start: &State,
        dt: f64,
        form: LumForm,
        scale: EnergyScale,
    ) -> Result<Self, String> {
        use spyres_next_engine::assembly::RowContributor;
        use spyres_next_engine::physics::Physics;
        use spyres_next_engine::products::StepProducts;
        use spyres_next_engine::state::{Derived, LayoutBuilder};
        use spyres_next_num::{CostCounters, Exact};
        let mut work = CostCounters::default();
        let mut physics = ToyStructure::new(cfg.conv).with_lum(form, scale);
        let mut d0 = Derived::default();
        crate::toyexp::refresh(start, &mut d0, &mut work)?;
        Physics::<Exact>::prepare(&mut physics, start, &d0, &mut work)
            .map_err(|e| e.to_string())?;
        RowContributor::<Exact>::prepare_structure(
            &mut physics,
            start,
            start,
            &StepProducts::default(),
            dt,
            &mut work,
        )
        .map_err(|e| e.to_string())?;
        let mut lb = LayoutBuilder::default();
        RowContributor::<Exact>::declare(&physics, &mut lb)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            physics,
            layout: lb.build(|n| n),
            start: start.clone(),
            dt,
        })
    }

    /// Residual `f` and Jacobian `jac` at iterate `x` with eliminated
    /// unknowns `y` (empty for the face form).
    ///
    /// # Errors
    ///
    /// Returns a message when a provider or a row fails.
    pub fn eval(
        &self,
        x: &[f64],
        y: &[f64],
        f: &mut [f64],
        jac: &mut spyres_next_num::BlockTridiagonal,
    ) -> Result<(), String> {
        use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
        use spyres_next_engine::extras::NoExtras;
        use spyres_next_engine::products::StepProducts;
        use spyres_next_engine::state::Derived;
        use spyres_next_num::{CostCounters, Exact};
        use spyres_next_toy::physics::StructureScratch;
        let mut work = CostCounters::default();
        let mut trial = self.start.clone();
        self.layout
            .scatter(x, &mut trial)
            .map_err(|e| e.to_string())?;
        let mut derived = Derived::default();
        crate::toyexp::refresh(&trial, &mut derived, &mut work)?;
        let stage = StageCoefficients::backward_euler();
        let history = vec![x.to_vec()];
        let products = StepProducts::default();
        let nz = trial.n_zones();
        let ctx = AssemblyCtx {
            layout: &self.layout,
            start: &self.start,
            trial: &trial,
            derived: &derived,
            stage: &stage,
            history: &history,
            dt: self.dt,
            extras: &NoExtras,
            products: &products,
            zones: 0..nz,
            eliminated: y,
        };
        let mut scratch = StructureScratch::default();
        let p = &self.physics;
        RowContributor::<Exact>::prepare_iterate(
            p,
            &ctx,
            &mut scratch,
            &mut work,
        )
        .map_err(|e| e.to_string())?;
        f.fill(0.0);
        RowContributor::<Exact>::residual(
            p,
            &ctx,
            x,
            f,
            &mut scratch,
            &mut work,
        )
        .map_err(|e| e.to_string())?;
        jac.clear_zones(0..nz);
        RowContributor::<Exact>::jacobian(
            p,
            &ctx,
            x,
            jac,
            &mut scratch,
            &mut work,
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }
}
