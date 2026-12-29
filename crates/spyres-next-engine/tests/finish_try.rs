// SPDX-License-Identifier: GPL-3.0-or-later
//! The end-of-try hook of the structure physics ([`Physics::finish_try`],
//! `#2225`): called once per try after the last pass, on the solved trial,
//! with the trial's fields holding the start state's values; a rejected
//! try leaves no trace; only fields the physics owns can be written; and
//! nothing the try is judged by reads what it writes.
//!
//! The probe physics heats every zone by `RATE * dt` in `ln T` (one exact
//! Newton iteration) and, in its hook, writes the field `probe` = the
//! start state's `probe` (0 where absent) plus the trial's change of
//! `ln T`, so the field records the final structure and the step and
//! accumulates over accepted steps.

use std::cell::RefCell;
use std::rc::Rc;

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::budget::{ErrorSource, EstimatorTerm};
use spyres_next_engine::dial::{Fidelity, SpeedPreset};
use spyres_next_engine::error::{
    ConfigError, EngineError, MicroError, SolveError,
};
use spyres_next_engine::extras::{Extras, NoExtras};
use spyres_next_engine::micro::{Cached, EosOut, KapOut, NeuOut};
use spyres_next_engine::newton::ModularNewton;
use spyres_next_engine::noop::{
    initial_state, settings, shares, AlwaysRefresh, BackwardEuler,
    DiagonalSolver, FixedMesh, FullStep, KeepStep, NoBurn, NoEvents, NoLimits,
    NoTransport, Noop, NoopNewton, OneIteration, DT, NZ,
};
use spyres_next_engine::physics::{declare_hydrostatic, OwnedFields, Physics};
use spyres_next_engine::split::{SplitOp, SplitStage, Splitting};
use spyres_next_engine::state::{Derived, LayoutBuilder, RemapPolicy, State};
use spyres_next_engine::{Component, Components, Engine, Recipe, StepOutcome};
use spyres_next_num::{BlockTridiagonal, CostCounters, Exact};

/// Heating rate of the probe physics (`ln T` per second).
const RATE: f64 = 1e-9;

/// What the probe's hook saw, per call.
#[derive(Debug, Default)]
struct Seen {
    /// Per call: the step, and whether the trial's `probe` equalled the
    /// start state's (both absent counts as equal).
    calls: Vec<(f64, bool)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Write {
    /// Writes nothing (the default hook's behaviour, for comparison).
    Nothing,
    /// Writes `probe`.
    Probe,
    /// Writes `probe`, then a field another component owns.
    Foreign,
    /// On its first call writes a wrong `probe` and fails recoverably
    /// (as a TDC failure at a face does); then as `Probe`.
    FailFirst,
}

#[derive(Debug)]
struct ProbePhysics {
    write: Write,
    seen: Rc<RefCell<Seen>>,
}

impl Component for ProbePhysics {
    fn name(&self) -> &'static str {
        "probe-physics"
    }
}

impl RowContributor<Exact> for ProbePhysics {
    type Scratch = ();

    fn declare(&self, layout: &mut LayoutBuilder) -> Result<(), ConfigError> {
        declare_hydrostatic(layout)
    }

    fn residual<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        x: &[f64],
        f: &mut [f64],
        (): &mut (),
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let (nv, nb) = (ctx.layout.n_vars(), ctx.layout.block_size());
        for k in ctx.zones.clone() {
            for i in 0..nv {
                let r = k * nb + i;
                // Unknown 1 is ln T (declare_hydrostatic's order).
                let heat = if i == 1 { RATE * ctx.dt } else { 0.0 };
                f[r] += x[r] - ctx.history[0][r] - heat;
            }
        }
        Ok(())
    }

    fn jacobian<E: Extras>(
        &self,
        ctx: &AssemblyCtx<'_, E>,
        _x: &[f64],
        jac: &mut BlockTridiagonal,
        (): &mut (),
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        for k in ctx.zones.clone() {
            for i in 0..ctx.layout.n_vars() {
                let idx = jac.index(k, i, i);
                jac.diag[idx] += 1.0;
            }
        }
        Ok(())
    }
}

impl Physics<Exact> for ProbePhysics {
    fn prepare(
        &mut self,
        _: &State,
        _: &Derived,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn finish_try(
        &mut self,
        start: &State,
        trial: &State,
        _derived: &Derived,
        dt: f64,
        fields: &mut OwnedFields<'_>,
    ) -> Result<(), EngineError> {
        let old = start.field("probe").map(|f| f.values.clone());
        let now = fields.get("probe").map(|f| f.values.clone());
        let same = match (&old, &now) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            _ => false,
        };
        self.seen.borrow_mut().calls.push((dt, same));
        assert!(trial.fields.is_empty(), "the trial's fields are lent out");
        if self.write == Write::Nothing {
            return Ok(());
        }
        if self.write == Write::FailFirst && self.seen.borrow().calls.len() == 1
        {
            fields.set("probe", RemapPolicy::Lagged, vec![1e9; NZ])?;
            return Err(EngineError::Solve(SolveError::Micro(
                MicroError::OutOfDomain {
                    provider: "probe",
                    zone: 0,
                },
            )));
        }
        let base = old.unwrap_or_else(|| vec![0.0; NZ]);
        let v = (0..NZ)
            .map(|k| base[k] + (trial.ln_t[k] - start.ln_t[k]))
            .collect();
        fields.set("probe", RemapPolicy::Lagged, v)?;
        if self.write == Write::Foreign {
            fields.set("capture-field", RemapPolicy::Lagged, vec![0.0; NZ])?;
        }
        Ok(())
    }
}

/// A fixed stage sequence: one structure pass, or two (a corrector pass).
#[derive(Debug)]
struct Passes(Vec<SplitStage>);

impl Component for Passes {
    fn name(&self) -> &'static str {
        "passes"
    }
}

impl Splitting for Passes {
    fn stages(&self) -> &[SplitStage] {
        &self.0
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Split)
    }
}

#[derive(Debug)]
struct ProbeRecipe;

impl Recipe<Exact> for ProbeRecipe {
    const NAME: &'static str = "probe";
    type Eos = Cached<Noop<EosOut>>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = ProbePhysics;
    type Mesh = FixedMesh;
    type Integrator = BackwardEuler;
    type Controller = KeepStep;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = DiagonalSolver;
    type Newton = NoopNewton;
    type Splitting = Passes;
    type Burn = NoBurn;
    type Transport = NoTransport;
}

type ProbeEngine = Engine<Exact, ProbeRecipe, NoExtras>;

/// An engine of the probe physics writing `write`, with `passes`
/// structure passes per try, rejecting the first `rejections` tries, from
/// [`initial_state`] with first step `dt`.
fn engine(
    write: Write,
    passes: usize,
    rejections: u32,
    dt: f64,
) -> (ProbeEngine, Rc<RefCell<Seen>>) {
    let seen = Rc::new(RefCell::new(Seen::default()));
    let c = Components {
        eos: Cached::default(),
        opacity: Noop::default(),
        neutrino: Noop::default(),
        physics: ProbePhysics {
            write,
            seen: Rc::clone(&seen),
        },
        mesh: FixedMesh,
        integrator: BackwardEuler,
        controller: KeepStep::new(rejections),
        limits: NoLimits,
        events: NoEvents,
        linear: DiagonalSolver,
        newton: ModularNewton::new(OneIteration, AlwaysRefresh, FullStep, 10),
        splitting: Passes(vec![
            SplitStage {
                op: SplitOp::Structure,
                fraction: 1.0,
            };
            passes
        ]),
        burn: NoBurn::default(),
        transport: NoTransport::new(Fidelity::Full),
    };
    let mut start = initial_state();
    start.dt = dt;
    let e =
        Engine::new(c, NoExtras, start, settings(SpeedPreset::Full, shares()))
            .expect("the probe recipe builds");
    (e, seen)
}

fn accepted(out: StepOutcome) -> (f64, f64, String) {
    match out {
        StepOutcome::Accepted {
            dt,
            next_dt,
            assessment,
        } => (dt, next_dt, format!("{assessment:?}")),
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

fn probe(e: &ProbeEngine) -> Vec<u64> {
    e.state()
        .field("probe")
        .expect("probe field")
        .values
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn bits(s: &State) -> String {
    let b = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    format!(
        "{:?} {:?} {:?} {:?} {:?} {:x} {:x} {}",
        b(&s.ln_rho),
        b(&s.ln_t),
        b(&s.ln_r),
        b(&s.lum),
        s.fields
            .iter()
            .map(|f| (f.name, f.owner, f.policy, b(&f.values)))
            .collect::<Vec<_>>(),
        s.dt.to_bits(),
        s.age.to_bits(),
        s.model_number
    )
}

#[test]
fn the_hook_runs_once_per_try_after_the_last_pass_and_writes_the_final_structure(
) {
    for passes in [1, 2] {
        let (mut e, seen) = engine(Write::Probe, passes, 0, DT);
        let mut sum = [0.0; NZ];
        for step in 1..=3 {
            let start_t = e.state().ln_t.clone();
            let (dt, _, _) = accepted(e.step().expect("step"));
            for (k, s) in sum.iter_mut().enumerate() {
                *s += e.state().ln_t[k] - start_t[k];
            }
            assert_eq!(seen.borrow().calls.len(), step, "{passes} passes");
            assert_eq!(seen.borrow().calls[step - 1].0, dt);
        }
        // Not vacuous: each try ran `passes` structure solves.
        assert_eq!(e.work().iterations, 3 * passes as u64);
        let want: Vec<u64> = sum.iter().map(|v| v.to_bits()).collect();
        assert_eq!(probe(&e), want, "{passes} passes");
        assert!(seen.borrow().calls.iter().all(|c| c.1));
    }
}

#[test]
fn a_rejected_try_then_its_retry_equal_a_fresh_try_at_the_shorter_step() {
    // The controller rejects the first try; the retry runs at half the
    // step from the start state. A fresh engine started at that step must
    // give the same bits, field included: the rejected try's write left no
    // trace, and the retry's trial held the start state's field.
    for passes in [1, 2] {
        let (mut a, seen_a) = engine(Write::Probe, passes, 1, DT);
        let (mut b, seen_b) = engine(Write::Probe, passes, 0, 0.5 * DT);
        // A first accepted step builds a field, so the retry has a start
        // field to keep.
        let (mut a2, _) = engine(Write::Probe, passes, 0, DT);
        let _ = accepted(a2.step().expect("step"));
        let (da, _, ra) = accepted(a.step().expect("step"));
        let (db, _, rb) = accepted(b.step().expect("step"));
        assert_eq!((da, ra), (db, rb));
        assert_eq!(bits(a.state()), bits(b.state()), "{passes} passes");
        assert_eq!(seen_a.borrow().calls.len(), 2, "two tries");
        assert!(seen_a.borrow().calls.iter().all(|c| c.1));
        assert!(seen_b.borrow().calls.iter().all(|c| c.1));
        // From a state that has the field, the same holds on the next
        // step: reject, retry, compare with a fresh copy at half the step.
        let start = a2.state().clone();
        let mut fresh = start.clone();
        fresh.dt = 0.5 * start.dt;
        let mk = |s: State, rej: u32| {
            let (mut e, seen) = engine(Write::Probe, passes, rej, s.dt);
            let mut snap = e.snapshot();
            snap.state = s;
            e.restore(&snap).expect("restore");
            (e, seen)
        };
        let (mut c, seen_c) = mk(start, 1);
        let (mut d, _) = mk(fresh, 0);
        let (dc, _, rc) = accepted(c.step().expect("step"));
        let (dd, _, rd) = accepted(d.step().expect("step"));
        assert_eq!((dc, rc), (dd, rd));
        assert_eq!(bits(c.state()), bits(d.state()), "{passes} passes");
        let calls = &seen_c.borrow().calls;
        assert_eq!(calls.len(), 2, "two tries");
        assert!(calls.iter().all(|c| c.1), "a try saw another try's field");
    }
}

#[test]
fn a_recoverable_failure_of_the_hook_retries_from_the_start_and_equals_a_fresh_try(
) {
    // The hook writes a wrong field and fails recoverably on the first
    // try; the engine retries at a shorter step from the start state. A
    // fresh engine started at the retry's step must give the same bits,
    // field included, from a state without and with the field.
    for passes in [1, 2] {
        let (mut failing, seen_a) = engine(Write::FailFirst, passes, 0, DT);
        let _ = accepted(failing.step().expect("step"));
        let calls = seen_a.borrow().calls.clone();
        assert_eq!(calls.len(), 2, "the failed try and its retry");
        assert!(calls[1].0 < calls[0].0, "the retry is shorter");
        assert!(calls.iter().all(|c| c.1), "a try saw another try's field");
        let (mut fresh_engine, _) = engine(Write::Probe, passes, 0, calls[1].0);
        let _ = accepted(fresh_engine.step().expect("step"));
        assert_eq!(
            bits(failing.state()),
            bits(fresh_engine.state()),
            "{passes} passes"
        );
        // From a state that has the field (one accepted step).
        let (mut warm, _) = engine(Write::Probe, passes, 0, DT);
        let _ = accepted(warm.step().expect("step"));
        let start = warm.state().clone();
        let mk = |s: State, write: Write| {
            let (mut e, seen) = engine(write, passes, 0, s.dt);
            let mut snap = e.snapshot();
            snap.state = s;
            e.restore(&snap).expect("restore");
            (e, seen)
        };
        let (mut failing2, seen_c) = mk(start.clone(), Write::FailFirst);
        let _ = accepted(failing2.step().expect("step"));
        let calls = seen_c.borrow().calls.clone();
        assert_eq!(calls.len(), 2, "the failed try and its retry");
        assert!(calls.iter().all(|c| c.1), "a try saw another try's field");
        let mut fresh = start;
        fresh.dt = calls[1].0;
        let (mut fresh2, _) = mk(fresh, Write::Probe);
        let _ = accepted(fresh2.step().expect("step"));
        assert_eq!(
            bits(failing2.state()),
            bits(fresh2.state()),
            "{passes} passes"
        );
    }
}

#[test]
fn nothing_the_try_is_judged_by_reads_what_the_hook_writes() {
    // The same run with and without the hook's write: identical steps,
    // next steps, assessments and unknowns; only the field differs.
    let (mut w, _) = engine(Write::Probe, 2, 1, DT);
    let (mut n, _) = engine(Write::Nothing, 2, 1, DT);
    for _ in 0..4 {
        assert_eq!(
            accepted(w.step().expect("step")),
            accepted(n.step().expect("step"))
        );
    }
    let mut s = w.state().clone();
    assert_eq!(s.fields.len(), 1);
    s.fields.clear();
    assert_eq!(bits(&s), bits(n.state()));
    assert_eq!(n.state().fields.len(), 0);
}

#[test]
fn a_hook_writing_a_field_it_does_not_own_stops_the_run() {
    // The trial reaches the hook shared, so an unknown, the composition or
    // dt cannot be written at all (a compile error); a field is writable
    // only by its owner. Here the start state holds a field owned by
    // another component, and the hook tries to overwrite it.
    let (mut e, _) = engine(Write::Foreign, 1, 0, DT);
    let mut snap = e.snapshot();
    snap.state
        .fields
        .push(spyres_next_engine::state::ZoneField {
            name: "capture-field",
            owner: "capture",
            policy: RemapPolicy::Lagged,
            values: vec![1.0; NZ],
        });
    e.restore(&snap).expect("restore");
    match e.step() {
        Err(EngineError::Component { component, message }) => {
            assert_eq!(component, "probe-physics");
            assert!(message.contains("belongs to capture"), "{message}");
        }
        other => panic!("expected a loud failure, got {other:?}"),
    }
}

#[test]
fn owned_fields_refuse_a_wrong_length_or_policy() {
    let mut f = Vec::new();
    let mut o = OwnedFields::new("me", 3, &mut f);
    assert!(o.set("a", RemapPolicy::Lagged, vec![0.0; 2]).is_err());
    o.set("a", RemapPolicy::Lagged, vec![1.0; 3])
        .expect("new field");
    assert!(o.set("a", RemapPolicy::Intensive, vec![1.0; 3]).is_err());
    o.set("a", RemapPolicy::Lagged, vec![2.0; 3])
        .expect("own field");
    assert_eq!(o.get("a").map(|z| z.values.clone()), Some(vec![2.0; 3]));
    assert_eq!(f.len(), 1);
    assert_eq!(f[0].owner, "me");
}

/// A transport that asks for the second structure stage of each try to be
/// skipped, and with `first` the first one as well (two stages a try).
#[derive(Debug)]
struct Skip {
    first: bool,
    calls: u32,
}

impl Component for Skip {
    fn name(&self) -> &'static str {
        "skip"
    }
}

impl RowContributor<Exact> for Skip {
    type Scratch = ();
}

impl spyres_next_engine::transport::Transport<Exact> for Skip {
    fn mode(&self) -> spyres_next_engine::transport::TransportMode {
        spyres_next_engine::transport::TransportMode::Split(
            spyres_next_engine::transport::Corrector::None,
        )
    }

    fn split_step(
        &mut self,
        _: &mut State,
        _: &Derived,
        _: &spyres_next_engine::products::StepProducts,
        _: f64,
        _: &mut CostCounters,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Lag)
    }

    fn skip_structure(&mut self) -> bool {
        self.calls += 1;
        self.calls % 2 == 0 || self.first
    }
}

#[derive(Debug)]
struct SkipRecipe;

impl Recipe<Exact> for SkipRecipe {
    const NAME: &'static str = "skip";
    type Eos = Cached<Noop<EosOut>>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = ProbePhysics;
    type Mesh = FixedMesh;
    type Integrator = BackwardEuler;
    type Controller = KeepStep;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = DiagonalSolver;
    type Newton = NoopNewton;
    type Splitting = Passes;
    type Burn = NoBurn;
    type Transport = Skip;
}

/// `#2226`: a try whose first structure solve is skipped would be accepted
/// without one; the engine refuses it, and still lets a later one be
/// skipped.
#[test]
fn a_try_that_skips_its_first_structure_solve_is_refused() {
    let stage = |op| SplitStage { op, fraction: 1.0 };
    let run = |first: bool| {
        let c = Components {
            eos: Cached::default(),
            opacity: Noop::default(),
            neutrino: Noop::default(),
            physics: ProbePhysics {
                write: Write::Nothing,
                seen: Rc::new(RefCell::new(Seen::default())),
            },
            mesh: FixedMesh,
            integrator: BackwardEuler,
            controller: KeepStep::new(0),
            limits: NoLimits,
            events: NoEvents,
            linear: DiagonalSolver,
            newton: ModularNewton::new(
                OneIteration,
                AlwaysRefresh,
                FullStep,
                10,
            ),
            splitting: Passes(vec![
                stage(SplitOp::Transport),
                stage(SplitOp::Structure),
                stage(SplitOp::Transport),
                stage(SplitOp::Structure),
            ]),
            burn: NoBurn::default(),
            transport: Skip { first, calls: 0 },
        };
        let mut start = initial_state();
        start.dt = DT;
        let mut e: Engine<Exact, SkipRecipe, NoExtras> = Engine::new(
            c,
            NoExtras,
            start,
            settings(SpeedPreset::Full, shares()),
        )
        .expect("the skip recipe builds");
        e.step().map(|_| e.work().iterations)
    };
    // A skipped later solve: one structure solve of one iteration.
    assert_eq!(run(false).expect("a later solve may be skipped"), 1);
    let err = run(true).expect_err("the first structure solve was skipped");
    assert!(format!("{err}").contains("first structure"), "{err}");
}

#[derive(Debug)]
struct EarlyStopOnceNewton {
    inner: NoopNewton,
    ctx_later: bool,
    stopped_early: bool,
    solves: Rc<RefCell<Vec<bool>>>,
}

impl Component for EarlyStopOnceNewton {
    fn name(&self) -> &'static str {
        "early-stop-once"
    }
}

impl spyres_next_engine::newton::Newton<DiagonalSolver>
    for EarlyStopOnceNewton
{
    fn solve<S: spyres_next_engine::newton::NonlinearSystem>(
        &mut self,
        system: &mut S,
        linear: &mut DiagonalSolver,
        x: &mut [f64],
        tol: f64,
        work: &mut CostCounters,
    ) -> Result<spyres_next_engine::newton::NewtonOutcome, SolveError> {
        let first = self.solves.borrow().is_empty();
        self.solves.borrow_mut().push(self.ctx_later);
        self.ctx_later = false;
        if first {
            self.stopped_early = true;
            work.record(spyres_next_num::WorkEvent::Iteration, 1);
            return Ok(spyres_next_engine::newton::NewtonOutcome {
                iterations: 1,
                error: EstimatorTerm::zero(ErrorSource::Newton),
                eval_backoffs: 0,
            });
        }
        self.stopped_early = false;
        self.inner.solve(system, linear, x, tol, work)
    }

    fn invalidate(&mut self) {
        self.inner.invalidate();
    }

    fn solve_context(&mut self, has_later_structure: bool) {
        self.ctx_later = has_later_structure;
    }

    fn last_stopped_early(&self) -> bool {
        self.stopped_early
    }
}

#[derive(Debug)]
struct EarlyStopRecipe;

impl Recipe<Exact> for EarlyStopRecipe {
    const NAME: &'static str = "early-stop";
    type Eos = Cached<Noop<EosOut>>;
    type Opacity = Noop<KapOut>;
    type Neutrino = Noop<NeuOut>;
    type Physics = ProbePhysics;
    type Mesh = FixedMesh;
    type Integrator = BackwardEuler;
    type Controller = KeepStep;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = DiagonalSolver;
    type Newton = EarlyStopOnceNewton;
    type Splitting = Passes;
    type Burn = NoBurn;
    type Transport = Skip;
}

/// Fault (1) guard: when pass 1 exits via first-pass early stop, pass 2 is
/// NOT skipped even if `skip_structure()` returns `true`, so the accepted
/// state comes from a full-tolerance solve.
#[test]
fn early_stopped_pass_one_runs_pass_two_even_when_skip_structure_is_true() {
    let stage = |op| SplitStage { op, fraction: 1.0 };
    let solves = Rc::new(RefCell::new(Vec::new()));
    let c = Components {
        eos: Cached::default(),
        opacity: Noop::default(),
        neutrino: Noop::default(),
        physics: ProbePhysics {
            write: Write::Nothing,
            seen: Rc::new(RefCell::new(Seen::default())),
        },
        mesh: FixedMesh,
        integrator: BackwardEuler,
        controller: KeepStep::new(0),
        limits: NoLimits,
        events: NoEvents,
        linear: DiagonalSolver,
        newton: EarlyStopOnceNewton {
            inner: ModularNewton::new(
                OneIteration,
                AlwaysRefresh,
                FullStep,
                10,
            ),
            ctx_later: false,
            stopped_early: false,
            solves: Rc::clone(&solves),
        },
        splitting: Passes(vec![
            stage(SplitOp::Transport),
            stage(SplitOp::Structure),
            stage(SplitOp::Transport),
            stage(SplitOp::Structure),
        ]),
        burn: NoBurn::default(),
        transport: Skip {
            first: false,
            calls: 0,
        },
    };
    let mut start = initial_state();
    start.dt = DT;
    let mut e: Engine<Exact, EarlyStopRecipe, NoExtras> =
        Engine::new(c, NoExtras, start, settings(SpeedPreset::Full, shares()))
            .expect("the early-stop recipe builds");
    let _ = e.step().expect("step succeeds via second structure solve");
    assert_eq!(solves.borrow().as_slice(), &[true, false]);
    assert_eq!(e.work().iterations, 2);

    // Compare final state against a normal single full-tolerance solve.
    let c_ref = Components {
        eos: Cached::default(),
        opacity: Noop::default(),
        neutrino: Noop::default(),
        physics: ProbePhysics {
            write: Write::Nothing,
            seen: Rc::new(RefCell::new(Seen::default())),
        },
        mesh: FixedMesh,
        integrator: BackwardEuler,
        controller: KeepStep::new(0),
        limits: NoLimits,
        events: NoEvents,
        linear: DiagonalSolver,
        newton: ModularNewton::new(OneIteration, AlwaysRefresh, FullStep, 10),
        splitting: Passes(vec![
            stage(SplitOp::Transport),
            stage(SplitOp::Structure),
            stage(SplitOp::Transport),
            stage(SplitOp::Structure),
        ]),
        burn: NoBurn::default(),
        transport: Skip {
            first: false,
            calls: 0,
        },
    };
    let mut start_ref = initial_state();
    start_ref.dt = DT;
    let mut e_ref: Engine<Exact, SkipRecipe, NoExtras> = Engine::new(
        c_ref,
        NoExtras,
        start_ref,
        settings(SpeedPreset::Full, shares()),
    )
    .expect("the skip recipe builds");
    let _ = e_ref.step().expect("reference step");
    assert_eq!(bits(e.state()), bits(e_ref.state()));
}

/// Termination test that records the last correction norm for comparison.
#[derive(Debug, Default)]
struct NormTol {
    last: f64,
}

impl spyres_next_engine::newton::Termination for NormTol {
    fn check(
        &mut self,
        record: &spyres_next_engine::newton::IterationRecord,
        tol: f64,
    ) -> spyres_next_engine::newton::Verdict {
        self.last = record.correction_norm;
        if record.correction_norm <= tol {
            spyres_next_engine::newton::Verdict::Converged
        } else {
            spyres_next_engine::newton::Verdict::Continue
        }
    }

    fn remaining_error(&self) -> f64 {
        self.last
    }
}

/// Fails its first attempt recoverably, then presents `f(x) = x^2 - 1`
/// on the second attempt after `restart()`. From `x = 1.15`, iteration 2
/// satisfies `should_stop_first_pass_early` while still above `1e-12`.
struct FailFirstAttemptQuad {
    restarted: bool,
}

impl spyres_next_engine::newton::NonlinearSystem for FailFirstAttemptQuad {
    fn layout(&self) -> &spyres_next_engine::state::Layout {
        static L: std::sync::OnceLock<spyres_next_engine::state::Layout> =
            std::sync::OnceLock::new();
        L.get_or_init(|| {
            let mut b = LayoutBuilder::default();
            b.push(spyres_next_engine::state::VarClass::Structure(
                spyres_next_engine::state::StructVar::LnT,
            ))
            .expect("push");
            b.build(|n| n)
        })
    }

    fn restart(&mut self) {
        self.restarted = true;
    }

    fn n_zones(&self) -> usize {
        1
    }

    fn evaluate(
        &mut self,
        x: &[f64],
        _zones: &spyres_next_engine::newton::ZoneSet,
        f: &mut [f64],
        jac: Option<&mut BlockTridiagonal>,
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        if !self.restarted {
            return Err(SolveError::NotConverged {
                iterations: 1,
                detail: None,
            });
        }
        f[0] = x[0] * x[0] - 1.0;
        if let Some(j) = jac {
            j.diag[0] = 2.0 * x[0];
        }
        Ok(())
    }

    fn weights(&self, _x: &[f64], w: &mut [f64]) {
        w[0] = 1.0;
    }
}

/// A solve that needed the second attempt is hard and must not exit via
/// first-pass early stop; it matches early-stop OFF bit for bit.
#[test]
fn second_attempt_ignores_early_first_pass_and_matches_off_bit_for_bit() {
    use spyres_next_engine::newton::Newton;

    let mut n =
        ModularNewton::new(NormTol::default(), AlwaysRefresh, FullStep, 20)
            .with_second_attempt(Some(2.0))
            .with_early_first_pass(true);
    n.solve_context(true);
    let mut sys = FailFirstAttemptQuad { restarted: false };
    let mut x = vec![1.15];
    let mut w = CostCounters::default();
    let out = n
        .solve(&mut sys, &mut DiagonalSolver, &mut x, 1e-12, &mut w)
        .expect("second attempt converges to full tolerance");

    let mut n_ref =
        ModularNewton::new(NormTol::default(), AlwaysRefresh, FullStep, 20)
            .with_second_attempt(Some(2.0))
            .with_early_first_pass(false);
    n_ref.solve_context(true);
    let mut sys_ref = FailFirstAttemptQuad { restarted: false };
    let mut x_ref = vec![1.15];
    let mut w_ref = CostCounters::default();
    let out_ref = n_ref
        .solve(
            &mut sys_ref,
            &mut DiagonalSolver,
            &mut x_ref,
            1e-12,
            &mut w_ref,
        )
        .expect("reference converges");

    assert!(!n.last_stopped_early());
    assert_eq!(n.take_second_attempts(), (1, 1));
    assert_eq!(n_ref.take_second_attempts(), (1, 1));
    assert!(out.iterations > 2, "got {} iters", out.iterations);
    assert_eq!(out, out_ref);
    assert_eq!(x[0].to_bits(), x_ref[0].to_bits());
    assert_eq!(w.iterations, w_ref.iterations);
    assert_eq!(w.residuals, w_ref.residuals);
    assert_eq!(w.jacobians, w_ref.jacobians);
}
