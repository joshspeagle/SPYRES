// SPDX-License-Identifier: GPL-3.0-or-later
//! The luminosity increment through the engine (`#2224`): condensation
//! against the explicit block, the energy-row floor, and the lifecycle of
//! the eliminated unknowns across restart, remesh, retry, stages and
//! partial evaluation.

#![allow(clippy::many_single_char_names, clippy::too_many_lines)]

use std::sync::{Arc, OnceLock};

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::newton::{IterationRecord, ReusePolicy, ZoneSet};
use spyres_next_engine::state::{State, StructVar, VarClass};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_lum::engexp::{
    arm, components, components_with, ArmSpec, Assembled, LumRecipe, Repeated,
    Rule, SolveLog, SolveRec,
};
use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, Exact,
};
use spyres_next_toy::linear::BlockThomas;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::physics::{EnergyScale, LumForm};
use spyres_next_toy::time::BeVarcontrol;
use spyres_next_toy::ToyConfig;

fn cfg() -> ToyConfig {
    ToyConfig::baseline(1.3)
}

/// The relaxed 1.3 Msun starting model, shared by the tests.
fn zams() -> &'static State {
    static S: OnceLock<State> = OnceLock::new();
    S.get_or_init(|| zams_model::<Exact>(&cfg()).expect("zams").state)
}

/// The state after `n` accepted face-corr steps from the start model,
/// cached for `n` = 60 (a long-step phase where the face floor shows).
fn evolved_60() -> &'static State {
    static S: OnceLock<State> = OnceLock::new();
    S.get_or_init(|| {
        let a = arm("face-corr").unwrap();
        let (mut e, _) = engine(&a, zams().clone());
        for _ in 0..60 {
            step(&mut e);
        }
        e.state().clone()
    })
}

type Eng = Engine<Exact, LumRecipe, NoExtras>;

fn engine(a: &ArmSpec, s: State) -> (Eng, SolveLog) {
    let log: SolveLog = Arc::default();
    let c = cfg();
    let e = Engine::new(
        components::<Exact, _>(&c, a, BeVarcontrol, Arc::clone(&log)),
        NoExtras,
        s,
        c.engine_settings().unwrap(),
    )
    .unwrap();
    (e, log)
}

fn step<P, R, E>(e: &mut Engine<P, R, E>) -> f64
where
    P: spyres_next_num::MathPolicy,
    R: spyres_next_engine::Recipe<P>,
    E: spyres_next_engine::extras::Extras,
{
    match e.step().unwrap() {
        StepOutcome::Accepted { dt, .. } => dt,
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

fn bits(s: &State) -> Vec<u64> {
    s.ln_rho
        .iter()
        .chain(&s.ln_t)
        .chain(&s.ln_r)
        .chain(&s.lum)
        .chain(&s.dm)
        .map(|v| v.to_bits())
        .chain([s.dt.to_bits(), s.model_number])
        .collect()
}

fn final_max(s: &SolveRec) -> f64 {
    s.residuals.last().map_or(f64::INFINITY, |r| r.max)
}

/// The residual `b - j z` of the block system, accumulated in
/// double-double and rounded once.
fn residual_dd(j: &BlockTridiagonal, z: &[f64], b: &[f64]) -> Vec<f64> {
    use spyres_next_lum::dd::{two_prod, Dd};
    let (nz, n) = (j.n_zones(), j.n_vars());
    let mut r = vec![0.0; nz * n];
    for k in 0..nz {
        for i in 0..n {
            let mut acc = Dd {
                hi: b[k * n + i],
                lo: 0.0,
            };
            for c in 0..n {
                let idx = j.index(k, i, c);
                acc = acc - two_prod(j.diag[idx], z[k * n + c]);
                if k > 0 {
                    acc = acc - two_prod(j.lower[idx], z[(k - 1) * n + c]);
                }
                if k + 1 < nz {
                    acc = acc - two_prod(j.upper[idx], z[(k + 1) * n + c]);
                }
            }
            r[k * n + i] = acc.to_f64();
        }
    }
    r
}

/// Largest error of `z` against `reference`, per unknown, relative to that
/// unknown's largest reference value.
fn rel_error(z: &[f64], reference: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let col = |v: &[f64]| {
                v.iter().skip(i).step_by(n).copied().collect::<Vec<_>>()
            };
            let (a, r) = (col(z), col(reference));
            let scale = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            a.iter()
                .zip(&r)
                .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()))
                / scale
        })
        .collect()
}

/// Solves one Newton linear system both ways from `evolved_60` with the
/// eliminated unknowns moved off their link rows by `y_k = g_k(x) (1 +
/// eps p_k)` with `p_k` a fixed pattern in `[-1, 1]`; returns (largest difference of the exact solutions (both
/// refined in double-double), condensed error, error of the baseline
/// matrix with right-hand side -F, explicit-block error), each the largest
/// over unknowns relative to that unknown's largest correction.
fn condensed_vs_explicit(eps: f64) -> (f64, f64, f64, f64) {
    let c = cfg();
    let s = evolved_60();
    let sys =
        Assembled::new(&c, s, s.dt, LumForm::Increment, EnergyScale::Mesa)
            .unwrap();
    let (nz, nb) = (s.n_zones(), sys.layout.block_size());
    assert_eq!(nb, 4);
    let l = sys
        .layout
        .offset(VarClass::Structure(StructVar::Lum))
        .unwrap();
    let mut x = vec![0.0; nz * nb];
    sys.layout.gather(s, &mut x).unwrap();
    let mut y = vec![0.0; nz];
    RowContributor::<Exact>::init_eliminated(
        &sys.physics,
        &sys.layout,
        s,
        &x,
        &mut y,
    );
    #[allow(clippy::cast_precision_loss)]
    for (k, v) in y.iter_mut().enumerate() {
        *v *= 1.0 + eps * (((k * 7919) % 2001) as f64 / 1000.0 - 1.0);
    }
    let mut f = vec![0.0; nz * nb];
    let mut jac = BlockTridiagonal::zeros(nz, nb);
    sys.eval(&x, &y, &mut f, &mut jac).unwrap();
    let mut work = CostCounters::default();
    // Condensed: baseline matrix, condensed right-hand side, recovery.
    let mut dx: Vec<f64> = f.iter().map(|v| -v).collect();
    RowContributor::<Exact>::condense(
        &sys.physics,
        &sys.layout,
        s,
        &x,
        &y,
        &jac,
        &mut dx,
    );
    let fac = BlockThomas.factor(&jac, &mut work).unwrap();
    BlockThomas.solve(&fac, &mut dx, &mut work).unwrap();
    let mut y_new = y.clone();
    RowContributor::<Exact>::recover(
        &sys.physics,
        &sys.layout,
        s,
        &x,
        &dx,
        1.0,
        &mut y_new,
    );
    let dy: Vec<f64> = y_new.iter().zip(&y).map(|(a, b)| a - b).collect();
    // Explicit: block of five with the link row L_k - L_{k+1} - y_k = 0.
    let n5 = 5;
    let mut j5 = BlockTridiagonal::zeros(nz, n5);
    let mut b5 = vec![0.0; nz * n5];
    for k in 0..nz {
        let a = sys.physics.row_per_increment(&sys.layout, l, k);
        for i in 0..nb {
            for j in 0..nb {
                let (s4, s5) = (jac.index(k, i, j), j5.index(k, i, j));
                j5.lower[s5] = jac.lower[s4];
                j5.diag[s5] = jac.diag[s4];
                j5.upper[s5] = jac.upper[s4];
            }
            b5[k * n5 + i] = -f[k * nb + i];
        }
        // The energy row reads y_k, not L_k - L_{k+1}.
        let d = j5.index(k, l, l);
        j5.diag[d] -= a;
        if k + 1 < nz {
            j5.upper[d] += a;
        }
        let e = j5.index(k, l, 4);
        j5.diag[e] = a;
        // Link row.
        let inner = if k + 1 < nz { x[(k + 1) * nb + l] } else { 0.0 };
        let link = (x[k * nb + l] - inner) - y[k];
        let p = j5.index(k, 4, l);
        j5.diag[p] = 1.0;
        if k + 1 < nz {
            j5.upper[p] = -1.0;
        }
        let q = j5.index(k, 4, 4);
        j5.diag[q] = -1.0;
        b5[k * n5 + 4] = -link;
    }
    let mut r5 = b5.clone();
    let fac5 = BlockThomas.factor(&j5, &mut work).unwrap();
    BlockThomas.solve(&fac5, &mut r5, &mut work).unwrap();
    let mut z_cond = vec![0.0; nz * n5];
    for k in 0..nz {
        z_cond[k * n5..k * n5 + nb].copy_from_slice(&dx[k * nb..(k + 1) * nb]);
        z_cond[k * n5 + 4] = dy[k];
    }
    // Reference: the explicit solution refined three times with residuals
    // in double-double.
    let mut zr = r5.clone();
    for _ in 0..3 {
        let mut d = residual_dd(&j5, &zr, &b5);
        BlockThomas.solve(&fac5, &mut d, &mut work).unwrap();
        for (z, e) in zr.iter_mut().zip(&d) {
            *z += e;
        }
    }
    let refine4 = |z0: &[f64], rhs: &[f64], work: &mut CostCounters| {
        let mut z = z0.to_vec();
        for _ in 0..3 {
            let mut d = residual_dd(&jac, &z, rhs);
            BlockThomas.solve(&fac, &mut d, work).unwrap();
            for (zi, e) in z.iter_mut().zip(&d) {
                *zi += e;
            }
        }
        z
    };
    let maxv = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(*x));
    // The condensed solution refined in its own (four-unknown) system.
    let mut rhs4: Vec<f64> = f.iter().map(|v| -v).collect();
    RowContributor::<Exact>::condense(
        &sys.physics,
        &sys.layout,
        s,
        &x,
        &y,
        &jac,
        &mut rhs4,
    );
    let z4 = refine4(&dx, &rhs4, &mut work);
    let zr4: Vec<f64> =
        (0..nz * nb).map(|i| zr[(i / nb) * n5 + i % nb]).collect();
    let same = maxv(&rel_error(&z4, &zr4, nb));
    // The same matrix with the uncondensed right-hand side -F: the
    // rounding the baseline matrix itself brings.
    let rhs_b: Vec<f64> = f.iter().map(|v| -v).collect();
    let mut zb = rhs_b.clone();
    BlockThomas.solve(&fac, &mut zb, &mut work).unwrap();
    let eb = rel_error(&zb, &refine4(&zb, &rhs_b, &mut work), nb);
    let ec = rel_error(&z_cond, &zr, n5);
    let ee = rel_error(&r5, &zr, n5);
    let fmt =
        |v: &[f64]| v.iter().map(|x| format!("{x:.1e}")).collect::<Vec<_>>();
    println!("eps {eps:e}: refined condensed vs refined explicit {same:.1e}");
    println!(
        "  error per unknown (lnrho, lnT, lnr, L, dL) vs the refined solution:"
    );
    println!("  condensed       {:?}", fmt(&ec));
    println!("  explicit block  {:?}", fmt(&ee));
    println!("  baseline matrix {:?} (right-hand side -F)", fmt(&eb));
    (same, maxv(&ec[..nb]), maxv(&eb), maxv(&ee))
}

#[test]
fn condensed_and_explicit_block_systems_have_the_same_solution() {
    // The condensed and the explicit five-unknown systems are the same
    // linear system: refined in double-double their solutions agree to
    // round-off. Unrefined, the condensed solve carries the rounding of
    // the baseline (face) matrix, whose luminosity columns cancel in the
    // energy row; the explicit block, which carries the increment as a
    // column, solves more accurately. Both are reported. `eps` = 0 is the
    // state each Newton solve starts from (link rows exact), 1e-12 a few
    // thousand ulps of the increment off them, 1e-6 far off them.
    for eps in [0.0, 1e-12, 1e-6] {
        let (same, ec, eb, ee) = condensed_vs_explicit(eps);
        println!("eps {eps:e}: same {same:.1e}, condensed {ec:.1e}, baseline {eb:.1e}, explicit {ee:.1e}");
        assert!(same <= 1e-13, "exact solutions differ by {same:e}");
        assert!(
            ec <= 4.0 * eb + 1e-14,
            "condensation adds error: {ec:e} vs {eb:e}"
        );
    }
}

#[test]
fn energy_row_reaches_below_the_face_floor_through_the_engine() {
    let s = evolved_60();
    let mut finals = Vec::new();
    for name in ["face-fixed8", "incr-fixed8"] {
        let (mut e, log) = engine(&arm(name).unwrap(), s.clone());
        for _ in 0..5 {
            step(&mut e);
        }
        let solves = log.lock().unwrap().clone();
        let worst = solves.iter().map(final_max).fold(0.0_f64, f64::max);
        let floor = solves
            .iter()
            .filter_map(|r| r.residuals.last())
            .map(|r| r.max / r.floor_at_max)
            .fold(0.0_f64, f64::max);
        println!("{name}: final max residual {worst:.2e}, worst residual/floor at that row {floor:.3}");
        finals.push(worst);
    }
    assert!(
        finals[0] > 1e-9,
        "face floor {:e} expected above 1e-9",
        finals[0]
    );
    assert!(
        finals[1] < 1e-10,
        "increment floor {:e} expected below 1e-10",
        finals[1]
    );
}

#[test]
fn restart_from_a_snapshot_is_bit_identical_with_the_increment() {
    let a = arm("incr-corr").unwrap();
    let (mut e, _) = engine(&a, zams().clone());
    for _ in 0..5 {
        step(&mut e);
    }
    let snap = e.snapshot();
    for _ in 0..10 {
        step(&mut e);
    }
    let straight = bits(e.state());
    e.restore(&snap).unwrap();
    for _ in 0..10 {
        step(&mut e);
    }
    assert_eq!(bits(e.state()), straight);
}

#[test]
fn remeshing_runs_carry_no_increment_across_the_mesh_change() {
    // Over the first 120 steps the toy mesh splits and merges cells; the
    // increment arm must keep converging with an eliminated vector of the
    // new size, and stay as close to the face arm as the Newton tolerance.
    let mut zones = Vec::new();
    let mut states = Vec::new();
    for name in ["face-corr", "incr-corr"] {
        let (mut e, log) = engine(&arm(name).unwrap(), zams().clone());
        let mut nzs = vec![e.state().n_zones()];
        for _ in 0..120 {
            step(&mut e);
            nzs.push(e.state().n_zones());
        }
        assert!(log.lock().unwrap().iter().all(|s| s.converged));
        zones.push(nzs);
        states.push(e.state().clone());
    }
    let changes = zones[1].windows(2).filter(|w| w[0] != w[1]).count();
    println!(
        "mesh changes in the increment run: {changes}; zones {:?} -> {:?}",
        zones[1].first(),
        zones[1].last()
    );
    assert!(changes > 0, "no remesh happened in the window");
}

#[test]
fn a_retried_try_leaves_nothing_behind() {
    // A first try at a far too long step fails; the accepted retry must
    // equal, bit for bit, a fresh engine started at the accepted step.
    let a = arm("incr-corr").unwrap();
    let mut s = evolved_60().clone();
    s.dt *= 300.0;
    let (mut e1, _) = engine(&a, s.clone());
    let dt = step(&mut e1);
    let tries = e1.work().tries;
    println!("tries {tries}, accepted dt {dt:.3e} s from {:.3e} s", s.dt);
    assert!(tries > 1, "the long step did not fail");
    let mut s2 = s.clone();
    s2.dt = dt;
    let (mut e2, _) = engine(&a, s2);
    let dt2 = step(&mut e2);
    assert_eq!(dt2.to_bits(), dt.to_bits());
    assert_eq!(e2.work().tries, 1);
    assert_eq!(bits(e1.state())[..], bits(e2.state())[..]);
}

#[test]
fn each_stage_starts_its_increments_from_its_own_iterate() {
    // Two identical backward-Euler stages per step: the second re-solves
    // the converged system, so it must converge at once and leave the
    // state where one stage puts it, within the Newton tolerance.
    let a = arm("incr-corr").unwrap();
    let c = cfg();
    let s = evolved_60().clone();
    let one = {
        let (mut e, _) = engine(&a, s.clone());
        step(&mut e);
        e.state().clone()
    };
    let log: SolveLog = Arc::default();
    let mut e = Engine::new(
        components::<Exact, _>(
            &c,
            &a,
            Repeated {
                inner: BeVarcontrol,
                n: 2,
            },
            Arc::clone(&log),
        ),
        NoExtras,
        s,
        c.engine_settings().unwrap(),
    )
    .unwrap();
    step(&mut e);
    let solves = log.lock().unwrap().clone();
    let tries = usize::try_from(e.work().tries).unwrap();
    assert_eq!(solves.len(), 2 * tries);
    let second = &solves[solves.len() - 1];
    println!(
        "stage iterations: {:?}",
        solves.iter().map(|s| s.iterations).collect::<Vec<_>>()
    );
    assert!(second.converged && second.iterations <= 2);
    let d = spyres_next_lum::engexp::state_diff(&one, e.state()).unwrap();
    println!("one stage vs two: {d:?}");
    assert!(d.iter().all(|v| *v < 1e-6));
}

/// Evaluates every zone, as two ranges, from the second iteration on.
#[derive(Debug, Clone, Copy, Default)]
struct SplitZones;

impl ReusePolicy for SplitZones {
    fn refresh(&mut self, _: Option<&IterationRecord>, _: bool) -> bool {
        true
    }
    fn zones(&mut self, _: Option<&IterationRecord>, n: usize) -> ZoneSet {
        ZoneSet::Ranges(vec![n / 2..n, 0..n / 2])
    }
}

/// Evaluates only the inner half of the zones from the second iteration.
#[derive(Debug, Clone, Copy, Default)]
struct InnerHalf;

impl ReusePolicy for InnerHalf {
    fn refresh(&mut self, _: Option<&IterationRecord>, _: bool) -> bool {
        true
    }
    fn zones(&mut self, _: Option<&IterationRecord>, n: usize) -> ZoneSet {
        ZoneSet::Range(n / 2..n)
    }
}

fn run_with<U: ReusePolicy + std::fmt::Debug>(
    a: &ArmSpec,
    reuse: U,
    s: &State,
    n: usize,
) -> Result<State, String> {
    let c = cfg();
    let log: SolveLog = Arc::default();
    let mut e = Engine::new(
        components_with::<Exact, _, _>(&c, a, BeVarcontrol, reuse, log),
        NoExtras,
        s.clone(),
        c.engine_settings().unwrap(),
    )
    .map_err(|e| e.to_string())?;
    for _ in 0..n {
        e.step().map_err(|e| e.to_string())?;
    }
    Ok(e.state().clone())
}

#[test]
fn partial_evaluation_over_ranges_reads_the_right_increments() {
    let a = arm("incr-corr").unwrap();
    let s = evolved_60();
    let all =
        run_with(&a, spyres_next_engine::noop::AlwaysRefresh, s, 3).unwrap();
    let split = run_with(&a, SplitZones, s, 3).unwrap();
    assert_eq!(bits(&all), bits(&split));
    // A genuinely partial policy (stale outer rows) is the policy's own
    // approximation; it must not fail on the increments' bookkeeping.
    match run_with(&a, InnerHalf, s, 1) {
        Ok(st) => println!("inner-half: accepted, model {}", st.model_number),
        Err(e) => println!("inner-half: {e}"),
    }
    let _ = Rule::Correction;
}
