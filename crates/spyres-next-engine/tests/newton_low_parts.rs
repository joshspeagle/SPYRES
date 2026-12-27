// SPDX-License-Identifier: GPL-3.0-or-later
//! Newton's low parts (`#2225`): a correction below half an ulp of the
//! iterate still reaches a system that reads `x + low`, while `x` takes
//! exactly the rounded sums it takes without low parts.

use spyres_next_engine::error::{MicroError, SolveError};
use spyres_next_engine::newton::{
    two_sum, EvalBackoff, IterationRecord, ModularNewton, Newton,
    NonlinearSystem, Termination, Verdict, ZoneSet,
};
use spyres_next_engine::noop::{AlwaysRefresh, DiagonalSolver, FullStep};
use spyres_next_engine::state::{Layout, LayoutBuilder, StructVar, VarClass};
use spyres_next_num::{BlockTridiagonal, CostCounters};

/// Stops after a fixed number of iterations.
struct Iterations(u32);

impl Termination for Iterations {
    fn check(&mut self, record: &IterationRecord, _: f64) -> Verdict {
        if record.iteration >= self.0 {
            Verdict::Converged
        } else {
            Verdict::Continue
        }
    }

    fn remaining_error(&self) -> f64 {
        0.0
    }
}

/// One unknown, an `ln r` near 32.36, whose root lies a change `d` below
/// half its ulp away: `F = S ((x - a) + low - d)` with the scale `S`, as a
/// momentum row reads the change of `ln r` over a short step.
struct SubUlp {
    layout: Layout,
    a: f64,
    d: f64,
    low: Option<Vec<f64>>,
}

const S: f64 = 1e15;

impl NonlinearSystem for SubUlp {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn n_zones(&self) -> usize {
        1
    }

    fn evaluate(
        &mut self,
        x: &[f64],
        _zones: &ZoneSet,
        f: &mut [f64],
        jac: Option<&mut BlockTridiagonal>,
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        let lo = self.low.as_ref().map_or(0.0, |l| l[0]);
        f[0] = S * ((x[0] - self.a) + lo - self.d);
        if let Some(j) = jac {
            j.diag[0] = S;
        }
        Ok(())
    }

    fn weights(&self, _x: &[f64], w: &mut [f64]) {
        w.fill(1.0);
    }

    fn low_parts(&mut self) -> Option<&mut [f64]> {
        self.low.as_deref_mut()
    }
}

fn solve(with_low: bool) -> (f64, f64, f64) {
    let mut builder = LayoutBuilder::default();
    builder.push(VarClass::Structure(StructVar::LnR)).unwrap();
    let start = 32.359_850_184_380_97;
    // Below half an ulp of `start` (3.6e-15): the sum rounds to `start`.
    let change = 3e-17;
    assert_eq!(start + change, start);
    let mut sys = SubUlp {
        layout: builder.build(|n| n),
        a: start,
        d: change,
        low: with_low.then(|| vec![0.0]),
    };
    let mut newton =
        ModularNewton::new(Iterations(3), AlwaysRefresh, FullStep, 3);
    let mut x = vec![start];
    let mut work = CostCounters::default();
    newton
        .solve(&mut sys, &mut DiagonalSolver, &mut x, 1e-8, &mut work)
        .unwrap();
    let lo = sys.low.as_ref().map_or(0.0, |l| l[0]);
    let mut f = vec![0.0];
    sys.evaluate(&x, &ZoneSet::All, &mut f, None, &mut work)
        .unwrap();
    (x[0], lo, f[0])
}

#[test]
fn a_correction_below_half_an_ulp_reaches_the_rows_through_the_low_parts() {
    let (x, lo, f) = solve(true);
    let (x_plain, _, f_plain) = solve(false);
    // The iterate takes the same rounded sums either way.
    assert_eq!(x.to_bits(), x_plain.to_bits());
    // With low parts the change is held exactly and the residual vanishes;
    // without, it stays at `S d`.
    assert_eq!(lo, 3e-17);
    assert_eq!(f, 0.0);
    assert!((f_plain + S * 3e-17).abs() < 1e-3, "f without: {f_plain:e}");
}

/// Newton's update `x += dx` held as `hi + lo` by the two-sum is exact
/// over a long run: 100000 updates of mixed sign, from `2^-60` to
/// `2^-5`, onto `x0 = 32.36` (an `ln r`), all multiples of `2^-60`, so
/// the exact sum is an integer count of `2^-60` and `hi + lo` must equal
/// it with no difference at all.
#[test]
fn the_two_sum_holds_the_exact_sum_over_a_long_run_of_mixed_sign_updates() {
    const UNIT: f64 = f64::from_bits(0x3c30_0000_0000_0000); // 2^-60
    let to_units = |v: f64| -> i128 {
        let u = v / UNIT; // exact: a power-of-two scaling
        assert_eq!(u.fract(), 0.0);
        #[allow(clippy::cast_possible_truncation)]
        let i = u as i128;
        i
    };
    let x0 = 32.359_850_184_380_97_f64;
    let (mut hi, mut lo) = (x0, 0.0_f64);
    let mut exact = to_units(x0);
    // A fixed linear congruential sequence (Knuth's MMIX constants).
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    for _ in 0..100_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (state >> 33) % 56; // magnitude 2^0 .. 2^55 units
        let mant = i64::try_from((state >> 8) & 0xf_ffff).unwrap() + 1;
        let k = (mant << bits.saturating_sub(20))
            * if state & 1 == 0 { 1 } else { -1 };
        #[allow(clippy::cast_precision_loss)]
        let d = k as f64 * UNIT;
        exact += i128::from(k);
        let (s, e) = two_sum(hi, d);
        hi = s;
        lo += e;
    }
    assert_eq!(to_units(hi) + to_units(lo), exact);
    // The low part carried something: plain addition would have lost it.
    assert_ne!(lo, 0.0);
}

/// One unknown with low parts whose second step leaves the domain, so the
/// evaluation back-off (`EvalBackoff`) retreats to a tenth of it. Records
/// `(x, low)` at every evaluation.
struct BackOff {
    layout: Layout,
    low: Vec<f64>,
    seen: Vec<(f64, f64)>,
}

impl NonlinearSystem for BackOff {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn n_zones(&self) -> usize {
        1
    }

    fn evaluate(
        &mut self,
        x: &[f64],
        _zones: &ZoneSet,
        f: &mut [f64],
        jac: Option<&mut BlockTridiagonal>,
        _work: &mut CostCounters,
    ) -> Result<(), SolveError> {
        self.seen.push((x[0], self.low[0]));
        if x[0] < -10.0 {
            return Err(SolveError::Micro(MicroError::OutOfDomain {
                provider: "test",
                zone: 0,
            }));
        }
        f[0] = (x[0] - 1.0) + self.low[0];
        if let Some(j) = jac {
            // 3 first (a step whose sum rounds), then 0.05 (a step out of
            // the domain), then the true slope.
            j.diag[0] = match self.seen.len() {
                1 => 3.0,
                2 => 0.05,
                _ => 1.0,
            };
        }
        Ok(())
    }

    fn weights(&self, _x: &[f64], w: &mut [f64]) {
        w.fill(1.0);
    }

    fn low_parts(&mut self) -> Option<&mut [f64]> {
        Some(&mut self.low)
    }
}

/// The back-off restores the low part with `x`: after a step `dx` from
/// `P = hi + lo` fails, the retreat lands exactly on `P + fl(dx / 10)`,
/// with `P`'s low part kept (all values are multiples of `2^-60`, so the
/// check is in exact integer units).
#[test]
fn the_evaluation_back_off_restores_the_low_part_with_the_iterate() {
    const UNIT: f64 = f64::from_bits(0x3c30_0000_0000_0000); // 2^-60
    let units = |v: f64| -> i128 {
        let u = v / UNIT;
        assert_eq!(u.fract(), 0.0, "{v:e} is not a multiple of 2^-60");
        #[allow(clippy::cast_possible_truncation)]
        let i = u as i128;
        i
    };
    let mut b = LayoutBuilder::default();
    b.push(VarClass::Structure(StructVar::LnR)).unwrap();
    let mut sys = BackOff {
        layout: b.build(|n| n),
        low: vec![0.0],
        seen: Vec::new(),
    };
    let mut newton =
        ModularNewton::new(Iterations(4), AlwaysRefresh, FullStep, 4)
            .with_eval_backoff(EvalBackoff::EveryRetry);
    newton.eval_backoff_context(true, false);
    let mut x = vec![5.0];
    let mut work = CostCounters::default();
    newton
        .solve(&mut sys, &mut DiagonalSolver, &mut x, 1e-8, &mut work)
        .unwrap();
    assert_eq!(newton.take_eval_backoffs(), 1);
    // Evaluations: x0, P (after the first step), F (out of the domain),
    // B (the back-off), then on.
    let [_, p, f, bk] = [sys.seen[0], sys.seen[1], sys.seen[2], sys.seen[3]];
    assert_ne!(p.1, 0.0, "the first step must leave a low part");
    let total = |s: (f64, f64)| units(s.0) + units(s.1);
    let dx = total(f) - total(p);
    #[allow(clippy::cast_precision_loss)]
    let dx_f = dx as f64 * UNIT; // exact: dx is the solver's double step
    assert_eq!(units(dx_f), dx);
    assert_eq!(total(bk) - total(p), units(0.1 * dx_f));
}
