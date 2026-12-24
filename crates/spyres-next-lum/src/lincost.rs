// SPDX-License-Identifier: GPL-3.0-or-later
//! Linear-solve cost of the luminosity arms on captured matrices.
//!
//! Four systems per capture: the structure block (size 4) and the full
//! frozen block with species (size `nvar`), each without and with the
//! explicit increment unknown and its link row (sizes 5 and `nvar + 1`).
//! The condensed increment arm uses the baseline matrix and adds three
//! `O(nz)` vector passes (link residual, condensed right-hand side, the
//! increment's correction); its timing includes them. Arms are timed in
//! alternating order, round by round, so that a load change on the shared
//! machine hits every arm.
// Prototype replay code of `p-lum-2224-v1`, kept as measured.
#![allow(
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::type_complexity
)]

use std::time::Instant;

use spyres_next_capture::stepdump::FrozenJacobian;
use spyres_next_num::{BlockTridiagonal, BlockTridiagonalSolver, CostCounters};
use spyres_next_toy::linear::{BlockLu, BlockThomas};

/// A frozen system in frozen slot order, optionally with the increment
/// unknown appended (energy row `e` moved from column `jl` to the new
/// column, link row appended).
#[must_use]
pub fn frozen_matrix(
    jac: &FrozenJacobian,
    nv: usize,
    e: usize,
    jl: usize,
    l: &[f64],
    with_increment: bool,
) -> BlockTridiagonal {
    let nz = jac.nz;
    let n = if with_increment { nv + 1 } else { nv };
    let xs = |k: usize| l[k].abs().max(1.0);
    let mut m = BlockTridiagonal::zeros(nz, n);
    for k in 0..nz {
        for i in 0..nv {
            for j in 0..nv {
                let (dst, src) = (m.index(k, i, j), jac.index(k, i, j));
                m.diag[dst] = jac.diag[src];
                if k > 0 {
                    m.lower[dst] = jac.lower[src];
                }
                if k + 1 < nz {
                    m.upper[dst] = jac.upper[src];
                }
            }
        }
        if with_increment {
            let ie = m.index(k, e, jl);
            let a = m.diag[ie];
            m.diag[ie] = 0.0;
            m.upper[ie] = 0.0;
            {
                let ix = m.index(k, e, nv);
                m.diag[ix] = a;
            }
            {
                let ix = m.index(k, nv, jl);
                m.diag[ix] = 1.0;
            }
            if k + 1 < nz {
                {
                    let ix = m.index(k, nv, jl);
                    m.upper[ix] = -xs(k + 1) / xs(k);
                }
            }
            {
                let ix = m.index(k, nv, nv);
                m.diag[ix] = -1.0;
            }
        }
    }
    m
}

/// Timing of one arm: per-call seconds, one entry per round.
#[derive(Debug, Clone, Default)]
pub struct ArmTiming {
    /// Arm label.
    pub label: String,
    /// Block size.
    pub n: usize,
    /// Median seconds per factor plus solve, per round.
    pub per_round: Vec<f64>,
}

/// One timed system: factors and solves `m`; with `condense`, also runs
/// the three vector passes of the condensed increment arm on zone
/// luminosity slot `jl` and energy row `e`.
struct Case<'a> {
    m: &'a BlockTridiagonal,
    condense: Option<(usize, usize)>,
}

fn time_once(
    c: &Case<'_>,
    fac: &mut BlockLu,
    rhs0: &[f64],
    reps: usize,
) -> f64 {
    let mut lin = BlockThomas;
    let mut work = CostCounters::default();
    let nz = c.m.n_zones();
    let n = c.m.n_vars();
    let mut rhs = rhs0.to_vec();
    let mut aux = vec![1.0; nz];
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        rhs.copy_from_slice(rhs0);
        let t0 = Instant::now();
        if let Some((e, jl)) = c.condense {
            // Link residual and condensed right-hand side.
            for k in 0..nz {
                let lp = if k + 1 < nz {
                    rhs[(k + 1) * n + jl]
                } else {
                    0.0
                };
                let link = (rhs[k * n + jl] - lp) - aux[k];
                rhs[k * n + e] += 1e-3 * link;
                aux[k] = link;
            }
        }
        lin.factor_into(c.m, fac, &mut work).expect("factor");
        lin.solve(fac, &mut rhs, &mut work).expect("solve");
        if let Some((_, jl)) = c.condense {
            for k in 0..nz {
                let dn = if k + 1 < nz {
                    rhs[(k + 1) * n + jl]
                } else {
                    0.0
                };
                aux[k] += (rhs[k * n + jl] - dn) + aux[k] * 1e-300;
            }
        }
        times.push(t0.elapsed().as_secs_f64());
        std::hint::black_box(&rhs);
        std::hint::black_box(&aux);
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Times `(label, matrix, condense)` arms over `rounds` rounds of `reps`
/// repetitions, rotating the order each round.
#[must_use]
pub fn time_arms(
    arms: &[(String, &BlockTridiagonal, Option<(usize, usize)>)],
    rounds: usize,
    reps: usize,
) -> Vec<ArmTiming> {
    let mut out: Vec<ArmTiming> = arms
        .iter()
        .map(|(l, m, _)| ArmTiming {
            label: l.clone(),
            n: m.n_vars(),
            per_round: Vec::new(),
        })
        .collect();
    let mut facs: Vec<BlockLu> = arms
        .iter()
        .map(|(_, m, _)| {
            BlockThomas
                .factor(m, &mut CostCounters::default())
                .expect("factor")
        })
        .collect();
    let rhss: Vec<Vec<f64>> = arms
        .iter()
        .map(|(_, m, _)| {
            (0..m.system_len())
                .map(|i| if i % 3 == 0 { 1.0 } else { -0.5 })
                .collect()
        })
        .collect();
    for r in 0..rounds {
        for s in 0..arms.len() {
            let a = (r + s) % arms.len();
            let c = Case {
                m: arms[a].1,
                condense: arms[a].2,
            };
            let t = time_once(&c, &mut facs[a], &rhss[a], reps);
            out[a].per_round.push(t);
        }
    }
    out
}

/// `max |x| / max |b|` over a few fixed right-hand sides: a lower bound on
/// the infinity norm of the inverse, compared between arms.
#[must_use]
pub fn inverse_growth(m: &BlockTridiagonal) -> f64 {
    let mut lin = BlockThomas;
    let mut work = CostCounters::default();
    let Ok(f) = lin.factor(m, &mut work) else {
        return f64::NAN;
    };
    let mut worst = 0.0_f64;
    for s in 0..4_usize {
        let mut b: Vec<f64> = (0..m.system_len())
            .map(|i| if (i * 7 + s * 3) % 5 < 2 { 1.0 } else { -1.0 })
            .collect();
        if lin.solve(&f, &mut b, &mut work).is_ok() {
            worst = worst.max(b.iter().fold(0.0_f64, |a, v| a.max(v.abs())));
        }
    }
    worst
}
