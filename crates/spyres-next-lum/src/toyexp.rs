// SPDX-License-Identifier: GPL-3.0-or-later
//! The luminosity arms in nonlinear structure solves of toy-star states.
//!
//! The toy star (`spyres-next-toy`) is evolved by the engine with its
//! baseline recipe; every `every`-th accepted state is taken as the start
//! of one structure solve over the engine's next step `dt`, with the
//! composition held at the start values (no split burn or mixing). That
//! solve is run here, outside the engine's Newton loop, once per arm:
//!
//! - the rows and Jacobian are the toy's own (`ToyStructure`), evaluated
//!   through its public `RowContributor` methods on microphysics refreshed
//!   from the toy providers at every iterate;
//! - the luminosity row is rescaled to MESA's energy-row scaling, `scal_k =
//!   min(c_k, 1e8 e_k dm_k / E_int) dt / e_k` per unit of `erg g^-1 s^-1`
//!   (`star_utils.f90:3678-3696`, `c_0 = 1e-6`, else `1`), so that the
//!   toy's residual is in the units MESA's tolerances judge;
//! - termination follows MESA's gold2 residual tolerances (iterations 1-4:
//!   max `1e-9`, mean `1e-11`; 5-9: `1e-8`, `1e-10`; from 10: `1e-5`,
//!   `1e-8`; `controls.defaults`), the residual norm being MESA's mean
//!   absolute residual (`solver_support.f90:185-313`).
//!
//! The arms differ only in how the luminosity difference of the
//! luminosity row is represented (as in [`crate::capreplay`]), and the
//! `floor-stop` arm only in the stopping test. A second, fixed-length
//! solve of 12 iterations per arm measures the residual floor per zone
//! (the largest scaled luminosity-row residual over iterations 6 to 12).
// Prototype replay code of `p-lum-2224-v1`, kept as measured.
#![allow(clippy::many_single_char_names)]

use std::collections::BTreeMap;
use std::path::Path;

use spyres_next_engine::assembly::{AssemblyCtx, RowContributor};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::micro::{BatchKey, Provider};
use spyres_next_engine::physics::Physics;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{
    Derived, Layout, LayoutBuilder, State, StructVar, VarClass, ZoneVersions,
};
use spyres_next_engine::time::StageCoefficients;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_lab::json::Value;
use spyres_next_lab::ledger::{ExitStatus, Ledger, RunEnd, RunStart};
use spyres_next_num::{
    BlockTridiagonal, BlockTridiagonalSolver, CostCounters, Exact,
};
use spyres_next_toy::atm::ZeroNeutrino;
use spyres_next_toy::eos::ToyEos;
use spyres_next_toy::linear::BlockThomas;
use spyres_next_toy::mlt::Convection;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::opacity::ToyOpacity;
use spyres_next_toy::physics::{thermo_batch, StructureScratch, ToyStructure};
use spyres_next_toy::recipe::ToyConfig;

use crate::dd::two_diff;

/// The arms of the toy experiment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToyArm {
    /// `L` stored, difference in `f64`.
    Baseline,
    /// `L` stored, difference in double-double.
    Compensated,
    /// Increment stored beside `L`, link row condensed.
    Increment,
    /// `l = L - L0` stored.
    Correction,
    /// Baseline representation, floor-aware residual test.
    FloorStop,
}

impl ToyArm {
    fn parse(s: &str) -> Result<Self, String> {
        Ok(match s {
            "baseline" => Self::Baseline,
            "compensated" => Self::Compensated,
            "increment" => Self::Increment,
            "correction" => Self::Correction,
            "floor-stop" => Self::FloorStop,
            _ => return Err(format!("unknown toy arm {s}")),
        })
    }
}

/// One structure problem: start state and step.
struct Problem {
    start: State,
    dt: f64,
}

pub(crate) fn refresh(
    state: &State,
    d: &mut Derived,
    work: &mut CostCounters,
) -> Result<(), String> {
    let b = thermo_batch(state);
    let key = BatchKey::new(state.model_number, 0);
    Provider::<Exact>::eval_batch(&ToyEos, key, &b, &mut d.eos, &mut (), work)
        .map_err(|e| e.to_string())?;
    Provider::<Exact>::eval_batch(
        &ToyOpacity,
        key,
        &b,
        &mut d.kap,
        &mut (),
        work,
    )
    .map_err(|e| e.to_string())?;
    Provider::<Exact>::eval_batch(
        &ZeroNeutrino,
        key,
        &b,
        &mut d.neu,
        &mut (),
        work,
    )
    .map_err(|e| e.to_string())?;
    d.versions = ZoneVersions(vec![1; state.n_zones()]);
    Ok(())
}

/// Result of one solve.
#[derive(Debug, Clone, Default)]
struct SolveOut {
    /// Iteration at which the gold2 test passed (0: never within the cap).
    converged_at: usize,
    /// Per iteration: (mean |r|, max |r|, max scaled luminosity-row |r|,
    /// max relative correction).
    hist: Vec<(f64, f64, f64, f64)>,
    /// Per zone: largest scaled luminosity-row |r| over iterations 6..=12
    /// (fixed-length solves only).
    plateau: Vec<f64>,
}

fn gold2_tols(i: usize) -> (f64, f64) {
    if i < 5 {
        (1e-11, 1e-9)
    } else if i < 10 {
        (1e-10, 1e-8)
    } else {
        (1e-8, 1e-5)
    }
}

fn ulp(x: f64) -> f64 {
    let a = x.abs();
    if a == 0.0 {
        return f64::from_bits(1);
    }
    f64::from_bits(a.to_bits() + 1) - a
}

/// Solves one problem with `arm`. With `fixed`, runs exactly 12 iterations
/// and records the floor; otherwise stops at the gold2 test (cap 25).
#[allow(clippy::too_many_lines)]
fn solve(
    p: &Problem,
    conv: Convection,
    arm: ToyArm,
    fixed: bool,
) -> Result<SolveOut, String> {
    let mut work = CostCounters::default();
    let nz = p.start.n_zones();
    let mut phys = ToyStructure::new(conv);
    let mut d0 = Derived::default();
    refresh(&p.start, &mut d0, &mut work)?;
    Physics::<Exact>::prepare(&mut phys, &p.start, &d0, &mut work)
        .map_err(|e| e.to_string())?;
    let products = StepProducts::default();
    let mut trial = p.start.clone();
    RowContributor::<Exact>::prepare_structure(
        &mut phys, &p.start, &trial, &products, p.dt, &mut work,
    )
    .map_err(|e| e.to_string())?;
    let mut lb = LayoutBuilder::default();
    RowContributor::<Exact>::declare(&phys, &mut lb)
        .map_err(|e| e.to_string())?;
    let layout: Layout = lb.build(|n| n);
    let nb = layout.block_size();
    let ol = layout
        .offset(VarClass::Structure(StructVar::Lum))
        .ok_or("no L")?;
    // MESA energy-row weights: the toy row (L_k - L_in - dm S) / l_scale
    // times w_k = l_scale / dm_k * scal_k.
    let l_scale = p
        .start
        .lum
        .iter()
        .fold(0.0_f64, |a, l| a.max(l.abs()))
        .max(1e-6 * spyres_next_toy::consts::L_SUN);
    let e0 = &d0.eos.e.val;
    let e_int: f64 = (0..nz).map(|k| e0[k] * p.start.dm[k]).sum();
    let w: Vec<f64> = (0..nz)
        .map(|k| {
            let c: f64 = if k == 0 { 1e-6 } else { 1.0 };
            let scal =
                c.min(1e8 * e0[k] * p.start.dm[k] / e_int) * p.dt / e0[k];
            l_scale / p.start.dm[k] * scal
        })
        .collect();
    // Scaled derivative of the luminosity row in L_k (per erg s^-1).
    let a: Vec<f64> = w.iter().map(|wk| wk / l_scale).collect();
    let mut x = vec![0.0; nz * nb];
    layout.gather(&trial, &mut x).map_err(|e| e.to_string())?;
    let l0: Vec<f64> = p.start.lum.clone();
    let lp1 = |l: &[f64], k: usize| if k + 1 < nz { l[k + 1] } else { 0.0 };
    let fixed_diff: Vec<f64> = (0..nz).map(|k| l0[k] - lp1(&l0, k)).collect();
    let mut aux: Vec<f64> = match arm {
        ToyArm::Increment => fixed_diff.clone(),
        ToyArm::Correction => vec![0.0; nz],
        _ => Vec::new(),
    };
    let mut lin = BlockThomas;
    let mut jac = BlockTridiagonal::zeros(nz, nb);
    let mut derived = Derived::default();
    let mut scratch = StructureScratch::default();
    let stage = StageCoefficients::backward_euler();
    let history = vec![x.clone()];
    let mut out = SolveOut::default();
    let max_it = if fixed { 12 } else { 25 };
    let mut plateau = vec![0.0_f64; nz];
    for it in 1..=max_it {
        layout.scatter(&x, &mut trial).map_err(|e| e.to_string())?;
        if arm == ToyArm::Correction {
            for k in 0..nz {
                trial.lum[k] = l0[k] + aux[k];
                x[k * nb + ol] = trial.lum[k];
            }
        }
        refresh(&trial, &mut derived, &mut work)?;
        let ctx = AssemblyCtx {
            layout: &layout,
            start: &p.start,
            trial: &trial,
            derived: &derived,
            stage: &stage,
            history: &history,
            dt: p.dt,
            extras: &NoExtras,
            products: &products,
            zones: 0..nz,
            eliminated: &[],
        };
        RowContributor::<Exact>::prepare_iterate(
            &phys,
            &ctx,
            &mut scratch,
            &mut work,
        )
        .map_err(|e| e.to_string())?;
        let mut f = vec![0.0; nz * nb];
        RowContributor::<Exact>::residual(
            &phys,
            &ctx,
            &x,
            &mut f,
            &mut scratch,
            &mut work,
        )
        .map_err(|e| e.to_string())?;
        jac.clear();
        RowContributor::<Exact>::jacobian(
            &phys,
            &ctx,
            &x,
            &mut jac,
            &mut scratch,
            &mut work,
        )
        .map_err(|e| e.to_string())?;
        // Arm-specific luminosity difference, as a correction to the toy's
        // f64 difference (exact by Sterbenz where that applies).
        let lum = &trial.lum;
        let link: Vec<f64> = if arm == ToyArm::Increment {
            (0..nz).map(|k| (lum[k] - lp1(lum, k)) - aux[k]).collect()
        } else {
            Vec::new()
        };
        for k in 0..nz {
            let base = lum[k] - lp1(lum, k);
            let c = match arm {
                ToyArm::Baseline | ToyArm::FloorStop => 0.0,
                ToyArm::Compensated => {
                    let dd = two_diff(lum[k], lp1(lum, k));
                    (dd.hi - base) + dd.lo
                }
                ToyArm::Increment => aux[k] - base,
                ToyArm::Correction => {
                    let ln = if k + 1 < nz { aux[k + 1] } else { 0.0 };
                    (fixed_diff[k] + (aux[k] - ln)) - base
                }
            };
            f[k * nb + ol] += c / l_scale;
        }
        // MESA scaling of the luminosity row.
        for k in 0..nz {
            f[k * nb + ol] *= w[k];
            for j in 0..nb {
                let i = jac.index(k, ol, j);
                jac.lower[i] *= w[k];
                jac.diag[i] *= w[k];
                jac.upper[i] *= w[k];
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = f.iter().map(|v| v.abs()).sum::<f64>() / f.len() as f64;
        let mx = f.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let lmax = (0..nz).fold(0.0_f64, |m, k| m.max(f[k * nb + ol].abs()));
        if fixed && it >= 6 {
            for k in 0..nz {
                plateau[k] = plateau[k].max(f[k * nb + ol].abs());
            }
        }
        let (tn, tm) = gold2_tols(it);
        let pass = if arm == ToyArm::FloorStop {
            // Per-zone allowance: twice the luminosity-quantisation floor
            // of the zone's luminosity row.
            let mut excess = 0.0;
            let mut ok = true;
            for k in 0..nz {
                for j in 0..nb {
                    let r = f[k * nb + j].abs();
                    let fl = if j == ol {
                        a[k] * (ulp(lum[k]) + ulp(lp1(lum, k)))
                    } else {
                        0.0
                    };
                    if r > tm.max(fl) {
                        ok = false;
                    }
                    excess += (r - fl).max(0.0);
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let en = excess / f.len() as f64;
            ok && en <= tn
        } else {
            mean <= tn && mx <= tm
        };
        let mut rhs: Vec<f64> = f.iter().map(|v| -v).collect();
        if arm == ToyArm::Increment {
            for k in 0..nz {
                rhs[k * nb + ol] -= a[k] * link[k];
            }
        }
        let fac = lin.factor(&jac, &mut work).map_err(|e| e.to_string())?;
        lin.solve(&fac, &mut rhs, &mut work)
            .map_err(|e| e.to_string())?;
        let mut rel = 0.0_f64;
        for k in 0..nz {
            for j in 0..nb {
                let v = rhs[k * nb + j];
                let s = if j == ol { lum[k].abs().max(1.0) } else { 1.0 };
                rel = rel.max((v / s).abs());
            }
        }
        out.hist.push((mean, mx, lmax, rel));
        if !fixed && pass {
            out.converged_at = it;
            break;
        }
        // Trust region as the toy's (0.5 in the logarithms).
        let big = (0..nz * nb)
            .filter(|i| i % nb != ol)
            .fold(0.0_f64, |m, i| m.max(rhs[i].abs()));
        let fr = if big > 0.5 { 0.5 / big } else { 1.0 };
        let dl: Vec<f64> = (0..nz).map(|k| fr * rhs[k * nb + ol]).collect();
        for (i, xi) in x.iter_mut().enumerate() {
            if arm == ToyArm::Correction && i % nb == ol {
                continue;
            }
            *xi += fr * rhs[i];
        }
        match arm {
            ToyArm::Increment => {
                for k in 0..nz {
                    let dn = if k + 1 < nz { dl[k + 1] } else { 0.0 };
                    aux[k] += (dl[k] - dn) + fr * link[k];
                }
            }
            ToyArm::Correction => {
                for k in 0..nz {
                    aux[k] += dl[k];
                }
            }
            _ => {}
        }
    }
    out.plateau = plateau;
    Ok(out)
}

/// Evolves a toy star with the baseline recipe and returns every
/// `every`-th accepted state (up to `n`) as a structure problem.
fn problems(
    cfg: &ToyConfig,
    every: u64,
    n: usize,
) -> Result<Vec<Problem>, String> {
    let start = zams_model::<Exact>(cfg).map_err(|e| e.to_string())?;
    let mut engine = Engine::new(
        cfg.components::<Exact>(false),
        NoExtras,
        start.state,
        cfg.engine_settings().map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    while out.len() < n {
        match engine.step().map_err(|e| e.to_string())? {
            StepOutcome::Accepted { .. } => {}
            StepOutcome::Terminated { .. } => break,
        }
        let s = engine.state();
        if s.model_number % every == 0 {
            out.push(Problem {
                start: s.clone(),
                dt: s.dt,
            });
        }
        if s.model_number > 20_000 {
            break;
        }
    }
    Ok(out)
}

fn fv(x: f64) -> Value {
    if x.is_finite() {
        Value::Float(x)
    } else {
        Value::Null
    }
}

#[allow(clippy::cast_precision_loss)]
fn ratio(a: usize, b: usize) -> f64 {
    a as f64 / b.max(1) as f64
}

/// `lum-exp toy`: one arm over the toy states, logged as one run.
///
/// # Errors
///
/// Returns a message on a ledger, evolution or solve failure.
#[allow(clippy::too_many_lines)]
pub fn cmd_toy(
    ledger: &Path,
    hash: &str,
    exp: &str,
    arm_name: &str,
    mass: f64,
    every: u64,
    states: usize,
) -> Result<(), String> {
    let arm = ToyArm::parse(arm_name)?;
    let ledger = Ledger::new(ledger);
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let mut recipe = BTreeMap::new();
    recipe.insert(
        "kind".to_owned(),
        Value::from(
            "toy-star structure solves, MESA energy-row scaling, gold2",
        ),
    );
    recipe.insert("mass_msun".to_owned(), fv(mass));
    recipe.insert(
        "every".to_owned(),
        Value::Int(i64::try_from(every).unwrap_or(0)),
    );
    recipe.insert(
        "states".to_owned(),
        Value::Int(i64::try_from(states).unwrap_or(0)),
    );
    recipe.insert("loadavg".to_owned(), Value::from(load.trim()));
    let st = RunStart::begin(exp, hash, arm_name, Value::Object(recipe));
    ledger.start_run(&st).map_err(|e| e.to_string())?;
    let result = (|| -> Result<BTreeMap<String, Value>, String> {
        let cfg = ToyConfig::baseline(mass);
        let probs = problems(&cfg, every, states)?;
        let (mut iters, mut n_conv, mut stalled) = (0usize, 0usize, 0usize);
        let mut fmax = 0.0_f64;
        let mut zones_all: Vec<f64> = Vec::new();
        let mut rows = Vec::new();
        for p in &probs {
            let g = solve(p, cfg.conv, arm, false)?;
            let fx = solve(p, cfg.conv, arm, true)?;
            if g.converged_at > 0 {
                n_conv += 1;
                iters += g.converged_at;
            }
            if g.converged_at == 0 || g.converged_at >= 10 {
                stalled += 1;
            }
            let f9 = ratio(
                fx.plateau.iter().filter(|v| **v <= 1e-9).count(),
                fx.plateau.len(),
            );
            let pm = fx.plateau.iter().fold(0.0_f64, |a, b| a.max(*b));
            fmax = fmax.max(pm);
            zones_all.extend_from_slice(&fx.plateau);
            let first_small =
                g.hist.iter().position(|h| h.3 < 1e-10).map_or(0, |i| i + 1);
            println!(
                "{arm_name:<12} model {:>5} nz {:>4} dt {:.3e} s: gold2 at iter {:>2}; floor max {:.2e} frac<=1e-9 {:.4}; max-resid by iter {}; first iter with rel corr < 1e-10: {}",
                p.start.model_number,
                p.start.n_zones(),
                p.dt,
                g.converged_at,
                pm,
                f9,
                g.hist.iter().map(|h| format!("{:.1e}", h.1)).collect::<Vec<_>>().join(" "),
                first_small
            );
            rows.push(Value::Object(
                [
                    (
                        "model",
                        Value::Int(
                            i64::try_from(p.start.model_number).unwrap_or(0),
                        ),
                    ),
                    (
                        "nz",
                        Value::Int(
                            i64::try_from(p.start.n_zones()).unwrap_or(0),
                        ),
                    ),
                    ("dt_s", fv(p.dt)),
                    (
                        "gold2_iteration",
                        Value::Int(i64::try_from(g.converged_at).unwrap_or(0)),
                    ),
                    ("floor_max", fv(pm)),
                    ("floor_frac_le_1e9", fv(f9)),
                ]
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect(),
            ));
        }
        zones_all.sort_by(f64::total_cmp);
        let all9 = ratio(
            zones_all.iter().filter(|v| **v <= 1e-9).count(),
            zones_all.len(),
        );
        let mean_it = ratio(iters, n_conv);
        let mut m = BTreeMap::new();
        m.insert("iters_mean".to_owned(), fv(mean_it));
        m.insert("stalled_frac".to_owned(), fv(ratio(stalled, probs.len())));
        m.insert("floor_frac_le_1e9".to_owned(), fv(all9));
        m.insert("floor_max".to_owned(), fv(fmax));
        m.insert(
            "floor_median".to_owned(),
            fv(zones_all
                .get(zones_all.len() / 2)
                .copied()
                .unwrap_or(f64::NAN)),
        );
        m.insert("detail".to_owned(), Value::Array(rows));
        println!(
            "{arm_name}: {} solves, gold2 met in {n_conv}, mean iterations {mean_it:.2}, stalled {stalled}; zones with floor <= 1e-9: {all9:.4}; floor max {fmax:.2e}",
            probs.len()
        );
        Ok(m)
    })();
    match result {
        Ok(m) => ledger
            .finish_run(&RunEnd::finish(&st, ExitStatus::Ok, None, m))
            .map_err(|e| e.to_string()),
        Err(e) => {
            let _ = ledger.finish_run(&RunEnd::finish(
                &st,
                ExitStatus::Failed,
                None,
                BTreeMap::new(),
            ));
            Err(e)
        }
    }
}
