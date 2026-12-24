// SPDX-License-Identifier: GPL-3.0-or-later
//! Structure-only replay of captured frozen-engine solver calls, for the
//! luminosity-representation arms of `#2224`.
//!
//! **What is replayed.** A captured call gives the start state `x0`, the
//! frozen residual `r0` at it (MESA's scaled residuals) and the scaled
//! Jacobian of iteration 1. The replay keeps the four structure rows and
//! unknowns (`lnd`, `lnT`, `lnR`, `L`; species held at their start
//! values, which removes the near-singular composition coupling, A11) and
//! defines the model residual
//!
//! `F(x) = r0 + J (x - x0) / x_scale`,
//!
//! except that in the energy row (`dlnE_dt`) the luminosity columns are
//! replaced by the term MESA evaluates, `-scal_k ((L_k - L_{k+1}) / dm_k
//! - q0_k)`, with `scal_k = -a_k dm_k` and `a_k` the unscaled derivative
//! of the row in `L_k`. Each arm evaluates the luminosity difference the
//! way an engine with that representation would, in `f64`; everything
//! else is summed in double-double, so the only rounding in a replayed
//! residual is that of the representation and of the arm's own
//! difference. The exact solution `x*` of the model is computed in
//! double-double; it is generic (not representable), as a real solution
//! is.
//!
//! **What is not replayed.** The nonlinear dependence of the rows (the
//! model is linear, so Newton reaches the floor in one or two
//! iterations: iteration counts here say nothing about real solves), the
//! rounding of the non-luminosity terms of the energy row (bounded
//! separately with `eps_nuc` from `AUX`), and the species.
// Prototype replay code of `p-lum-2224-v1`, kept as measured.
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::doc_markdown,
    clippy::doc_lazy_continuation,
    clippy::single_match_else,
    clippy::map_unwrap_or,
    clippy::match_like_matches_macro
)]

use std::collections::BTreeMap;
use std::path::Path;

use spyres_next_capture::stepdump::FrozenJacobian;
use spyres_next_capture::Capture;
use spyres_next_num::{BlockTridiagonal, BlockTridiagonalSolver, CostCounters};
use spyres_next_toy::linear::BlockThomas;

use crate::dd::{two_diff, two_prod, Dd};

/// Unit roundoff of `f64` (`2^-53`).
pub const U: f64 = 1.0 / 9_007_199_254_740_992.0;

/// Number of structure unknowns replayed.
pub const NV: usize = 4;

/// The luminosity representations replayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm {
    /// `L_k` stored in `f64`, difference in `f64` (frozen form).
    Baseline,
    /// `L_k` stored in `f64`, difference in double-double.
    Compensated,
    /// Increment `dL_k` stored beside `L_k`, link row condensed.
    Increment,
    /// Increment carried explicitly with its link row (block size 5).
    IncrementBlock,
    /// `l_k = L_k - L0_k` stored, fixed part `L0_k - L0_{k+1}` once.
    Correction,
}

impl Arm {
    /// All arms, in report order.
    pub const ALL: [Arm; 5] = [
        Arm::Baseline,
        Arm::Compensated,
        Arm::Increment,
        Arm::IncrementBlock,
        Arm::Correction,
    ];

    /// Ledger arm name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Arm::Baseline => "baseline",
            Arm::Compensated => "compensated",
            Arm::Increment => "increment",
            Arm::IncrementBlock => "increment-block",
            Arm::Correction => "correction",
        }
    }
}

/// The structure-only system of one captured call.
#[derive(Debug, Clone)]
pub struct System {
    /// Zones.
    pub nz: usize,
    /// Energy-row slot.
    pub e: usize,
    /// Luminosity slot.
    pub jl: usize,
    /// Slot names (frozen order).
    pub vars: Vec<String>,
    /// Start state, frozen slot order (`[k][j]`).
    pub x0: Vec<[f64; NV]>,
    /// `x_scale`, `max(|x0|, 1)`.
    pub xs: Vec<[f64; NV]>,
    /// Cell masses (g).
    pub dm: Vec<f64>,
    /// Residual at `x0` (`[k][i]`).
    pub r0: Vec<[f64; NV]>,
    /// Scaled Jacobian blocks, row-major `[k][i][j]`.
    pub jlo: Vec<[[f64; NV]; NV]>,
    /// Diagonal blocks.
    pub jdi: Vec<[[f64; NV]; NV]>,
    /// Upper blocks.
    pub jup: Vec<[[f64; NV]; NV]>,
    /// Unscaled `d F_e,k / d L_k`.
    pub a: Vec<f64>,
    /// Largest relative mismatch of `-d F_e,k / d L_{k+1}` against `a_k`.
    pub a_mismatch: f64,
    /// `eps_nuc` (erg g^-1 s^-1) from `AUX`.
    pub eps_nuc: Vec<f64>,
    /// Model number and dt of the call.
    pub model: u64,
    /// Step (s).
    pub dt: f64,
}

fn block(jac: &FrozenJacobian, v: &[f64], k: usize) -> [[f64; NV]; NV] {
    let mut b = [[0.0; NV]; NV];
    for (i, row) in b.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = v[jac.index(k, i, j)];
        }
    }
    b
}

impl System {
    /// Loads the first snapshot of `dir` with the Jacobian of iteration
    /// `iter`.
    ///
    /// # Errors
    ///
    /// Returns a message when the capture lacks what the replay needs.
    pub fn load(dir: &Path, iter: usize) -> Result<Self, String> {
        let cap = Capture::open(dir).map_err(|e| e.to_string())?;
        let entry = cap
            .manifest
            .snapshots
            .iter()
            .find(|s| !s.jacobian_iterations.is_empty())
            .ok_or("no snapshot with a Jacobian")?;
        let snap = cap
            .snapshot(entry.star, entry.model, entry.call)
            .map_err(|e| e.to_string())?;
        let names = snap.names;
        let zones = snap.call.zones.as_ref().ok_or("no zone records")?;
        let jac = snap
            .call
            .iteration(iter)
            .and_then(|it| it.jacobian.as_ref())
            .ok_or("no Jacobian at that iteration")?;
        let nz = zones.nz;
        let nvh = names.nvar_hydro;
        if nvh != NV {
            return Err(format!("nvar_hydro {nvh}, replay needs {NV}"));
        }
        let width = nvh + names.species;
        let nvar = names.variables.len();
        let e = names
            .equations
            .iter()
            .position(|q| q == "dlnE_dt")
            .ok_or("no dlnE_dt equation")?;
        let jl = names
            .variables
            .iter()
            .position(|q| q == "L")
            .ok_or("no L variable")?;
        if e >= NV || jl >= NV {
            return Err("energy row or L outside the structure block".into());
        }
        let mut x0 = vec![[0.0; NV]; nz];
        let mut xs = vec![[1.0; NV]; nz];
        let mut r0 = vec![[0.0; NV]; nz];
        for k in 0..nz {
            for j in 0..NV {
                let v = zones.state[k * width + j];
                x0[k][j] = v;
                xs[k][j] = v.abs().max(1.0);
                r0[k][j] = zones.equ[k * nvar + j];
            }
        }
        let (mut jlo, mut jdi, mut jup) = (
            vec![[[0.0; NV]; NV]; nz],
            vec![[[0.0; NV]; NV]; nz],
            vec![[[0.0; NV]; NV]; nz],
        );
        for k in 0..nz {
            jdi[k] = block(jac, &jac.diag, k);
            if k > 0 {
                jlo[k] = block(jac, &jac.lower, k);
            }
            if k + 1 < nz {
                jup[k] = block(jac, &jac.upper, k);
            }
        }
        let mut a = vec![0.0; nz];
        let mut mism = 0.0_f64;
        for k in 0..nz {
            a[k] = jdi[k][e][jl] / xs[k][jl];
            if k + 1 < nz {
                let b = -jup[k][e][jl] / xs[k + 1][jl];
                if a[k] != 0.0 {
                    mism = mism.max(((b - a[k]) / a[k]).abs());
                }
            }
        }
        let aux = snap.aux().map_err(|e| e.to_string())?;
        Ok(Self {
            nz,
            e,
            jl,
            vars: names.variables[..NV].to_vec(),
            x0,
            xs,
            dm: zones.dm.clone(),
            r0,
            jlo,
            jdi,
            jup,
            a,
            a_mismatch: mism,
            eps_nuc: aux.eps_nuc.clone(),
            model: snap.call.model,
            dt: snap.call.dt,
        })
    }

    /// The structure matrix (block size 4) in the engine's column-major
    /// block layout.
    #[must_use]
    pub fn matrix(&self) -> BlockTridiagonal {
        let mut m = BlockTridiagonal::zeros(self.nz, NV);
        for k in 0..self.nz {
            for i in 0..NV {
                for j in 0..NV {
                    let idx = m.index(k, i, j);
                    m.lower[idx] = self.jlo[k][i][j];
                    m.diag[idx] = self.jdi[k][i][j];
                    m.upper[idx] = self.jup[k][i][j];
                }
            }
        }
        m
    }

    /// The block-5 matrix of the explicit increment arm: unknown 4 is
    /// `dL_k / x_scale(L_k)`, row 4 the link `(L_k - L_{k+1} - dL_k) /
    /// x_scale(L_k)`, and the energy row reads `dL_k` instead of `L`.
    #[must_use]
    pub fn matrix5(&self) -> BlockTridiagonal {
        let n = NV + 1;
        let mut m = BlockTridiagonal::zeros(self.nz, n);
        let (e, jl) = (self.e, self.jl);
        for k in 0..self.nz {
            for i in 0..NV {
                for j in 0..NV {
                    let idx = m.index(k, i, j);
                    m.lower[idx] = self.jlo[k][i][j];
                    m.diag[idx] = self.jdi[k][i][j];
                    m.upper[idx] = self.jup[k][i][j];
                }
            }
            let ie = m.index(k, e, jl);
            m.diag[ie] = 0.0;
            m.upper[ie] = 0.0;
            {
                let ix = m.index(k, e, NV);
                m.diag[ix] = self.a[k] * self.xs[k][jl];
            }
            {
                let ix = m.index(k, NV, jl);
                m.diag[ix] = 1.0;
            }
            if k + 1 < self.nz {
                {
                    let ix = m.index(k, NV, jl);
                    m.upper[ix] = -self.xs[k + 1][jl] / self.xs[k][jl];
                }
            }
            {
                let ix = m.index(k, NV, NV);
                m.diag[ix] = -1.0;
            }
        }
        m
    }

    fn l_at(&self, k: usize) -> f64 {
        self.x0[k][self.jl]
    }

    /// Exact start difference `(L0_k - L0_{k+1}) / dm_k`.
    fn q0(&self, k: usize) -> Dd {
        let lp1 = if k + 1 < self.nz {
            self.l_at(k + 1)
        } else {
            0.0
        };
        two_diff(self.l_at(k), lp1).div_f64(self.dm[k])
    }

    /// Model residual for unknowns `delta(k, j)` (scaled change from `x0`,
    /// double-double) and energy-row luminosity quotients `q[k]` (`(L_k -
    /// L_{k+1}) / dm_k` as the arm evaluates it).
    fn residual(
        &self,
        delta: &dyn Fn(usize, usize) -> Dd,
        q: &[Dd],
    ) -> Vec<[Dd; NV]> {
        let (e, jl) = (self.e, self.jl);
        let mut f = vec![[Dd::default(); NV]; self.nz];
        for k in 0..self.nz {
            for i in 0..NV {
                let mut s = Dd::from(self.r0[k][i]);
                for j in 0..NV {
                    let skip_l = i == e && j == jl;
                    if k > 0 && self.jlo[k][i][j] != 0.0 {
                        s = s + delta(k - 1, j) * self.jlo[k][i][j];
                    }
                    if !skip_l {
                        s = s + delta(k, j) * self.jdi[k][i][j];
                    }
                    if k + 1 < self.nz && !skip_l && self.jup[k][i][j] != 0.0 {
                        s = s + delta(k + 1, j) * self.jup[k][i][j];
                    }
                }
                if i == e {
                    // -scal (q - q0) with scal = -a dm.
                    let t = (q[k] - self.q0(k)) * (self.a[k] * self.dm[k]);
                    s = s + t;
                }
                f[k][i] = s;
            }
        }
        f
    }

    /// Exact (double-double) solution of the model.
    ///
    /// # Errors
    ///
    /// Returns a message when the factorization fails.
    pub fn exact_solution(&self) -> Result<(Vec<[Dd; NV]>, f64), String> {
        let m = self.matrix();
        let mut lin = BlockThomas;
        let mut work = CostCounters::default();
        let fac = lin.factor(&m, &mut work).map_err(|e| e.to_string())?;
        let mut x: Vec<[Dd; NV]> = self
            .x0
            .iter()
            .map(|r| {
                [
                    Dd::from(r[0]),
                    Dd::from(r[1]),
                    Dd::from(r[2]),
                    Dd::from(r[3]),
                ]
            })
            .collect();
        let mut last = f64::INFINITY;
        for _ in 0..8 {
            let delta = |k: usize, j: usize| {
                (x[k][j] - Dd::from(self.x0[k][j])).div_f64(self.xs[k][j])
            };
            let q: Vec<Dd> = (0..self.nz)
                .map(|k| {
                    let lp1 = if k + 1 < self.nz {
                        x[k + 1][self.jl]
                    } else {
                        Dd::default()
                    };
                    (x[k][self.jl] - lp1).div_f64(self.dm[k])
                })
                .collect();
            let f = self.residual(&delta, &q);
            last = f
                .iter()
                .flat_map(|r| r.iter())
                .fold(0.0_f64, |a, v| a.max(v.to_f64().abs()));
            let mut rhs: Vec<f64> = f
                .iter()
                .flat_map(|r| r.iter().map(|v| -v.to_f64()))
                .collect();
            lin.solve(&fac, &mut rhs, &mut work)
                .map_err(|e| e.to_string())?;
            for k in 0..self.nz {
                for j in 0..NV {
                    x[k][j] =
                        x[k][j] + two_prod(self.xs[k][j], rhs[k * NV + j]);
                }
            }
        }
        Ok((x, last))
    }
}

/// Per-zone results of one arm.
#[derive(Debug, Clone, Default)]
pub struct ArmResult {
    /// `|F|` per iteration (`[iter][k][i]`), iteration 0 = start.
    pub history: Vec<Vec<[f64; NV]>>,
    /// Link-row residual `|C_k| / x_scale` at the last iteration (increment
    /// arms).
    pub link_max: f64,
    /// Plateau per zone and row (max over iterations 3..=8).
    pub plateau: Vec<[f64; NV]>,
    /// Worst-case energy-row bound per zone.
    pub bound: Vec<f64>,
}

/// Runs `iters` Newton iterations of `arm` from `x0` on the model.
///
/// # Errors
///
/// Returns a message when a factorization or solve fails.
#[allow(clippy::too_many_lines)]
pub fn run_arm(
    sys: &System,
    exact: &[[Dd; NV]],
    arm: Arm,
    iters: usize,
) -> Result<ArmResult, String> {
    let nz = sys.nz;
    let (e, jl) = (sys.e, sys.jl);
    let mut lin = BlockThomas;
    let mut work = CostCounters::default();
    let m4 = sys.matrix();
    let m5 = sys.matrix5();
    let fac4 = lin.factor(&m4, &mut work).map_err(|e| e.to_string())?;
    let fac5 = lin.factor(&m5, &mut work).map_err(|e| e.to_string())?;
    let mut x = sys.x0.clone();
    let lp1 = |x: &Vec<[f64; NV]>, k: usize| {
        if k + 1 < nz {
            x[k + 1][jl]
        } else {
            0.0
        }
    };
    // Increment (dL) or correction (l) store.
    let mut aux: Vec<f64> = match arm {
        Arm::Increment | Arm::IncrementBlock => {
            (0..nz).map(|k| x[k][jl] - lp1(&x, k)).collect()
        }
        Arm::Correction => vec![0.0; nz],
        _ => Vec::new(),
    };
    let fixed: Vec<f64> =
        (0..nz).map(|k| sys.x0[k][jl] - lp1(&sys.x0, k)).collect();
    let mut out = ArmResult::default();
    for it in 0..=iters {
        // Energy-row quotient as the arm evaluates it.
        let q: Vec<Dd> = (0..nz)
            .map(|k| match arm {
                Arm::Baseline => Dd::from((x[k][jl] - lp1(&x, k)) / sys.dm[k]),
                Arm::Compensated => {
                    two_diff(x[k][jl], lp1(&x, k)).div_f64(sys.dm[k])
                }
                Arm::Increment | Arm::IncrementBlock => {
                    Dd::from(aux[k] / sys.dm[k])
                }
                Arm::Correction => {
                    let lnext = if k + 1 < nz { aux[k + 1] } else { 0.0 };
                    Dd::from((fixed[k] + (aux[k] - lnext)) / sys.dm[k])
                }
            })
            .collect();
        let xr = &x;
        let delta = |k: usize, j: usize| {
            two_diff(xr[k][j], sys.x0[k][j]).div_f64(sys.xs[k][j])
        };
        let f = sys.residual(&delta, &q);
        out.history.push(
            f.iter()
                .map(|r| {
                    [
                        r[0].to_f64().abs(),
                        r[1].to_f64().abs(),
                        r[2].to_f64().abs(),
                        r[3].to_f64().abs(),
                    ]
                })
                .collect(),
        );
        let link: Vec<f64> = match arm {
            Arm::Increment | Arm::IncrementBlock => {
                (0..nz).map(|k| (x[k][jl] - lp1(&x, k)) - aux[k]).collect()
            }
            _ => Vec::new(),
        };
        if !link.is_empty() {
            out.link_max = (0..nz)
                .fold(0.0_f64, |a, k| a.max((link[k] / sys.xs[k][jl]).abs()));
        }
        if it == iters {
            break;
        }
        match arm {
            Arm::IncrementBlock => {
                let n = NV + 1;
                let mut rhs = vec![0.0; nz * n];
                for k in 0..nz {
                    for i in 0..NV {
                        rhs[k * n + i] = -f[k][i].to_f64();
                    }
                    rhs[k * n + NV] = -link[k] / sys.xs[k][jl];
                }
                lin.solve(&fac5, &mut rhs, &mut work)
                    .map_err(|e| e.to_string())?;
                for k in 0..nz {
                    for j in 0..NV {
                        x[k][j] += sys.xs[k][j] * rhs[k * n + j];
                    }
                    aux[k] += sys.xs[k][jl] * rhs[k * n + NV];
                }
            }
            _ => {
                let mut rhs = vec![0.0; nz * NV];
                for k in 0..nz {
                    for i in 0..NV {
                        let mut v = f[k][i];
                        if i == e && arm == Arm::Increment {
                            // Condensed right-hand side: E + a C.
                            v = v + two_prod(sys.a[k], link[k]);
                        }
                        rhs[k * NV + i] = -v.to_f64();
                    }
                }
                lin.solve(&fac4, &mut rhs, &mut work)
                    .map_err(|e| e.to_string())?;
                let dl: Vec<f64> =
                    (0..nz).map(|k| sys.xs[k][jl] * rhs[k * NV + jl]).collect();
                for k in 0..nz {
                    for j in 0..NV {
                        if j == jl && arm == Arm::Correction {
                            continue;
                        }
                        x[k][j] += sys.xs[k][j] * rhs[k * NV + j];
                    }
                }
                match arm {
                    Arm::Increment => {
                        for k in 0..nz {
                            let dnext =
                                if k + 1 < nz { dl[k + 1] } else { 0.0 };
                            aux[k] += (dl[k] - dnext) + link[k];
                        }
                    }
                    Arm::Correction => {
                        for k in 0..nz {
                            aux[k] += dl[k];
                            x[k][jl] = sys.x0[k][jl] + aux[k];
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let lo = 3.min(iters);
    out.plateau = (0..nz)
        .map(|k| {
            let mut p = [0.0_f64; NV];
            for h in &out.history[lo..] {
                for i in 0..NV {
                    p[i] = p[i].max(h[k][i]);
                }
            }
            p
        })
        .collect();
    out.bound = (0..nz).map(|k| energy_bound(sys, exact, arm, k)).collect();
    Ok(out)
}

fn ulp(x: f64) -> f64 {
    let a = x.abs();
    if a == 0.0 {
        return f64::from_bits(1);
    }
    f64::from_bits(a.to_bits() + 1) - a
}

/// Worst-case energy-row floor of zone `k` under `arm`: the luminosity
/// representation, the division by `dm`, the other structure columns,
/// and a bound on the rounding of the source terms (four roundings of
/// the larger of `|eps_nuc|` and `|dL / dm|`).
#[must_use]
pub fn energy_bound(
    sys: &System,
    exact: &[[Dd; NV]],
    arm: Arm,
    k: usize,
) -> f64 {
    let (e, jl) = (sys.e, sys.jl);
    let nz = sys.nz;
    let a = sys.a[k].abs();
    let lk = exact[k][jl];
    let lp = if k + 1 < nz {
        exact[k + 1][jl]
    } else {
        Dd::default()
    };
    let dl = (lk - lp).to_f64();
    let lrep = match arm {
        Arm::Baseline | Arm::Compensated => {
            a * 0.5
                * (ulp(lk.to_f64())
                    + if k + 1 < nz { ulp(lp.to_f64()) } else { 0.0 })
        }
        Arm::Increment | Arm::IncrementBlock => a * 0.5 * ulp(dl),
        Arm::Correction => {
            let l0 = |i: usize| sys.x0[i][jl];
            let lk_c = (lk - Dd::from(l0(k))).to_f64();
            let lp_c = if k + 1 < nz {
                (lp - Dd::from(l0(k + 1))).to_f64()
            } else {
                0.0
            };
            a * 0.5 * (ulp(lk_c) + ulp(lp_c) + ulp(dl))
        }
    };
    let div = a * U * dl.abs();
    let src = 4.0 * U * a * (sys.dm[k] * sys.eps_nuc[k].abs()).max(dl.abs());
    let mut other = 0.0;
    for j in 0..NV {
        if j == jl {
            continue;
        }
        other += sys.jdi[k][e][j].abs();
        if k > 0 {
            other += sys.jlo[k][e][j].abs();
        }
        if k + 1 < nz {
            other += sys.jup[k][e][j].abs();
        }
    }
    lrep + div + src + U * other
}

/// Per-row quantisation bound of zone `k`, split by column (`[row][col]`):
/// `2^-53 (|L| + |D| + |U|)` of the scaled Jacobian (a relative ulp of at
/// most `2^-53` of `x_scale` for every structure unknown).
#[must_use]
pub fn column_bounds(sys: &System, k: usize) -> [[f64; NV]; NV] {
    let mut b = [[0.0; NV]; NV];
    for i in 0..NV {
        for j in 0..NV {
            let mut s = sys.jdi[k][i][j].abs();
            if k > 0 {
                s += sys.jlo[k][i][j].abs();
            }
            if k + 1 < sys.nz {
                s += sys.jup[k][i][j].abs();
            }
            b[i][j] = U * s;
        }
    }
    b
}

/// The frozen engine's own `RESID` records of the first call in a step
/// dump: per iteration `(iter, residual norm, max residual, zone, eq)`.
///
/// # Errors
///
/// Returns a message on I/O failure.
#[allow(clippy::type_complexity)]
pub fn frozen_resid(
    path: &Path,
) -> Result<
    (
        BTreeMap<(u64, usize), Vec<(usize, f64, f64, usize, usize)>>,
        usize,
    ),
    String,
> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let h = |s: &str| {
        u64::from_str_radix(s, 16)
            .map(f64::from_bits)
            .unwrap_or(f64::NAN)
    };
    let mut out: BTreeMap<(u64, usize), Vec<_>> = BTreeMap::new();
    let mut calls: BTreeMap<u64, usize> = BTreeMap::new();
    let mut energy_eq = 0;
    for line in text.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.first() {
            Some(&"EQNAMES") => {
                if let Some(p) = t.iter().skip(3).position(|q| *q == "dlnE_dt")
                {
                    energy_eq = p + 1;
                }
            }
            Some(&"CALL") if t.len() > 2 => {
                let m: u64 = t[2].parse().unwrap_or(0);
                *calls.entry(m).or_insert(0) += 1;
            }
            Some(&"RESID") if t.len() >= 9 => {
                let m: u64 = t[2].parse().unwrap_or(0);
                let c = *calls.get(&m).unwrap_or(&1);
                out.entry((m, c)).or_default().push((
                    t[3].parse().unwrap_or(0),
                    h(t[5]).abs(),
                    h(t[6]).abs(),
                    t[7].parse().unwrap_or(0),
                    t[8].parse().unwrap_or(0),
                ));
            }
            _ => {}
        }
    }
    Ok((out, energy_eq))
}
