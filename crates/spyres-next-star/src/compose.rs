// SPDX-License-Identifier: GPL-3.0-or-later
//! Coupled burning and mixing of the composition over one step.
//!
//! With the structure (`rho`, `T`, `r`) held at the start of the step, the
//! molar abundances `Y_{i,k}` (mol g^-1) of every cell `k` obey
//!
//! `dY_k/dt = f(Y_k; rho_k, T_k) + (F_{k+1} - F_k) / dm_k`,
//! `F_k = a_k (Y_{k-1} - Y_k)`, `a_k = (4 pi r_k^2 rho_k)^2 D_k / dm_bar_k`,
//!
//! where `f` is the network's `dY/dt` and `F_k` the diffusive mass flux of
//! species across face `k` (same `a_k` as [`crate::mixing`]). One backward
//! Euler step over `dt` gives a nonlinear system whose Jacobian is block
//! tridiagonal: `I (1 + lo_k + up_k) - dt J_k` on the diagonal (`J_k` the
//! network Jacobian) and `-lo_k I`, `-up_k I` off it, with `lo_k = a_k dt /
//! dm_k` and `up_k = a_{k+1} dt / dm_k`. It is solved by Newton's method
//! with a block Thomas elimination (8 x 8 blocks) and a positivity line
//! search.
//!
//! Why coupled: inside a convective core the mixing time (hours) is far
//! shorter than the step, so the core burns as one well-mixed body. Burning
//! each cell alone for the whole step and mixing afterwards lets short-lived
//! species (`he3`, and `c12`, `n14` near CN equilibrium) relax towards each
//! cell's own equilibrium first; on the first step of a 1.5 Msun ZAMS model
//! this left central `he3` 2.4% off the coupled answer and `log L_nuc`
//! 3e-3 dex high.
//!
//! The rates are evaluated at a prediction of the end-of-step `rho`, `T`
//! (backward Euler wants end-of-step rates): linear extrapolation in time
//! of `ln rho` and `ln T` from the previous step's start state,
//! `ln T_pred = ln T + (ln T - ln T_prev) dt / (t - t_prev)`, cell by cell
//! on the (fixed) mesh. With start-of-step rates the core burned too slowly
//! while it contracted and heated after CN equilibrium (at 15 to 20 times
//! `dln T` per step for `c12(p,g)`), and consumed 15% less hydrogen per
//! unit of nuclear energy than the structure released in those steps.
//!
//! Simplification (listed in [`crate::MISSING`]): the predicted, not the
//! solved, end-of-step `rho`, `T`; MESA solves composition and structure in
//! one Newton system.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use spyres_next_engine::error::{EngineError, LinearError, SolveError};
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_net::provider::NetWorkspace as Workspace;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_num::{CostCounters, MathPolicy, WorkEvent};

use crate::dense::{lu_factor_n, lu_solve_n};
use crate::physics::abar_zbar;
use crate::snap::{Reader, Writer};
use crate::species::{A, H1, HE4, N_SPECIES};
use crate::xa_limits::{Rejection, XaLimits};

/// One zone chunk's network workspace, shared with the pool's workers.
type ChunkWs = Arc<Mutex<(Workspace, ZoneNet)>>;

/// One composition iteration's network results per zone, kept for reuse
/// by the next iteration (`#2228`).
struct NetMemo {
    /// Molar abundances the network was evaluated at.
    y: Arc<Vec<[f64; N]>>,
    /// `dY/dt` (mol g^-1 s^-1).
    dydt: Vec<[f64; N]>,
    /// Column-major `d(dY_i/dt)/dY_j` (s^-1).
    jac: Vec<[f64; N * N]>,
}

/// Zones per parallel chunk of the network loop.
const CHUNK: usize = 16;

const N: usize = N_SPECIES;

/// `(age, ln rho, ln T)` of a step's start state.
type StartState = (f64, Vec<f64>, Vec<f64>);

/// Network state reused across steps.
#[derive(Debug)]
pub struct Composer {
    net: Arc<CompiledNetwork>,
    /// One network workspace per zone chunk ([`CHUNK`]).
    ws: Mutex<Vec<ChunkWs>>,
    /// Floor on the mass fraction in the centre cell when measuring the
    /// relative burn change.
    x_floor: f64,
    /// Start states of the current and the previous step: `(age, ln rho,
    /// ln T)`, for the end-of-step prediction.
    starts: Mutex<[Option<StartState>; 2]>,
    /// Burn error from a local-error estimate (second difference of the
    /// `h1` and `he4` changes) instead of the change over the step.
    pub lte: bool,
    /// Largest mass-fraction correction at which the Newton iteration
    /// stops (default `1e-13`; lab setting, `#2225`).
    pub stop: f64,
    /// The last solve's `(age, dt, change of (h1, he4) per cell)` and the
    /// previous accepted step's `(change, dt)`.
    changes: Mutex<ChangeMemory>,
    /// Corrector pass: a second call in the same try (same age and step)
    /// restarts from the step's start composition with the rates at the
    /// solved `rho`, `T` the state now holds.
    pub corrector: bool,
    /// `(age, dt, start mass fractions species-major, (h1, he4) after the
    /// predictor, passes done)` of the current try.
    passes: Mutex<Option<PassMemory>>,
    /// Splitting error of the last corrected step: the largest change of
    /// `h1` or `he4` between predictor and corrector (relative above the
    /// floors of the burn measure), shared with the splitting component.
    pub split_error: Arc<Mutex<f64>>,
    /// The remesher's count of remeshes (`#2222`), when the mesh changes:
    /// a start state recorded on an earlier mesh is then interpolated onto
    /// the current one for the prediction. `None` keeps a fixed mesh.
    pub mesh_generation: Option<Arc<AtomicU64>>,
    /// The block-Thomas form without cancellation of the mixing terms
    /// (`#2222`); `false` keeps the plain form.
    pub stable_thomas: bool,
    /// Counts of the lab safeguards and of the mass moved by MESA's
    /// clean-up of the solved mass fractions (`#2222`, `#2228`).
    pub safeguards: crate::safeguards::Safeguards,
    /// MESA's limits on mass fractions in the solve (`#2228`).
    pub xa_limits: XaLimits,
    /// Mesh of each start state, when `mesh_generation` is set: the count
    /// at the time and the cell-centre masses from the centre (g).
    start_meshes: Mutex<[Option<StartMesh>; 2]>,
}

/// `(remesh count, cell-centre masses from the centre)` of a start state.
type StartMesh = (u64, Vec<f64>);

/// Cell-centre masses measured from the centre (g); unchanged in the
/// interior by mass lost from the outer layer.
fn centre_masses(dm: &[f64]) -> Vec<f64> {
    let mut m = vec![0.0; dm.len()];
    let mut below = 0.0;
    for k in (0..dm.len()).rev() {
        m[k] = below + 0.5 * dm[k];
        below += dm[k];
    }
    m
}

/// `v` given at increasing-outward masses `m_old` (surface first, so
/// decreasing with index) interpolated linearly to `m_new`, held constant
/// beyond the end cells.
fn interpolate(m_old: &[f64], v: &[f64], m_new: &[f64]) -> Vec<f64> {
    let n = m_old.len();
    m_new
        .iter()
        .map(|&m| {
            if m >= m_old[0] {
                return v[0];
            }
            if m <= m_old[n - 1] {
                return v[n - 1];
            }
            let k = m_old.partition_point(|&x| x > m);
            let f = (m - m_old[k]) / (m_old[k - 1] - m_old[k]);
            v[k] + f * (v[k - 1] - v[k])
        })
        .collect()
}

/// See [`Composer::passes`].
type PassMemory = (f64, f64, Vec<f64>, Vec<[f64; 2]>, u8);

/// See [`Composer::changes`].
type ChangeMemory = (
    Option<(f64, f64, Vec<[f64; 2]>)>,
    Option<(Vec<[f64; 2]>, f64)>,
);

impl Clone for Composer {
    fn clone(&self) -> Self {
        let mut c = Self::new(Arc::clone(&self.net), self.x_floor);
        c.lte = self.lte;
        c.stop = self.stop;
        c.corrector = self.corrector;
        c.split_error = Arc::clone(&self.split_error);
        c.mesh_generation.clone_from(&self.mesh_generation);
        c.stable_thomas = self.stable_thomas;
        c.safeguards = self.safeguards.clone();
        c.xa_limits = self.xa_limits;
        c
    }
}

/// A failure a shorter step may cure: recorded for the lab diagnostics and
/// returned as a recoverable [`SolveError`], so the engine rejects the try
/// and cuts the step (`#2226`).
fn recoverable(e: SolveError, detail: String) -> EngineError {
    crate::diag::set("compose_failure", detail);
    EngineError::Solve(e)
}

fn err(message: String) -> EngineError {
    EngineError::Component {
        component: "star-composition",
        message,
    }
}

/// Block Thomas on the composition system: `D'_k = D_k - lo_k up_{k-1}
/// D'^{-1}_{k-1}`, `r'_k = r_k + lo_k D'^{-1}_{k-1} r'_{k-1}`, with the
/// diagonal blocks `D_k` in `blk` (overwritten by `D'_k`) and `D'^{-1}_k`
/// stored in `dinv`; back substitution `d_k = D'^{-1}_k (r'_k + up_k
/// d_{k+1})`.
fn thomas_plain(
    lo: &[f64],
    up: &[f64],
    blk: &mut [[f64; N * N]],
    dinv: &mut [[f64; N * N]],
    r: &mut [[f64; N]],
    piv: &mut [usize; N],
) -> Result<Vec<[f64; N]>, EngineError> {
    let nz = blk.len();
    for k in 0..nz {
        if k > 0 {
            let c = lo[k] * up[k - 1];
            let p = &dinv[k - 1];
            for q in 0..N * N {
                blk[k][q] -= c * p[q];
            }
            let mut add = [0.0; N];
            for j in 0..N {
                for i in 0..N {
                    add[i] += p[j * N + i] * r[k - 1][j];
                }
            }
            for i in 0..N {
                r[k][i] += lo[k] * add[i];
            }
        }
        dinv[k] = invert(&blk[k], piv, k)?;
    }
    let mut d = vec![[0.0; N]; nz];
    for k in (0..nz).rev() {
        let mut rhs = r[k];
        if k + 1 < nz {
            for i in 0..N {
                rhs[i] += up[k] * d[k + 1][i];
            }
        }
        for j in 0..N {
            for i in 0..N {
                d[k][i] += dinv[k][j * N + i] * rhs[j];
            }
        }
    }
    Ok(d)
}

/// Block Thomas without cancellation (`#2222`). With the diagonal block
/// `D_k = B_k + (lo_k + up_k) I`, `B_k = I - dt J_k` (in `blk`), the
/// eliminated block is kept as `S_k = D'_k - up_k I`:
/// `S_k = B_k + lo_k (S_{k-1} + up_{k-1} I)^{-1} S_{k-1}`, which equals
/// `D_k - up_k I - lo_k up_{k-1} D'^{-1}_{k-1}` but never subtracts the
/// mixing terms from each other, so the reaction part survives when `lo`
/// and `up` are large (small cells in a convective zone); `r'_k = r_k +
/// lo_k D'^{-1}_{k-1} r'_{k-1}`. Back substitution as `d_k = d_{k+1} +
/// D'^{-1}_k (r'_k - S_k d_{k+1})`, the same value as `D'^{-1}_k (r'_k +
/// up_k d_{k+1})`.
fn thomas_stable(
    lo: &[f64],
    up: &[f64],
    blk: &mut [[f64; N * N]],
    dinv: &mut [[f64; N * N]],
    r: &mut [[f64; N]],
    piv: &mut [usize; N],
) -> Result<Vec<[f64; N]>, EngineError> {
    let nz = blk.len();
    for k in 0..nz {
        if k > 0 {
            let (prev, cur) = blk.split_at_mut(k);
            let (p, sp) = (&dinv[k - 1], &prev[k - 1]);
            for j in 0..N {
                for i in 0..N {
                    let mut v = 0.0;
                    for l in 0..N {
                        v += p[l * N + i] * sp[j * N + l];
                    }
                    cur[0][j * N + i] += lo[k] * v;
                }
            }
            let mut add = [0.0; N];
            for j in 0..N {
                for i in 0..N {
                    add[i] += p[j * N + i] * r[k - 1][j];
                }
            }
            for i in 0..N {
                r[k][i] += lo[k] * add[i];
            }
        }
        let mut lu = blk[k];
        for i in 0..N {
            lu[i * N + i] += up[k];
        }
        dinv[k] = invert(&lu, piv, k)?;
    }
    let mut d = vec![[0.0; N]; nz];
    for k in (0..nz).rev() {
        let next = if k + 1 < nz { d[k + 1] } else { [0.0; N] };
        let mut rhs = r[k];
        for j in 0..N {
            for i in 0..N {
                rhs[i] -= blk[k][j * N + i] * next[j];
            }
        }
        let mut dk = next;
        for j in 0..N {
            for i in 0..N {
                dk[i] += dinv[k][j * N + i] * rhs[j];
            }
        }
        d[k] = dk;
    }
    Ok(d)
}

/// The inverse of the block `m` (zone `k`, for the error message).
fn invert(
    m: &[f64; N * N],
    piv: &mut [usize; N],
    k: usize,
) -> Result<[f64; N * N], EngineError> {
    let mut lu = *m;
    lu_factor_n::<N, { N * N }>(&mut lu, piv).map_err(|()| {
        recoverable(
            SolveError::Linear(LinearError::Singular { zone: k }),
            format!("singular block at zone {k}"),
        )
    })?;
    let mut inv = [0.0; N * N];
    for j in 0..N {
        let mut e = [0.0; N];
        e[j] = 1.0;
        lu_solve_n::<N, { N * N }>(&lu, piv, &mut e);
        inv[j * N..(j + 1) * N].copy_from_slice(&e);
    }
    Ok(inv)
}

impl Composer {
    /// A composer over `net`.
    #[must_use]
    pub fn new(net: Arc<CompiledNetwork>, x_floor: f64) -> Self {
        Self {
            net,
            ws: Mutex::new(Vec::new()),
            x_floor,
            starts: Mutex::new([None, None]),
            lte: false,
            stop: 1e-13,
            changes: Mutex::new((None, None)),
            corrector: false,
            passes: Mutex::new(None),
            split_error: Arc::new(Mutex::new(0.0)),
            mesh_generation: None,
            stable_thomas: false,
            safeguards: crate::safeguards::Safeguards::default(),
            xa_limits: XaLimits::default(),
            start_meshes: Mutex::new([None, None]),
        }
    }

    /// The molar abundances `y` cleaned as in MESA's `check1_chem`
    /// (`solver_support.f90:1384-1477`, `#2228`): mass fractions per cell
    /// and the molar abundances to use in the mixing terms. A cell the
    /// clean-up leaves unchanged keeps its `y` bit for bit.
    ///
    /// # Errors
    ///
    /// A mass fraction below `min_limit` or a cell sum off 1 by more than
    /// `sum_limit` at Newton iteration `iteration`: MESA rejects the try,
    /// so this is a recoverable [`EngineError::Solve`].
    #[allow(clippy::type_complexity)]
    fn clean(
        &self,
        y: &[[f64; N]],
        min_limit: f64,
        sum_limit: f64,
        iteration: u32,
    ) -> Result<(Vec<[f64; N]>, Vec<[f64; N]>), EngineError> {
        let mut xc = vec![[0.0; N]; y.len()];
        let mut yc = y.to_vec();
        for (k, yk) in y.iter().enumerate() {
            let x: [f64; N] = std::array::from_fn(|i| A[i] * yk[i]);
            self.xa_limits
                .clean(k, &x, min_limit, sum_limit, &mut xc[k])
                .map_err(|r| {
                    let detail = match r {
                    Rejection::Negative { cell, species, x } => format!(
                        "some xa < min_xa_hard_limit: cell {cell}, species {species}, X {x:e} < {min_limit:e}"
                    ),
                    Rejection::Sum { cell, sum } => format!(
                        "mass fractions > sum_xa_hard_limit: cell {cell}, sum {sum:e}"
                    ),
                    };
                    // MESA rejects the try (`check1_chem`): a shorter
                    // step may cure it.
                    recoverable(SolveError::Diverged { iteration }, detail)
                })?;
            if xc[k]
                .iter()
                .zip(&x)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                for i in 0..N {
                    yc[k][i] = xc[k][i] / A[i];
                }
            }
        }
        Ok((xc, yc))
    }

    /// After a remesh (`#2222`): drops the burn's local-error memory and
    /// the corrector's pass record, which are per zone of the old mesh.
    /// The start states stay; [`Composer::mesh_generation`] has
    /// the prediction interpolate them onto the new mesh.
    pub fn on_remesh(&self) {
        if let Ok(mut m) = self.changes.lock() {
            *m = (None, None);
        }
        if let Ok(mut p) = self.passes.lock() {
            *p = None;
        }
    }

    /// Memory carried between steps, for a restart snapshot: the two start
    /// states (each a tag then `age`, `ln rho`, `ln T`) and the change
    /// memory (a tag then `age`, `dt` and the changes of the last solve; a
    /// tag then the changes and `dt` of the previous accepted step), in the
    /// encoding of [`crate::snap`].
    #[must_use]
    pub fn snapshot(&self) -> Vec<f64> {
        let mut w = Writer::default();
        let starts = self
            .starts
            .lock()
            .map_or_else(|_| Default::default(), |s| s.clone());
        for s in &starts {
            w.tag(s.is_some());
            if let Some((age, lr, lt)) = s {
                w.num(*age).vec(lr).vec(lt);
            }
        }
        let (last, prev) = self
            .changes
            .lock()
            .map_or_else(|_| Default::default(), |c| c.clone());
        w.tag(last.is_some());
        if let Some((age, dt, d)) = &last {
            w.num(*age).num(*dt).pairs(d);
        }
        w.tag(prev.is_some());
        if let Some((d, dt)) = &prev {
            w.pairs(d).num(*dt);
        }
        if let Some(g) = &self.mesh_generation {
            // Whether each start state is on the current mesh, and its
            // cell-centre masses (`#2222`).
            let now = g.load(Ordering::Acquire);
            let meshes = self
                .start_meshes
                .lock()
                .map_or_else(|_| Default::default(), |m| m.clone());
            for m in &meshes {
                w.tag(m.is_some());
                if let Some((gen, cm)) = m {
                    w.tag(*gen == now).vec(cm);
                }
            }
        }
        w.0
    }

    /// Restores what [`Composer::snapshot`] returned.
    ///
    /// # Errors
    /// When `data` is not such a snapshot.
    pub fn restore(&self, data: &[f64]) -> Result<(), String> {
        let mut r = Reader::new(data);
        let mut starts: [Option<StartState>; 2] = [None, None];
        for s in &mut starts {
            if r.tag()? {
                *s = Some((r.num()?, r.vec()?, r.vec()?));
            }
        }
        let last = if r.tag()? {
            Some((r.num()?, r.num()?, r.pairs()?))
        } else {
            None
        };
        let prev = if r.tag()? {
            Some((r.pairs()?, r.num()?))
        } else {
            None
        };
        let mut meshes: [Option<StartMesh>; 2] = [None, None];
        if let Some(g) = &self.mesh_generation {
            let now = g.load(Ordering::Acquire);
            for m in &mut meshes {
                if r.tag()? {
                    let gen = if r.tag()? { now } else { now.wrapping_sub(1) };
                    *m = Some((gen, r.vec()?));
                }
            }
        }
        r.finish()?;
        *self.starts.lock().map_err(|_| "poisoned start states")? = starts;
        *self
            .start_meshes
            .lock()
            .map_err(|_| "poisoned start meshes")? = meshes;
        *self.changes.lock().map_err(|_| "poisoned change memory")? =
            (last, prev);
        Ok(())
    }

    /// Local burn error over `h1` and `he4`:
    /// `max_k |dX_n - r dX_{n-1}| h_n / (h_n + h_{n-1}) / max(X, floor)`
    /// with `r = h_n / h_{n-1}` and the previous accepted step's changes;
    /// `None` without one. Records this solve's changes.
    fn local_error(
        &self,
        age: f64,
        dt: f64,
        dx: Vec<[f64; 2]>,
        x: &[[f64; 2]],
    ) -> Option<(f64, usize)> {
        let mut mem = self.changes.lock().ok()?;
        #[allow(clippy::float_cmp)]
        if let Some((a, h, d)) = mem.0.take() {
            if a != age {
                // A new step: the last solve was accepted if it ended here.
                if ((a + h) - age).abs() <= 1e-9 * age.abs().max(1.0) {
                    mem.1 = Some((d, h));
                }
            }
        }
        let out = mem.1.as_ref().and_then(|(dp, hp)| {
            (dp.len() == dx.len() && *hp > 0.0).then(|| {
                let r = dt / hp;
                let centre = dx.len() - 1;
                let mut best = (0.0_f64, 0);
                for k in 0..dx.len() {
                    if crate::diag::excluded(k) {
                        continue;
                    }
                    let floor = if k == centre { self.x_floor } else { 1.0 };
                    for s in 0..2 {
                        let e = (dx[k][s] - r * dp[k][s]).abs() * dt
                            / (dt + hp)
                            / x[k][s].max(floor);
                        if e > best.0 {
                            best = (e, k);
                        }
                    }
                }
                best
            })
        });
        mem.0 = Some((age, dt, dx));
        out
    }

    /// Predicted end-of-step `(ln rho, ln T)` per cell; the start values on
    /// the first step or after a change of the number of cells on a fixed
    /// mesh. After a remesh (`mesh_generation`), the previous start state
    /// is first interpolated in mass from the centre onto the current mesh.
    fn predict(
        &self,
        state: &State,
        dt: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), EngineError> {
        let mut starts = self
            .starts
            .lock()
            .map_err(|_| err("poisoned start states".into()))?;
        let mut meshes = self
            .start_meshes
            .lock()
            .map_err(|_| err("poisoned start meshes".into()))?;
        let generation = self
            .mesh_generation
            .as_ref()
            .map(|g| g.load(Ordering::Acquire));
        #[allow(clippy::float_cmp)]
        let same_step = starts[0].as_ref().is_some_and(|s| s.0 == state.age);
        if !same_step {
            starts[1] = starts[0].take();
            starts[0] =
                Some((state.age, state.ln_rho.clone(), state.ln_t.clone()));
            meshes[1] = meshes[0].take();
            meshes[0] = generation.map(|g| (g, centre_masses(&state.dm)));
        }
        let nz = state.n_zones();
        let moved = match (generation, &meshes[1]) {
            (Some(g), Some((g1, m1))) if *g1 != g => Some(m1),
            _ => None,
        };
        let remapped;
        let prev = match (&starts[1], moved) {
            (Some((age, lr, lt)), Some(m1)) if lr.len() == m1.len() => {
                let m = centre_masses(&state.dm);
                remapped =
                    (*age, interpolate(m1, lr, &m), interpolate(m1, lt, &m));
                Some(&remapped)
            }
            (_, Some(_)) => None,
            (s, None) => s.as_ref(),
        };
        match prev {
            Some((age, lr, lt)) if lr.len() == nz && state.age > *age => {
                let f = dt / (state.age - age);
                Ok((
                    (0..nz)
                        .map(|k| {
                            state.ln_rho[k] + (state.ln_rho[k] - lr[k]) * f
                        })
                        .collect(),
                    (0..nz)
                        .map(|k| state.ln_t[k] + (state.ln_t[k] - lt[k]) * f)
                        .collect(),
                ))
            }
            _ => Ok((state.ln_rho.clone(), state.ln_t.clone())),
        }
    }

    /// Advances `state.x` by `dt` with face coefficients `a` (length
    /// `nz + 1`, `a[0] = a[nz] = 0`). Returns the largest relative change
    /// of `h1` or `he4` due to burning alone (`dt |A f| / X`), the burn
    /// error measure.
    ///
    /// # Errors
    /// Network failures ([`EngineError::Component`]); a singular block, a
    /// collapsed line search, a non-finite correction or no convergence in
    /// 40 Newton iterations as a recoverable [`EngineError::Solve`], so the
    /// engine retries with a shorter step.
    #[allow(clippy::too_many_lines)]
    pub fn advance<P: MathPolicy>(
        &self,
        state: &mut State,
        a: &[f64],
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<f64, EngineError> {
        let _timer = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::Compose,
        );
        let nz = state.n_zones();
        let mut guard = self
            .ws
            .lock()
            .map_err(|_| err("poisoned workspace".into()))?;
        let n_chunks = nz.div_ceil(CHUNK);
        while guard.len() < n_chunks {
            guard.push(Arc::new(Mutex::new((
                self.net.workspace(),
                ZoneNet::default(),
            ))));
        }
        let wss: Arc<Vec<ChunkWs>> = Arc::new(guard[..n_chunks].to_vec());
        drop(guard);
        let (mut lo, mut up) = (vec![0.0; nz], vec![0.0; nz]);
        for k in 0..nz {
            let f = dt / state.dm[k];
            lo[k] = a[k] * f;
            up[k] = a[k + 1] * f;
        }
        let (lo, up) = (Arc::new(lo), Arc::new(up));
        // Predictor or corrector pass.
        #[allow(clippy::float_cmp)]
        let second = self.corrector
            && self.passes.lock().ok().and_then(|p| {
                p.as_ref().map(|(a, h, _, _, n)| {
                    *a == state.age && *h == dt && *n >= 1
                })
            }) == Some(true);
        let (ln_rho, ln_t) = if second {
            if let Ok(p) = self.passes.lock() {
                if let Some((_, _, x0, _, _)) = p.as_ref() {
                    for s in 0..N {
                        state
                            .x
                            .species_mut(s)
                            .copy_from_slice(&x0[s * nz..(s + 1) * nz]);
                    }
                }
            }
            let _ = self.predict(state, dt)?; // keeps the start-state record
            (state.ln_rho.clone(), state.ln_t.clone())
        } else {
            if self.corrector {
                if let Ok(mut p) = self.passes.lock() {
                    let x0: Vec<f64> = (0..N)
                        .flat_map(|s| state.x.species(s).to_vec())
                        .collect();
                    *p = Some((state.age, dt, x0, Vec::new(), 0));
                }
            }
            self.predict(state, dt)?
        };
        let y0: Vec<[f64; N]> = (0..nz)
            .map(|k| std::array::from_fn(|i| state.x.get(i, k) / A[i]))
            .collect();
        let mut y = y0.clone();
        let y0a = Arc::new(y0.clone());
        let (ln_rho_a, ln_t_a) =
            (Arc::new(ln_rho.clone()), Arc::new(ln_t.clone()));
        let mut dinv = vec![[0.0; N * N]; nz];
        let mut sblk = vec![[0.0; N * N]; nz];
        let mut r = vec![[0.0; N]; nz];
        let mut f_burn = vec![[0.0; N]; nz];
        let mut piv = [0usize; N];
        // Network outputs of the previous iteration, per zone: a zone whose
        // abundances are bitwise unchanged has bitwise the same network
        // inputs (T and rho are fixed in this solve), so its rates and
        // Jacobian are reused instead of recomputed (`#2228`).
        let mut memo: Option<Arc<NetMemo>> = None;
        // MESA's hard limits at the central temperature of this solve
        // (`star_utils.f90:3162-3196`; T is fixed within the solve).
        let log_tc = ln_t[nz - 1] / std::f64::consts::LN_10;
        let min_limit = self.xa_limits.min_xa_hard_limit_at(log_tc);
        let sum_limit = self.xa_limits.sum_xa_hard_limit_at(log_tc);
        for it in 1..=40 {
            // The physics of this iterate sees the mass fractions cleaned
            // as in MESA's `check1_chem`; the Newton unknown keeps the raw
            // ones (`#2228`).
            let (xc, yc) = self.clean(&y, min_limit, sum_limit, it)?;
            // Network at every cell, and the Newton residual
            // r_k = -(Y_k - Y0_k - dt f_k - lo_k (Y_{k-1} - Y_k) - up_k (Y_{k+1} - Y_k)).
            let loop_timer = spyres_next_micro::timers::guard(
                spyres_next_micro::timers::Slot::ComposeNetLoop,
            );
            spyres_next_micro::timers::add(
                spyres_next_micro::timers::Slot::ComposeCalls,
                nz as u64,
            );
            // Zones are independent here, so chunks run in parallel and the
            // result is the same for every thread count.
            {
                let yraw = Arc::new(y.clone());
                let yy = Arc::new(yc);
                let xca = Arc::new(xc);
                let y_used = Arc::clone(&yy);
                let memo_prev = memo.take();
                let (y0a, lo2, up2) =
                    (Arc::clone(&y0a), Arc::clone(&lo), Arc::clone(&up));
                let (lr, lt) = (Arc::clone(&ln_rho_a), Arc::clone(&ln_t_a));
                let (net, wss2) = (Arc::clone(&self.net), Arc::clone(&wss));
                let stable = self.stable_thomas;
                let chunks = spyres_next_micro::pool::map_chunks(
                    spyres_next_micro::pool::global(),
                    n_chunks,
                    move |c| {
                        let (y, y0, lo, up) = (&*yy, &*y0a, &*lo2, &*up2);
                        let (yr, xc) = (&*yraw, &*xca);
                        let memo = memo_prev.as_deref();
                        let mut g = wss2[c]
                            .lock()
                            .map_err(|_| err("poisoned workspace".into()))?;
                        let (ws, zn) = &mut *g;
                        let hi = ((c + 1) * CHUNK).min(nz);
                        let mut fb = Vec::with_capacity(hi - c * CHUNK);
                        let mut rr = Vec::with_capacity(hi - c * CHUNK);
                        let mut dd = Vec::with_capacity(hi - c * CHUNK);
                        let mut jj = Vec::with_capacity(hi - c * CHUNK);
                        let mut xs = SpeciesMajor::zeros(N, 1);
                        for k in c * CHUNK..hi {
                            let reuse = memo.filter(|m| {
                                m.y[k]
                                    .iter()
                                    .zip(&y[k])
                                    .all(|(a, b)| a.to_bits() == b.to_bits())
                            });
                            let (dydt, jac) =
                                if let Some(m) = reuse {
                                    (m.dydt[k], m.jac[k])
                                } else {
                                    let x = xc[k];
                                    for (i, &xi) in x.iter().enumerate() {
                                        xs.set(i, 0, xi);
                                    }
                                    let (abar, zbar) = abar_zbar(&xs, 0);
                                    net.eval_zone::<P>(
                                        ws, &x, lr[k], lt[k], abar, zbar, zn,
                                    )
                                    .map_err(|e| {
                                        err(format!(
                                            "network at zone {k}: {}",
                                            e.0
                                        ))
                                    })?;
                                    let mut dydt = [0.0; N];
                                    dydt.copy_from_slice(&zn.dydt[..N]);
                                    let mut jac = [0.0; N * N];
                                    jac.copy_from_slice(&zn.jac[..N * N]);
                                    (dydt, jac)
                                };
                            let mut fk = [0.0; N];
                            let mut rk = [0.0; N];
                            for i in 0..N {
                                let mix_lo = if k > 0 {
                                    lo[k] * (y[k - 1][i] - y[k][i])
                                } else {
                                    0.0
                                };
                                let mix_up = if k + 1 < nz {
                                    up[k] * (y[k + 1][i] - y[k][i])
                                } else {
                                    0.0
                                };
                                fk[i] = dydt[i];
                                rk[i] = -(yr[k][i]
                                    - y0[k][i]
                                    - dt * dydt[i]
                                    - mix_lo
                                    - mix_up);
                            }
                            // Diagonal block, column-major m[j*N + i] = d r_i / d Y_j;
                            // with `stable`, the reaction block B_k = I - dt J_k
                            // alone (mixing added in the elimination, `#2222`).
                            let diag =
                                if stable { 1.0 } else { 1.0 + lo[k] + up[k] };
                            let mut m = [0.0; N * N];
                            for j in 0..N {
                                for i in 0..N {
                                    m[j * N + i] = -dt * jac[j * N + i];
                                }
                                m[j * N + j] += diag;
                            }
                            fb.push(fk);
                            rr.push(rk);
                            dd.push(m);
                            jj.push(jac);
                        }
                        Ok::<_, EngineError>((fb, rr, dd, jj))
                    },
                );
                let mut jac_all = vec![[0.0; N * N]; nz];
                for (c, res) in chunks.into_iter().enumerate() {
                    let (fb, rr, dd, jj) = res?;
                    jac_all[c * CHUNK..c * CHUNK + jj.len()]
                        .copy_from_slice(&jj);
                    let lo_k = c * CHUNK;
                    f_burn[lo_k..lo_k + fb.len()].copy_from_slice(&fb);
                    r[lo_k..lo_k + rr.len()].copy_from_slice(&rr);
                    sblk[lo_k..lo_k + dd.len()].copy_from_slice(&dd);
                }
                memo = Some(Arc::new(NetMemo {
                    y: y_used,
                    dydt: f_burn.clone(),
                    jac: jac_all,
                }));
            }
            work.record(WorkEvent::ProviderZones, nz as u64);
            work.record(WorkEvent::BurnSubsteps, nz as u64);
            spyres_next_micro::timers::count(
                spyres_next_micro::timers::Count::NetCompose,
                nz as u64,
            );
            drop(loop_timer);
            let lin_timer = spyres_next_micro::timers::guard(
                spyres_next_micro::timers::Slot::ComposeLinear,
            );
            let d = if self.stable_thomas {
                thomas_stable(&lo, &up, &mut sblk, &mut dinv, &mut r, &mut piv)?
            } else {
                thomas_plain(&lo, &up, &mut sblk, &mut dinv, &mut r, &mut piv)?
            };
            work.record(WorkEvent::Factorization, 1);
            drop(lin_timer);
            // MESA's damping for negative mass fractions
            // (`solver_support.f90:680-706`, `Bdomain`, `#2228`).
            let (lambda, limit) = {
                let x: Vec<f64> = y
                    .iter()
                    .flat_map(|yk| (0..N).map(move |i| A[i] * yk[i]))
                    .collect();
                let dx: Vec<f64> = d
                    .iter()
                    .flat_map(|dk| (0..N).map(move |i| A[i] * dk[i]))
                    .collect();
                self.xa_limits.damping(&x, &dx, N, min_limit)
            };
            if !lambda.is_finite() {
                return Err(recoverable(
                    SolveError::Diverged { iteration: it },
                    format!("non-finite damping factor at {limit:?}"),
                ));
            }
            let mut change: f64 = 0.0;
            for k in 0..nz {
                for i in 0..N {
                    let s = lambda * d[k][i];
                    y[k][i] += s;
                    change = change.max((A[i] * s).abs());
                }
            }
            if !change.is_finite() {
                let zone = (0..nz)
                    .find(|&k| d[k].iter().any(|v| !v.is_finite()))
                    .unwrap_or(0);
                return Err(recoverable(
                    SolveError::NonFinite { zone },
                    "non-finite Newton correction".into(),
                ));
            }
            #[allow(clippy::float_cmp)]
            if change <= self.stop && lambda == 1.0 {
                let centre = nz - 1;
                let mut burn: f64 = 0.0;
                let mut at = (0, H1);
                for k in 0..nz {
                    let floor = if k == centre { self.x_floor } else { 1.0 };
                    for s in [H1, HE4] {
                        let x = A[s] * y[k][s];
                        let v = (dt * A[s] * f_burn[k][s]).abs() / x.max(floor);
                        if v > burn {
                            burn = v;
                            at = (k, s);
                        }
                    }
                }
                // The solved mass fractions cleaned as in MESA's
                // `check1_chem` (`#2228`), and the mass that moves.
                let (xc, _) = self.clean(&y, min_limit, sum_limit, it)?;
                let mut moved = [0.0; N];
                let mut moved_abs = [0.0; N];
                let mut mass = 0.0;
                for k in 0..nz {
                    mass += state.dm[k];
                    for i in 0..N {
                        let dx = xc[k][i] - A[i] * y[k][i];
                        moved[i] += state.dm[k] * dx;
                        moved_abs[i] += state.dm[k] * dx.abs();
                        state.x.set(i, k, xc[k][i]);
                    }
                }
                self.safeguards.record(|t| {
                    t.xa_clean_solves += 1;
                    for i in 0..N {
                        t.xa_clean_moved[i] += moved[i];
                        t.xa_clean_moved_abs[i] += moved_abs[i];
                        t.xa_clean_max_rel[i] =
                            t.xa_clean_max_rel[i].max(moved_abs[i] / mass);
                    }
                });
                let edge = (1..nz).rev().find(|&k| a[k] == 0.0).unwrap_or(0);
                crate::diag::set_core_edge(edge);
                if self.corrector {
                    let xs: Vec<[f64; 2]> = (0..nz)
                        .map(|k| [A[H1] * y[k][H1], A[HE4] * y[k][HE4]])
                        .collect();
                    if let Ok(mut p) = self.passes.lock() {
                        if let Some((_, _, _, x1, n)) = p.as_mut() {
                            if second {
                                let mut e: f64 = 0.0;
                                for k in 0..nz {
                                    let floor = if k == nz - 1 {
                                        self.x_floor
                                    } else {
                                        1.0
                                    };
                                    for s in 0..2 {
                                        e = e.max(
                                            (xs[k][s] - x1[k][s]).abs()
                                                / xs[k][s].max(floor),
                                        );
                                    }
                                }
                                if let Ok(mut se) = self.split_error.lock() {
                                    *se = e;
                                }
                                crate::diag::set(
                                    "split",
                                    format!("corrector change {e:.3e}"),
                                );
                                // Later passes compare with this one.
                                *x1 = xs;
                                *n = n.saturating_add(1);
                            } else {
                                *x1 = xs;
                                *n = 1;
                            }
                        }
                    }
                }
                if self.lte {
                    let dx: Vec<[f64; 2]> = (0..nz)
                        .map(|k| {
                            [
                                A[H1] * (y[k][H1] - y0[k][H1]),
                                A[HE4] * (y[k][HE4] - y0[k][HE4]),
                            ]
                        })
                        .collect();
                    let x: Vec<[f64; 2]> = (0..nz)
                        .map(|k| [A[H1] * y[k][H1], A[HE4] * y[k][HE4]])
                        .collect();
                    let le = self.local_error(state.age, dt, dx, &x);
                    if le.is_none() {
                        crate::diag::set(
                            "burn",
                            "first step: no estimate".into(),
                        );
                        return Ok(0.0);
                    }
                    if let Some((e, k)) = le {
                        crate::diag::set(
                            "burn",
                            format!("lte cell {k} (change measure {burn:.3e} at cell {}) core_edge_face {edge}", at.0),
                        );
                        return Ok(e);
                    }
                }
                crate::diag::set(
                    "burn",
                    format!(
                        "cell {} {} core_edge_face {edge}",
                        at.0,
                        if at.1 == H1 { "h1" } else { "he4" }
                    ),
                );
                return Ok(burn);
            }
        }
        Err(recoverable(
            SolveError::NotConverged { iterations: 40 },
            "no convergence in 40 iterations".into(),
        ))
    }
}
