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
//! dm_k` and `up_k = a_{k+1} dt / dm_k`. It is solved by Newton's method;
//! each correction comes from [`crate::block_solve`] (LU factors in the form
//! without cancellation of the mixing terms) and is damped as in MESA's
//! `Bdomain`. The iteration stops on the size of the correction, which is
//! not a bound on the error left (see [`Composer::stop`]).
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

/// A time-scheme word shared between a component and the run: `bdf2`, or
/// why backward Euler (`#2225`).
pub type SharedScheme = Arc<Mutex<Option<&'static str>>>;

use spyres_next_engine::error::{
    EngineError, LinearError, MicroError, SolveError,
};
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_engine::transport::CarryFn;
use spyres_next_net::provider::NetWorkspace as Workspace;
use spyres_next_net::provider::ZoneNet;
use spyres_next_num::{CostCounters, MathPolicy, WorkEvent};

use crate::block_solve::{self, BlockFailure, BlockSystem, Blocks, Kernel};
use crate::physics::abar_zbar;
use crate::response::{self, ResponseCorrector, ResponseTry, SharedBurn};
use crate::snap::{Reader, Writer};
use crate::species::StarNetwork;
use crate::xa_limits::{Rejection, XaLimits};

/// One zone chunk's network workspace, shared with the pool's workers.
type ChunkWs = Arc<Mutex<(Workspace, ZoneNet)>>;

/// One composition iteration's network results per zone, kept for reuse
/// by the next iteration (`#2228`); `N` species, `NN = N * N`, `N3 = 3 N`.
struct NetMemo<const N: usize, const NN: usize, const N3: usize> {
    /// Molar abundances the network was evaluated at.
    y: Arc<Vec<[f64; N]>>,
    /// `dY/dt` (mol g^-1 s^-1).
    dydt: Vec<[f64; N]>,
    /// The reaction blocks `B_k = I - dt_k J_k` of the iteration (`dt_k`
    /// the cell's burn step, fixed within the solve that owns the memo), flat
    /// (`NN` per zone, column-major), shared with its block system.
    blk: Arc<BlockSystem>,
    /// Column-major `d(dY_i/dt)/dY_j` (s^-1), flat (`NN` per zone); kept
    /// only for the response corrector, empty otherwise.
    jac: Vec<f64>,
    /// `eps_nuc` (erg g^-1 s^-1) and its `ln rho`, `ln T` partials at
    /// fixed composition, then the nuclear neutrino loss `eps_neu_total`
    /// (erg g^-1 s^-1); the partials, and `pp`, are formed only for the
    /// response corrector and are zero without it.
    eps: Vec<[f64; 4]>,
    /// `d(dY/dt)/d ln rho`, `d(dY/dt)/d ln T` and `d eps / dY`,
    /// species-wise, for the response corrector.
    pp: Vec<[f64; N3]>,
    /// Summed `|reaction heat|` (erg g^-1 s^-1) per zone; kept only for
    /// `STAR_BURN_ROW=compose`, empty otherwise.
    eps_gross: Vec<f64>,
    /// `d eps_neu_total / dY_j` (erg s^-1 mol^-1) per zone; kept only for
    /// `STAR_BURN_ROW=compose`, empty otherwise.
    d_eps_neu_dy: Vec<[f64; N]>,
}

/// Zones per parallel chunk of the network loop.
const CHUNK: usize = 16;

/// Species counts the composition solve is compiled for: one fixed-size
/// instance per count, picked once per call from the network's count
/// (`#2228`). Other counts are refused.
pub const SIZES: &[usize] =
    &[4, 8, 9, 10, 11, 12, 13, 16, 18, 21, 22, 24, 25, 26, 29, 80];

/// `(age, ln rho, ln T)` of a step's start state.
type StartState = (f64, Vec<f64>, Vec<f64>);

/// Network state reused across steps.
#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct Composer {
    pub(crate) net: Arc<StarNetwork>,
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
    /// stops (default `1e-13`; lab setting, `#2225`). The correction is
    /// not the error left: the Newton step here converges linearly near
    /// the stop in burning zones, and the lab audit found up to `5e-7` left
    /// in a mass fraction after a stop at `1e-5` (`#2228`).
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
    /// The response corrector ([`crate::response`]), with `corrector`;
    /// `None` takes the plain corrector pass every try.
    pub response: Option<ResponseCorrector>,
    /// Opt-in `STAR_BURN_ROW=compose`: reuses `response` with multi-sweep
    /// consistency guard, binding-energy fallback, and half-step retry.
    pub burn_row_compose: bool,
    /// Weighted-share per-cell tolerance for `STAR_BURN_ROW=compose`:
    /// `|gap_k| * dm_k <= cell_tol * sum_j(|e_c[j]| * dm_j)` (default
    /// `0.01`; summed rule stays `0.01`).
    pub burn_row_cell_tol: f64,
    /// L1 sum tolerance for `STAR_BURN_ROW=compose`:
    /// `sum_k dm_k |e_s[k] - e_c[k]| <= l1_tol * sum_j dm_j |e_c[j]| + round`
    /// (`STAR_BURN_ROW_L1_TOL`, default `0.003`).
    pub burn_row_l1_tol: f64,
    /// Optional `STAR_BURN_ROW_TRACE_MODEL=<m>`: records per-round
    /// `h1, eps_s, eps_c, gap, share, pos` at `worst_cell`
    /// into `diag` key `"burn_row_trace"`. Default `None` (zero overhead).
    pub burn_row_trace_model: Option<u64>,
    /// Maximum compose-structure sweeps allowed per step under
    /// `burn_row_compose`.
    pub burn_row_max_sweeps: usize,
    /// Per-species binding energy `Q_i` (erg mol^-1) from
    /// [`spyres_chem::NuclideCatalog`], empty when any species is absent.
    q_per_mol: Vec<f64>,
    /// What the structure reads from the last pass, with `response`.
    pub burn_record: Option<SharedBurn>,
    /// The burn's time scheme of the latest try (`bdf2` or why backward
    /// Euler), read by the run for the accepted try (`#2225`); written
    /// by the burn's own scheme choice.
    pub scheme_record: Option<SharedScheme>,
    /// The response corrector's memory within a try.
    response_try: Mutex<ResponseTry>,
    /// Splitting error of the last corrected step: the largest change of
    /// `h1` or `he4` between predictor and corrector (relative above the
    /// floors of the burn measure), shared with the splitting component.
    pub split_error: Arc<Mutex<f64>>,
    /// The response corrector's bound on the next step, shared with the
    /// step controller ([`crate::time::StepHint`], `#2226`).
    pub dt_hint: crate::time::StepHint,
    /// Regrowth after a cut by the step control (`#2226`), shared with
    /// the controller and MESA's limits; acts only with
    /// `ResponseCorrector::regrow_factor > 0`.
    pub regrowth: crate::time::Regrowth,
    /// The remesher's count of remeshes (`#2222`), when the mesh changes:
    /// a start state recorded on an earlier mesh is then interpolated onto
    /// the current one for the prediction. `None` keeps a fixed mesh.
    pub mesh_generation: Option<Arc<AtomicU64>>,
    /// How [`crate::block_solve`] solves the composition system, always
    /// in the form without cancellation of the mixing terms (`#2222`)
    /// with the LU kernel (`#2228`); quiet zones are off unless
    /// [`block_solve::Settings::quiet`] is set (lab: with 8 species they
    /// gain nothing).
    pub block: block_solve::Settings,
    /// With quiet zones, the stop test also asks the error a quiet zone
    /// leaves after a correction `c`, about `rho/(1 - rho) c` (see
    /// [`quiet_error`]), to be within `stop^2`; `false` keeps the
    /// correction test alone (lab; no effect without quiet zones).
    pub quiet_rule: bool,
    /// Lab audit (`#2228`): at each stop, iterate on to a correction of
    /// [`AUDIT_STOP`], record the real error of the stopped iterate
    /// against the stopping correction, and go on from the stopped
    /// iterate, so the run is the same as without the audit.
    pub audit: bool,
    /// Counts of the lab safeguards and of the mass moved by MESA's
    /// clean-up of the solved mass fractions (`#2222`, `#2228`).
    pub safeguards: crate::safeguards::Safeguards,
    /// MESA's limits on mass fractions in the solve (`#2228`).
    pub xa_limits: XaLimits,
    /// Mesh of each start state, when `mesh_generation` is set: the count
    /// at the time and the cell-centre mass fractions ([`centre_fractions`]).
    start_meshes: Mutex<[Option<StartMesh>; 2]>,
    /// Lab departure A'' (`#2226`): variable-step BDF2 for the burn
    /// increment only, mixing backward Euler: `Y = Y_n + B + dt mixing(Y)`
    /// with `B = c B_n + beta dt f(Y)`, `B_n` the previous step's burn
    /// increment ([`Increment`]), `w = dt / dt_prev`, `c = w^2 / (1 +
    /// 2w)`, `beta = (1 + w) / (1 + 2w)`. Without mixing `B_n = Y_n -
    /// Y_n-1` and this is BDF2, `Y - a Y_n + b Y_n-1 = beta dt f(Y)` with
    /// `a = 1 + c`, `b = c`: second order in the burn. Every mixing flux
    /// keeps weight one, so `c` and `beta` are chosen per cell (`c = 0`,
    /// `beta = 1` is backward Euler) and species mass is conserved as
    /// with backward Euler. A mixing increment carried in `Y_n - Y_n-1`
    /// (a cell taken into a mixed region and left again) does not enter
    /// the next step. The first step (no `B_n`) is backward Euler; a cell
    /// whose solution fails the sign test ([`Composer::below_stop`]) goes
    /// to backward Euler and the system is solved again. The structure
    /// keeps `eps_nuc` at the end of the step. Default off.
    pub bdf2: bool,
    /// [`Self::bdf2`] is set step by step, on with a convective hydrogen core
    /// ([`crate::edge`]); its memory is then always in the snapshot.
    pub bdf2_by_core: bool,
    /// Burn increments for `bdf2`: the accepted step's and the last
    /// solve's.
    increments: Mutex<Increments>,
    /// Lab gate on the plain corrector pass (`#2226`): with `corrector`
    /// and no `response`, the second pass of a try runs only when the
    /// first pass's structure and burn disagree on the nuclear energy of
    /// the step by more than this fraction ([`Composer::after_structure`]).
    /// `None` runs the pass every try.
    pub mismatch_gate: Option<f64>,
    /// The swing trigger on the plain corrector pass (`#2226`,
    /// [`crate::recipe::CorrectorPass::Triggered`]): with `corrector` and
    /// no `response`, the second pass of a try runs only while
    /// [`TriggerState`] says so; the value is the `|lambda|` below which
    /// calm passes are counted. `None`: the pass runs every try.
    pub pass_trigger: Option<f64>,
    /// The trigger's memory ([`TriggerMem`]), shared by clones.
    pub trigger: Arc<Mutex<TriggerMem>>,
    /// The burn weights `dm |eps_nuc|` of the try's first pass and the
    /// burn-weighted `ln T` at each burn and structure solve of the try,
    /// for the trigger's `lambda`.
    trigger_track: Mutex<(Vec<f64>, Vec<f64>)>,
    /// MESA's operator-split burn of the hot cells (`op_split_burn`,
    /// [`crate::opsplit`]): the first pass of each try burns them alone
    /// first, and the coupled solve then has no burn terms in them.
    pub op_split: Option<crate::opsplit::SharedOpSplit>,
    /// Shared flag raised when a composition try is rejected for a mass
    /// fraction below `min_xa_hard_limit` (`Rejection::Negative`), consumed
    /// by `MesaLimits::on_reject` so only negative-X retries use
    /// `neg_mass_fraction_hold` (`evolve.f90:2269-2272`).
    pub neg_xa_retry: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Burning changes the composition (default `true`). `false` is MESA's
    /// `dxdt_nuc_factor = 0` (`do_burn = dxdt_nuc_factor > 0`,
    /// `struct_burn_mix.f90:79`; `dxdt_nuc` scaled by the factor,
    /// `net.f90:374-378`), which every relax sets (`relax.f90:3880`): every
    /// cell's block is the identity, as in a cell burned alone, so the
    /// solve only mixes. The structure still heats by `eps_nuc` at the
    /// current composition, which it evaluates itself.
    pub burn_composition: bool,
    /// Mixing changes the composition (default `true`). `false` is MESA's
    /// `mix_factor = 0`, which zeroes every face's mixing coefficient
    /// `sig` (`mix_info.f90:1419`, `:2107`) and which the relaxes that
    /// turn mixing off set (`relax.f90:372`, `:605`): every face
    /// coefficient of the solve is zero, while the mixing coefficients
    /// themselves (`D_mix`, the mixed faces) stay for the mesh and the
    /// limits. With [`Composer::burn_composition`] off too, the solve is
    /// skipped and the composition left as it is.
    pub mix_composition: bool,
    /// The gate's memory within a try: `(burn energy of the first pass
    /// (erg), its step (s), waiting for the structure)`.
    gate_try: Mutex<(f64, f64, bool)>,
}

/// The sign test's floor for hydrogen off the centre cell, in mass
/// fraction (`#2226`): an accepted `h1` value down to `-1e-12` is cleaned
/// to zero, so it moves at most `1e-12` of the star's mass per solve, two
/// decades below the clean-up bound of `1e-10`, while it lies nine decades
/// above the rounding-level values (`-1e-21`) at the edge of an exhausted
/// core that a floor of `0` sent through a second solve on about a fifth of
/// the steps. The centre keeps `0`, where a cleaned zero ends the run;
/// a stop below this floor wins ([`Composer::below_stop`]).
const H1_OFF_CENTRE_FLOOR: f64 = 1e-12;

/// One step's burn increment for [`Composer::bdf2`] (`#2226`): `B = c
/// B_n + beta dt f(Y)` per cell (molar abundances, mol g^-1), the step's
/// change less the mixing's (see [`Composer::record_increment`]) plus the
/// response corrector's change, with the step's start age (s), its step
/// (s) and the cell masses of its mesh (g, surface first).
#[derive(Clone, Debug, Default)]
struct Increment {
    age: f64,
    dt: f64,
    dm: Vec<f64>,
    b: Vec<Vec<f64>>,
}

/// The accepted step's [`Increment`] (`B_n` of the current step) and the
/// last solve's (`B` of a try of the current step, accepted once the next
/// step starts where it ended).
#[derive(Clone, Debug, Default)]
struct Increments {
    accepted: Option<Increment>,
    last: Option<Increment>,
    held: Option<Held>,
}

/// The cells a BDF2 solve put on backward Euler, with its start age (s),
/// step (s) and cell masses (g): a later pass of the same step on the
/// same mesh (the response corrector's) starts with them on backward
/// Euler instead of finding them again in a second round.
#[derive(Clone, Debug)]
struct Held {
    age: f64,
    dt: f64,
    dm: Vec<f64>,
    be: Vec<bool>,
}

/// A finished BDF2 solve's inputs to its burn increment, per cell: the
/// start `y0` (`Y_n`, mol g^-1), the two-step start `start` (`Y_n + c
/// B_n`), the network rates `f` of the last iterate (mol g^-1 s^-1), the
/// burn step `dt_r` (s) and whether the cell mixes (`mixed`).
struct Ends<'a, const N: usize> {
    y0: &'a [[f64; N]],
    start: &'a [[f64; N]],
    f: &'a [[f64; N]],
    dt_r: &'a [f64],
    mixed: &'a [bool],
}

/// The step ratio `w` and the previous burn increment per cell on the
/// current mesh, for [`Composer::bdf2`].
type Previous<const N: usize> = (f64, Vec<[f64; N]>);

/// One composition solve's outcome: the burn measure, or the cells whose
/// BDF2 solution is negative (the state then untouched).
enum Pass {
    Done(f64),
    Negative(Vec<bool>),
}

/// The weights `(c, beta)` of [`Composer::bdf2`] at step ratio `w = dt /
/// dt_prev`: `c = w^2 / (1 + 2w)` (BDF2's `b`, `a = 1 + c`) and `beta =
/// (1 + w) / (1 + 2w)`.
fn increment_weights(w: f64) -> (f64, f64) {
    let den = 1.0 + 2.0 * w;
    (w * w / den, (1.0 + w) / den)
}

/// Whether an end age `end` (s) is the start `age` of the current step, to
/// the rounding of summed ages.
fn ends_at(end: f64, age: f64) -> bool {
    (end - age).abs() <= 1e-9 * age.abs().max(1.0)
}

/// `v` (per cell, `N` values, on cells of masses `dm_old`, surface first)
/// on the cells `dm_new`, conservatively in mass from the centre: a new
/// cell inside one old cell (to `1e-12` of its mass) takes its value, any
/// other the mass average over the old cells it overlaps. Mass beyond the
/// old mesh takes the outer cell's value.
fn remap_cells<const N: usize>(
    dm_old: &[f64],
    v: &[[f64; N]],
    dm_new: &[f64],
) -> Vec<[f64; N]> {
    // Cell faces as masses from the centre: `[inner, outer)` per cell.
    let faces = |dm: &[f64]| -> Vec<(f64, f64)> {
        let mut out = vec![(0.0, 0.0); dm.len()];
        let mut below = 0.0;
        for k in (0..dm.len()).rev() {
            out[k] = (below, below + dm[k]);
            below += dm[k];
        }
        out
    };
    let (fo, fnew) = (faces(dm_old), faces(dm_new));
    let no = dm_old.len();
    // The old cells overlapping a new cell `[lo, hi)` are a run `k0..k1`:
    // inner faces fall with `k`, so `fo[k].0 < hi - tol` holds from some
    // `k0` on, and outer faces fall too, so `fo[k].1 > lo + tol` holds up
    // to some index. `k0` moves inward with the new cells; it may also
    // step back, so the run is exactly the cells both tests pass.
    let mut k0 = 0usize;
    (0..dm_new.len())
        .map(|j| {
            let (lo, hi) = fnew[j];
            let tol = 1e-12 * dm_new[j];
            while k0 < no && fo[k0].0 >= hi - tol {
                k0 += 1;
            }
            while k0 > 0 && fo[k0 - 1].0 < hi - tol {
                k0 -= 1;
            }
            let mut k1 = k0;
            while k1 < no && fo[k1].1 > lo + tol {
                k1 += 1;
            }
            match k1 - k0 {
                0 => v[0],
                1 => v[k0],
                _ => {
                    let mut acc = [0.0; N];
                    let mut mass = 0.0;
                    for k in k0..k1 {
                        let m = fo[k].1.min(hi) - fo[k].0.max(lo);
                        mass += m;
                        for i in 0..N {
                            acc[i] += m * v[k][i];
                        }
                    }
                    std::array::from_fn(|i| acc[i] / mass)
                }
            }
        })
        .collect()
}

/// `(remesh count, cell-centre mass fractions)` of a start state.
type StartMesh = (u64, Vec<f64>);

/// Cell-centre mass fractions `q = m / M` measured from the centre. The
/// wind keeps a cell's `q` (its mass map redistributes the loss over the
/// cells), so the previous start state is matched to the current one in
/// `q` (`#2225`): in mass from the centre, a step's loss (the whole mass
/// of the outer few hundred cells under the boundary refinement) put the
/// previous values of deeper cells against the current outer ones, a
/// spurious change of `ln T` by up to 3.5 that the extrapolation then
/// multiplied.
fn centre_fractions(dm: &[f64]) -> Vec<f64> {
    let mut m = vec![0.0; dm.len()];
    let mut below = 0.0;
    for k in (0..dm.len()).rev() {
        m[k] = below + 0.5 * dm[k];
        below += dm[k];
    }
    for v in &mut m {
        *v /= below;
    }
    m
}

/// `v` given at increasing-outward coordinates `m_old` (surface first, so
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
        c.response = self.response;
        c.burn_row_compose = self.burn_row_compose;
        c.burn_row_cell_tol = self.burn_row_cell_tol;
        c.burn_row_l1_tol = self.burn_row_l1_tol;
        c.burn_row_max_sweeps = self.burn_row_max_sweeps;
        c.burn_row_trace_model = self.burn_row_trace_model;
        c.q_per_mol = self.q_per_mol.clone();
        c.burn_record.clone_from(&self.burn_record);
        c.scheme_record.clone_from(&self.scheme_record);
        c.split_error = Arc::clone(&self.split_error);
        c.dt_hint = self.dt_hint.clone();
        c.regrowth = self.regrowth.clone();
        c.mesh_generation.clone_from(&self.mesh_generation);
        c.block = self.block.clone();
        c.quiet_rule = self.quiet_rule;
        c.audit = self.audit;
        c.safeguards = self.safeguards.clone();
        c.xa_limits = self.xa_limits;
        c.bdf2 = self.bdf2;
        c.bdf2_by_core = self.bdf2_by_core;
        c.mismatch_gate = self.mismatch_gate;
        c.pass_trigger = self.pass_trigger;
        c.trigger = Arc::clone(&self.trigger);
        c
    }
}

/// Sign changes in a row of the central temperature's step change after
/// which the swing trigger turns the corrector pass on, and calm passes in
/// a row after which it turns it off ([`TriggerState`], `#2226`).
pub const TRIGGER_COUNT: f64 = 3.0;

/// What the swing trigger ([`Composer::pass_trigger`], `#2226`) carries
/// from one accepted step to the next (and a restart must keep): the
/// step's central `ln T`, its change from the step before, the sign
/// changes of that change in a row, the calm passes in a row, and whether
/// the next step runs the pass.
///
/// A swing of the operator splitting shows as the central temperature
/// going up and down on alternate steps. The trigger turns the pass on
/// after [`TRIGGER_COUNT`] sign changes in a row, and off after as many
/// passes in a row whose `lambda` (the second pass's move of the
/// burn-weighted `ln T` over the first pass's miss) stayed below its value
/// with no sign change: a pass with `lambda` near 0.5 or above is needed,
/// since the split step's lag then amplifies the swing
/// (`lambda / (1 - lambda) >= 1`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TriggerState {
    /// The step's central `ln T` (0 before the first step of a run).
    pub tc: f64,
    /// Its change from the step before.
    pub dtc: f64,
    /// Sign changes of `dtc` in a row.
    pub flips: f64,
    /// Passes in a row with `|lambda|` below the trigger's value and no
    /// sign change.
    pub calm: f64,
    /// Whether the next step runs the pass.
    pub on: bool,
}

impl TriggerState {
    /// The change to central `ln T` `tc` and the sign changes in a row;
    /// none on the first step of a run.
    fn change(self, tc: f64) -> (f64, f64) {
        #[allow(clippy::float_cmp)] // exactly the default: never written
        let dtc = if self.tc == 0.0 { 0.0 } else { tc - self.tc };
        let flips = if self.dtc * dtc < 0.0 {
            self.flips + 1.0
        } else {
            0.0
        };
        (dtc, flips)
    }

    /// After the first structure solve of a try from the accepted state
    /// `self`, with central `ln T` `tc`: whether the second pass runs, and
    /// the try's state.
    #[must_use]
    pub fn first(self, tc: f64) -> (bool, Self) {
        let (dtc, flips) = self.change(tc);
        let go = self.on || self.flips >= TRIGGER_COUNT;
        let calm = if go { self.calm } else { 0.0 };
        (
            go,
            Self {
                tc,
                dtc,
                flips,
                calm,
                on: go,
            },
        )
    }

    /// After the second structure solve of a try from the accepted state
    /// `self`, whose first solve left `try_state`, with central `ln T`
    /// `tc` and the pass's `lambda`; `off` is the trigger's value.
    #[must_use]
    pub fn second(
        self,
        try_state: Self,
        tc: f64,
        lambda: f64,
        off: f64,
    ) -> Self {
        let (dtc, flips) = self.change(tc);
        let calm = if lambda.abs() < off && flips == 0.0 {
            try_state.calm + 1.0
        } else {
            0.0
        };
        Self {
            tc,
            dtc,
            flips,
            calm,
            on: calm < TRIGGER_COUNT,
        }
    }
}

/// The swing trigger's memory: the last accepted step's state and the
/// current try's, keyed by the try's end age. The try's state becomes the
/// accepted one when the next try starts at that age, and is dropped
/// otherwise (the try was rejected).
#[derive(Debug, Clone, Default)]
pub struct TriggerMem {
    /// The last accepted step's state.
    pub committed: TriggerState,
    /// The current try's end age and state.
    pub pending: Option<(f64, TriggerState)>,
    /// The current try's end age, `age + dt` as the engine commits it.
    end: f64,
}

impl TriggerMem {
    /// A try from `age` (s) with step `dt` (s) begins: the previous try's
    /// state is accepted if it ended at `age`, and dropped otherwise.
    pub fn begin(&mut self, age: f64, dt: f64) {
        #[allow(clippy::float_cmp)] // the committed end age, bit for bit
        if let Some((end, s)) = self.pending.take() {
            if end == age {
                self.committed = s;
            }
        }
        self.end = age + dt;
    }

    /// Records the current try's state.
    pub fn record(&mut self, s: TriggerState) {
        self.pending = Some((self.end, s));
    }

    /// The current try was accepted: its state becomes the committed one.
    /// [`TriggerMem::begin`] cannot tell an accepted try from a rejected
    /// one when a step below half an ulp of the age leaves the age as it
    /// was (`#2226`).
    pub fn accept(&mut self) {
        if let Some((_, s)) = self.pending.take() {
            self.committed = s;
        }
    }

    /// The current try was rejected: its state is dropped.
    pub fn reject(&mut self) {
        self.pending = None;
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

/// The audit's stopped iterate, its burn rates, the stopping correction
/// and the iterations added so far.
type AuditStart<const N: usize> = (Vec<[f64; N]>, Vec<[f64; N]>, f64, u32);

/// Correction at which the audit takes an iterate as converged.
pub const AUDIT_STOP: f64 = 1e-12;

/// Most iterations the audit adds to one solve.
const AUDIT_ITERATIONS: u32 = 60;

/// The error a correction `step` leaves in quiet zones (`#2228`).
///
/// A quiet zone `k` was solved with `I` in place of its reaction block
/// `B_k`; with `rho_k` the largest row sum of `|B_k - I|`, the error left
/// after a correction `c` is about `rho_k / (1 - rho_k) c` beside the
/// Newton part `c^2`. Zones couple through mixing, so within a mixed
/// region (a run of zones joined by nonzero `lo`, `up`) the largest
/// `rho / (1 - rho)` of its quiet zones multiplies the largest correction
/// of the region. Zones with `rho_k > delta` were solved in full and add
/// nothing. Returns the largest value over the regions (mass fraction).
fn quiet_error<const N: usize, const NN: usize>(
    blk: &Blocks,
    a: &[f64; N],
    lo: &[f64],
    up: &[f64],
    step: &[[f64; N]],
    delta: f64,
) -> f64 {
    let nz = blk.len() / NN;
    let (mut worst, mut q, mut c) = (0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..nz {
        if k > 0 && lo[k] == 0.0 && up[k - 1] == 0.0 {
            worst = worst.max(q * c);
            (q, c) = (0.0, 0.0);
        }
        let bk = &blk[k * NN..(k + 1) * NN];
        let mut rho: f64 = 0.0;
        for i in 0..N {
            let mut row = 0.0;
            for j in 0..N {
                let id = if i == j { 1.0 } else { 0.0 };
                row += (bk[j * N + i] - id).abs();
            }
            rho = rho.max(row);
        }
        if rho <= delta {
            q = q.max(rho / (1.0 - rho));
        }
        for i in 0..N {
            c = c.max((a[i] * step[k][i]).abs());
        }
    }
    worst.max(q * c)
}

impl Composer {
    /// The Newton correction from the reaction blocks `B_k` in `blk`, the
    /// couplings and the residual, by [`crate::block_solve`] with
    /// [`Composer::block`]. No flux crosses the surface or the centre, so
    /// `lo_0` and `up_{nz-1}` are zero (as the LU kernel requires).
    fn block_solve<const N: usize, const NN: usize>(
        &self,
        lo: &[f64],
        up: &[f64],
        blk: Blocks,
        r: &[[f64; N]],
    ) -> Result<(Vec<[f64; N]>, Arc<BlockSystem>), EngineError> {
        let nz = r.len();
        debug_assert_eq!(blk.len(), nz * NN);
        let (mut lo, mut up) = (lo.to_vec(), up.to_vec());
        lo[0] = 0.0;
        up[nz - 1] = 0.0;
        let sys = Arc::new(BlockSystem {
            n: N,
            b: blk,
            lo,
            up,
            r: r.iter().flatten().copied().collect(),
        });
        let sol = block_solve::solve_with(
            &sys,
            &self.block,
            Some(spyres_next_micro::pool::global()),
        )
        .map_err(|f| {
            let (what, k) = match f {
                BlockFailure::Singular(k) => ("singular block", k),
                BlockFailure::NonFinite(k) => ("non-finite block solve", k),
            };
            recoverable(
                SolveError::Linear(LinearError::Singular { zone: k }),
                format!("{what} at zone {k}"),
            )
        })?;
        if sol.quiet_zones > 0 {
            self.safeguards
                .record(|t| t.quiet_zones += sol.quiet_zones as u64);
        }
        let (zones, _) = sol.d.as_chunks::<N>();
        Ok((zones.to_vec(), sys))
    }

    /// A composer over `net`.
    #[must_use]
    pub fn new(net: Arc<StarNetwork>, x_floor: f64) -> Self {
        let q_per_mol = load_q_per_mol(&net.species);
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
            response: None,
            burn_row_compose: false,
            burn_row_cell_tol: response::BURN_ROW_GAP_TOL,
            burn_row_l1_tol: response::BURN_ROW_L1_TOL,
            burn_row_max_sweeps: 4,
            burn_row_trace_model: None,
            q_per_mol,
            burn_record: None,
            scheme_record: None,
            response_try: Mutex::new(ResponseTry::default()),
            split_error: Arc::new(Mutex::new(0.0)),
            dt_hint: crate::time::StepHint::default(),
            regrowth: crate::time::Regrowth::default(),
            mesh_generation: None,
            block: block_solve::Settings::new(Kernel::Lu),
            quiet_rule: true,
            audit: false,
            safeguards: crate::safeguards::Safeguards::default(),
            xa_limits: XaLimits::default(),
            start_meshes: Mutex::new([None, None]),
            bdf2: false,
            bdf2_by_core: false,
            increments: Mutex::new(Increments::default()),
            mismatch_gate: None,
            pass_trigger: None,
            trigger: Arc::new(Mutex::new(TriggerMem::default())),
            trigger_track: Mutex::new((Vec::new(), Vec::new())),
            op_split: None,
            neg_xa_retry: None,
            burn_composition: true,
            mix_composition: true,
            gate_try: Mutex::new((0.0, 0.0, false)),
        }
    }

    /// The degeneracy `[eta, d/d ln rho, d/d ln T]` per zone at `ln_rho`,
    /// `ln_t` with `state`'s composition, for the weak rates (#2205): the
    /// EOS value at `state`'s own `rho`, `T` (from the side table where it
    /// is current), moved to `ln_rho`, `ln_t` at first order in its
    /// partials. Zeros when the network does not read `eta`.
    ///
    /// The shift starts from `state`, the state whose EOS gives the value:
    /// the start of a first pass, the structure's solved state in a
    /// corrector pass (whose `ln_rho`, `ln_t` are that state's own, so the
    /// shift is zero). A caller passes the state it took `ln_rho`, `ln_t`
    /// against and never shifts an already shifted value.
    ///
    /// `eta` is held over the solve, as `rho` and `T` are, so its change
    /// with the composition the solve produces (burning and mixing) is left
    /// out: a small departure of the composer from MESA, which evaluates
    /// the network at each iterate's EOS. Over a split-burned cell's burn
    /// at 20M model 2099 that change is at most 6.2e-3 (mean 3.5e-4).
    ///
    /// # Errors
    /// As [`StarNetwork::eta_of`].
    fn eta_at(
        &self,
        state: &State,
        ln_rho: &[f64],
        ln_t: &[f64],
    ) -> Result<Vec<[f64; 3]>, EngineError> {
        let eta = self.net.eta_of(state).map_err(err)?;
        Ok((0..state.n_zones())
            .map(|k| {
                let [e, er, et] = eta[k];
                let (dr, dt) =
                    (ln_rho[k] - state.ln_rho[k], ln_t[k] - state.ln_t[k]);
                if dr == 0.0 && dt == 0.0 {
                    [e, er, et]
                } else {
                    [e + er * dr + et * dt, er, et]
                }
            })
            .collect())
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
    fn clean<const N: usize>(
        &self,
        y: &[[f64; N]],
        a: &[f64; N],
        min_limit: f64,
        sum_limit: f64,
        iteration: u32,
    ) -> Result<(Vec<[f64; N]>, Vec<[f64; N]>), EngineError> {
        let mut xc = vec![[0.0; N]; y.len()];
        let mut yc = y.to_vec();
        for (k, yk) in y.iter().enumerate() {
            let x: [f64; N] = std::array::from_fn(|i| a[i] * yk[i]);
            self.xa_limits
                .clean(k, &x, min_limit, sum_limit, &mut xc[k])
                .map_err(|r| {
                    let cause = usize::from(matches!(r, Rejection::Sum { .. }));
                    self.safeguards.record(|t| t.compose_rejected[cause] += 1);
                    if matches!(r, Rejection::Negative { .. }) {
                        if let Some(flag) = &self.neg_xa_retry {
                            flag.store(
                                true,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                    }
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
                    recoverable(
                        SolveError::Diverged {
                            iteration,
                            detail: None,
                        },
                        detail,
                    )
                })?;
            if xc[k]
                .iter()
                .zip(&x)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                for i in 0..N {
                    yc[k][i] = xc[k][i] / a[i];
                }
            }
        }
        Ok((xc, yc))
    }

    /// Intermediate Newton iterate cleaning: clamps transient negative mass
    /// fractions to `0.0` so the network sees physical `xc >= 0` without
    /// rejecting the try on a transient intermediate overshoot (`#2228`).
    /// `sum_xa_hard_limit` stays enforced, and the returned bool reports
    /// whether any raw `X < min_limit` was seen (allowing up to 80 iterations
    /// to reach a positive converged state). The converged solution at the end
    /// of the solve is still strictly checked by [`Self::clean`].
    #[allow(clippy::type_complexity)]
    fn clean_iterate<const N: usize>(
        &self,
        y: &[[f64; N]],
        a: &[f64; N],
        min_limit: f64,
        sum_limit: f64,
        iteration: u32,
    ) -> Result<(Vec<[f64; N]>, Vec<[f64; N]>, bool), EngineError> {
        let mut xc = vec![[0.0; N]; y.len()];
        let mut yc = y.to_vec();
        let mut had_below_min = false;
        for (k, yk) in y.iter().enumerate() {
            let x: [f64; N] = std::array::from_fn(|i| a[i] * yk[i]);
            let mut x_phys = x;
            for &xi in &x {
                if xi < min_limit {
                    had_below_min = true;
                    break;
                }
            }
            for xi in &mut x_phys {
                if *xi < 0.0 {
                    *xi = 0.0;
                }
            }
            self.xa_limits
                .clean(k, &x_phys, min_limit, sum_limit, &mut xc[k])
                .map_err(|r| {
                    let cause = usize::from(matches!(r, Rejection::Sum { .. }));
                    self.safeguards.record(|t| t.compose_rejected[cause] += 1);
                    let detail = match r {
                        Rejection::Negative { cell, species, x } => format!(
                            "some xa < min_xa_hard_limit: cell {cell}, species {species}, X {x:e} < {min_limit:e}"
                        ),
                        Rejection::Sum { cell, sum } => format!(
                            "mass fractions > sum_xa_hard_limit: cell {cell}, sum {sum:e}"
                        ),
                    };
                    recoverable(
                        SolveError::Diverged {
                            iteration,
                            detail: None,
                        },
                        detail,
                    )
                })?;
            if xc[k]
                .iter()
                .zip(&x)
                .any(|(u, v)| u.to_bits() != v.to_bits())
            {
                for i in 0..N {
                    yc[k][i] = xc[k][i] / a[i];
                }
            }
        }
        Ok((xc, yc, had_below_min))
    }

    /// During a remesh (`#2225`): the latest start state, which the next
    /// step's prediction extrapolates from, taken onto the new mesh by
    /// `carry` (the remesher's own reconstruction and energy-solve shift,
    /// as for the current state), so that the two starts' reconstruction
    /// errors cancel in their difference. Recorded as of the new mesh;
    /// when `carry` cannot take it, the prediction interpolates it in `q`
    /// as before.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when `carry` fails.
    pub fn carry_starts(
        &self,
        new_dm: &[f64],
        carry: &mut CarryFn<'_>,
    ) -> Result<(), EngineError> {
        let Some(g) = self
            .mesh_generation
            .as_ref()
            .map(|g| g.load(Ordering::Acquire))
        else {
            return Ok(());
        };
        let mut starts = self
            .starts
            .lock()
            .map_err(|_| err("poisoned start states".into()))?;
        let mut meshes = self
            .start_meshes
            .lock()
            .map_err(|_| err("poisoned start meshes".into()))?;
        let Some((age, lr, lt)) = starts[0].clone() else {
            return Ok(());
        };
        if let Some((r, t)) = carry(&lr, &lt)? {
            starts[0] = Some((age, r, t));
            meshes[0] = Some((g, centre_fractions(new_dm)));
        }
        Ok(())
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

    /// After a rejected try: drops the corrector's pass record. A redo
    /// repeats the try at the same `age` and `dt`, and the record would
    /// make its first pass a second one.
    pub fn on_reject(&self) {
        if let Ok(mut p) = self.passes.lock() {
            *p = None;
        }
        if let Ok(mut m) = self.trigger.lock() {
            m.reject();
        }
    }

    /// Drops the burn increments of [`Composer::bdf2`]: after a step accepted
    /// without it (`bdf2_by_core`), they are not the previous step's.
    pub(crate) fn forget_increments(&self) {
        if let Ok(mut g) = self.increments.lock() {
            *g = Increments::default();
        }
    }

    /// After an accepted try: drops the corrector's pass record and
    /// commits the swing trigger's try state. The record is keyed by the
    /// try's start age and step, and a step below half an ulp of the age
    /// (a helium shell flash on a white dwarf: 0.36 s at 1.2e16 s) leaves the next step
    /// at the same age: with the same step, its first pass was taken for
    /// a skipped second pass of the last one, and the try was accepted
    /// without a composition or structure solve (`#2226`).
    pub fn on_accept(&self) {
        if let Ok(mut p) = self.passes.lock() {
            *p = None;
        }
        if let Ok(mut m) = self.trigger.lock() {
            m.accept();
        }
    }

    /// Memory carried between steps, for a restart snapshot: the two start
    /// states (each a tag then `age`, `ln rho`, `ln T`) and the change
    /// memory (a tag then `age`, `dt` and the changes of the last solve; a
    /// tag then the changes and `dt` of the previous accepted step), with
    /// [`Composer::bdf2`] the two burn increments ([`Increments`]), in the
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
        if self.bdf2 || self.bdf2_by_core {
            // The burn increments (`#2226`): `age`, `dt`, the cell masses
            // and the increments flattened cell by cell.
            let g = self
                .increments
                .lock()
                .map_or_else(|_| Increments::default(), |g| g.clone());
            for e in [&g.accepted, &g.last] {
                w.tag(e.is_some());
                if let Some(e) = e {
                    let flat: Vec<f64> =
                        e.b.iter().flatten().copied().collect();
                    w.num(e.age).num(e.dt).vec(&e.dm).vec(&flat);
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
        let mut inc = Increments::default();
        if self.bdf2 || self.bdf2_by_core {
            for e in [&mut inc.accepted, &mut inc.last] {
                if r.tag()? {
                    let (age, dt, dm, flat) =
                        (r.num()?, r.num()?, r.vec()?, r.vec()?);
                    let ns = self.net.species.n();
                    if flat.len() != ns * dm.len() {
                        return Err("burn increment: ragged values".into());
                    }
                    let b =
                        flat.chunks_exact(ns).map(<[f64]>::to_vec).collect();
                    *e = Some(Increment { age, dt, dm, b });
                }
            }
        }
        r.finish()?;
        *self
            .increments
            .lock()
            .map_err(|_| "poisoned burn increments")? = inc;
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

    /// Predicted end-of-step `(ln rho, ln T)` per cell, and whether they
    /// were extrapolated; the start values on the first step or after a
    /// change of the number of cells on a fixed mesh. After a remesh
    /// (`mesh_generation`), the previous start state is first interpolated
    /// in mass fraction onto the current mesh ([`centre_fractions`]).
    #[allow(clippy::type_complexity)]
    fn predict(
        &self,
        state: &State,
        dt: f64,
    ) -> Result<(Vec<f64>, Vec<f64>, bool), EngineError> {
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
            meshes[0] = generation.map(|g| (g, centre_fractions(&state.dm)));
        }
        let nz = state.n_zones();
        let moved = match (generation, &meshes[1]) {
            (Some(g), Some((g1, m1))) if *g1 != g => Some(m1),
            _ => None,
        };
        let remapped;
        let prev = match (&starts[1], moved) {
            (Some((age, lr, lt)), Some(m1)) if lr.len() == m1.len() => {
                let m = centre_fractions(&state.dm);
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
                    true,
                ))
            }
            _ => Ok((state.ln_rho.clone(), state.ln_t.clone(), false)),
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
    ///
    /// With [`Composer::response`], a second pass whose first pass
    /// estimated the neglected burn energy at or below the threshold
    /// ([`Composer::after_structure`]) leaves `state` alone, sets the
    /// splitting error to that estimate, asks for the structure solve
    /// after it to be skipped ([`Composer::take_skipped`]) and returns the
    /// first pass's burn measure.
    pub fn advance<P: MathPolicy>(
        &self,
        state: &mut State,
        a: &[f64],
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<f64, EngineError> {
        // Neither burning nor mixing: MESA leaves the abundances out of the
        // solve (`do_chem = do_burn .or. do_mix`, `struct_burn_mix.f90:
        // 139-144`), so no mass fraction moves, not even by the clean-up.
        if !self.burn_composition && !self.mix_composition {
            self.keep_first_structure_if_still(state, dt)?;
            return Ok(0.0);
        }
        // `mix_factor = 0`: no face mixes the composition.
        let still;
        let a = if self.mix_composition {
            a
        } else {
            still = vec![0.0; a.len()];
            &still
        };
        if let Some(os) = &self.op_split {
            // A later pass of the same try restores the first pass's start,
            // which is already burned.
            if !self.later_pass(state, dt) {
                os.burn(state, dt, work)?;
            }
        }
        if self.response.is_none()
            && self.mismatch_gate.is_none()
            && self.pass_trigger.is_none()
        {
            let first = self.later_pass(state, dt).then(|| state.x.clone());
            let burn = self.solve_n::<P>(state, a, dt, work)?;
            if first.is_some_and(|x| same_bits(&x, &state.x)) {
                self.keep_first_structure()?;
            }
            return Ok(burn);
        }
        #[allow(clippy::float_cmp)]
        let second = self.corrector
            && self.passes.lock().ok().and_then(|p| {
                p.as_ref().map(|(a, h, _, _, n)| {
                    *a == state.age && *h == dt && *n >= 1
                })
            }) == Some(true);
        let mut t = self
            .response_try
            .lock()
            .map_err(|_| err("poisoned response memory".into()))?;
        if second && !t.go {
            t.skipped = true;
            if let Ok(mut se) = self.split_error.lock() {
                // The gate has no splitting estimate for a skipped pass.
                *se = if self.response.is_some() {
                    t.estimate
                } else {
                    0.0
                };
            }
            self.safeguards.record(|s| s.response_skipped += 1);
            return Ok(t.first_burn);
        }
        if !second {
            t.go = false;
            t.pass = 0;
            if self.pass_trigger.is_some() {
                self.trigger
                    .lock()
                    .map_err(|_| err("poisoned trigger memory".into()))?
                    .begin(state.age, dt);
            }
        }
        drop(t);
        let burn = self.solve_n::<P>(state, a, dt, work)?;
        let mut t = self
            .response_try
            .lock()
            .map_err(|_| err("poisoned response memory".into()))?;
        if second {
            self.safeguards.record(|s| s.response_passes += 1);
        } else {
            t.first_burn = burn;
            if self.mismatch_gate.is_some() {
                let e = self.safeguards.tally().burn_energy_last;
                if let Ok(mut g) = self.gate_try.lock() {
                    *g = (e, dt, true);
                }
            }
        }
        Ok(burn)
    }

    /// Marks the structure solve after this pass as skipped
    /// ([`Composer::take_skipped`]): the pass left the composition exactly
    /// as the try's first pass did, so the first structure solve already
    /// answers the same equations. Solving them again gains nothing and can
    /// fail (cold planets, where nothing burns).
    fn keep_first_structure(&self) -> Result<(), EngineError> {
        self.response_try
            .lock()
            .map_err(|_| err("poisoned response memory".into()))?
            .skipped = true;
        self.safeguards.record(|s| s.response_skipped += 1);
        Ok(())
    }

    /// For a try that neither burns nor mixes: remembers its first pass and
    /// keeps the first structure solve on the later ones.
    fn keep_first_structure_if_still(
        &self,
        state: &State,
        dt: f64,
    ) -> Result<(), EngineError> {
        if !self.corrector {
            return Ok(());
        }
        if self.later_pass(state, dt) {
            return self.keep_first_structure();
        }
        *self
            .passes
            .lock()
            .map_err(|_| err("poisoned pass memory".into()))? =
            Some((state.age, dt, Vec::new(), Vec::new(), 1));
        Ok(())
    }

    /// Whether this call is a later (corrector) pass of the try that
    /// started at `state.age` with step `dt`.
    #[allow(clippy::float_cmp)]
    fn later_pass(&self, state: &State, dt: f64) -> bool {
        self.corrector
            && self.passes.lock().ok().and_then(|p| {
                p.as_ref().map(|(a, h, _, _, n)| {
                    *a == state.age && *h == dt && *n >= 1
                })
            }) == Some(true)
    }

    /// [`Composer::solve`] for the network's species count, one of
    /// [`SIZES`]; any other count, or a state with another count than the
    /// network's, is an error.
    fn solve_n<P: MathPolicy>(
        &self,
        state: &mut State,
        a: &[f64],
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<f64, EngineError> {
        let n = self.net.species.n();
        if state.x.n_species() != n {
            return Err(err(format!(
                "state has {} species; the network has {n}",
                state.x.n_species()
            )));
        }
        match n {
            4 => self.solve::<P, 4, 16, 12>(state, a, dt, work),
            8 => self.solve::<P, 8, 64, 24>(state, a, dt, work),
            9 => self.solve::<P, 9, 81, 27>(state, a, dt, work),
            10 => self.solve::<P, 10, 100, 30>(state, a, dt, work),
            11 => self.solve::<P, 11, 121, 33>(state, a, dt, work),
            12 => self.solve::<P, 12, 144, 36>(state, a, dt, work),
            13 => self.solve::<P, 13, 169, 39>(state, a, dt, work),
            16 => self.solve::<P, 16, 256, 48>(state, a, dt, work),
            18 => self.solve::<P, 18, 324, 54>(state, a, dt, work),
            21 => self.solve::<P, 21, 441, 63>(state, a, dt, work),
            22 => self.solve::<P, 22, 484, 66>(state, a, dt, work),
            24 => self.solve::<P, 24, 576, 72>(state, a, dt, work),
            25 => self.solve::<P, 25, 625, 75>(state, a, dt, work),
            26 => self.solve::<P, 26, 676, 78>(state, a, dt, work),
            29 => self.solve::<P, 29, 841, 87>(state, a, dt, work),
            80 => self.solve::<P, 80, 6400, 240>(state, a, dt, work),
            _ => self.solve_dyn::<P>(state, a, dt, work),
        }
    }

    /// Dynamic species-count composition solve for any network whose count is
    /// not in [`SIZES`] (for example `adjust_net`'s adaptive networks up to
    /// 62+ species), using [`block_solve::Dyn`]. All 16 fixed counts in
    /// [`SIZES`] continue to run their monomorphized kernels untouched.
    #[allow(clippy::too_many_lines)]
    fn solve_dyn<P: MathPolicy>(
        &self,
        state: &mut State,
        a: &[f64],
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<f64, EngineError> {
        let _timer = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::Compose,
        );
        if self.bdf2 {
            return Err(err(format!(
                "compose::solve_dyn ({} species): BDF2 is only supported for \
                 fixed compose::SIZES {SIZES:?}",
                self.net.species.n()
            )));
        }
        if self.audit {
            return Err(err(format!(
                "compose::solve_dyn ({} species): audit mode is only supported \
                 for fixed compose::SIZES {SIZES:?}",
                self.net.species.n()
            )));
        }
        let sp = &self.net.species;
        let n = sp.n();
        let nn = n * n;
        let n3 = 3 * n;
        let mass_number: Vec<f64> = sp.a().to_vec();
        let (h1, he4) = (sp.h1, sp.he4);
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
        #[allow(clippy::float_cmp)]
        let second = self.corrector
            && self.passes.lock().ok().and_then(|p| {
                p.as_ref().map(|(age, h, _, _, cnt)| {
                    *age == state.age && *h == dt && *cnt >= 1
                })
            }) == Some(true);
        let (ln_rho, ln_t, extrapolated) = if second {
            if let Ok(p) = self.passes.lock() {
                if let Some((_, _, x0, _, _)) = p.as_ref() {
                    for s in 0..n {
                        state
                            .x
                            .species_mut(s)
                            .copy_from_slice(&x0[s * nz..(s + 1) * nz]);
                    }
                }
            }
            let _ = self.predict(state, dt)?;
            (state.ln_rho.clone(), state.ln_t.clone(), true)
        } else {
            if self.corrector {
                if let Ok(mut p) = self.passes.lock() {
                    let x0: Vec<f64> = (0..n)
                        .flat_map(|s| state.x.species(s).to_vec())
                        .collect();
                    *p = Some((state.age, dt, x0, Vec::new(), 0));
                }
            }
            self.predict(state, dt)?
        };
        let mut y0 = vec![0.0_f64; nz * n];
        for k in 0..nz {
            for i in 0..n {
                y0[k * n + i] = state.x.get(i, k) / mass_number[i];
            }
        }
        let mut y = y0.clone();
        let dt_r = vec![dt; nz];
        let dt_cells = Arc::new(dt_r.clone());
        let y0a = Arc::new(y0.clone());
        let (ln_rho_a, ln_t_a) =
            (Arc::new(ln_rho.clone()), Arc::new(ln_t.clone()));
        let eta_a = Arc::new(self.eta_at(state, &ln_rho, &ln_t)?);
        let keep_jac = self.response.is_some();
        let burn_row = self.burn_row_compose;
        let split: Option<Arc<Vec<bool>>> = match &self.op_split {
            Some(os) => {
                let rec = os.record()?;
                if rec.cells.len() != nz {
                    return Err(err(format!(
                        "op_split_burn: the try burned {} cells, the solve \
                         has {nz}",
                        rec.cells.len()
                    )));
                }
                Some(Arc::new(rec.cells))
            }
            None => None,
        };
        struct MemoDyn {
            y: Arc<Vec<f64>>,
            dydt: Vec<f64>,
            blk: Arc<BlockSystem>,
            jac: Vec<f64>,
            eps: Vec<[f64; 4]>,
            pp: Vec<f64>,
            eps_gross: Vec<f64>,
            d_eps_neu_dy: Vec<f64>,
        }
        let mut r = vec![0.0_f64; nz * n];
        let mut f_burn = vec![0.0_f64; nz * n];
        let mut memo: Option<Arc<MemoDyn>> = None;
        let log_tc = ln_t[nz - 1] / crate::consts::LN10;
        let min_limit = self.xa_limits.min_xa_hard_limit_at(log_tc);
        let sum_limit = self.xa_limits.sum_xa_hard_limit_at(log_tc);
        let mut it: u32 = 0;
        let mut had_transient_neg = false;
        let mut x_phys = vec![0.0_f64; n];
        let mut x_clean = vec![0.0_f64; n];
        let mut xc = vec![0.0_f64; nz * n];
        let mut yc = vec![0.0_f64; nz * n];
        let mut x_all = vec![0.0_f64; nz * n];
        let mut dx_all = vec![0.0_f64; nz * n];
        let mut step = vec![0.0_f64; nz * n];
        loop {
            it += 1;
            let max_it = if had_transient_neg { 80 } else { 40 };
            if it > max_it {
                break;
            }
            had_transient_neg = false;
            yc.copy_from_slice(&y);
            for k in 0..nz {
                let off = k * n;
                for i in 0..n {
                    let xi = mass_number[i] * y[off + i];
                    if xi < min_limit {
                        had_transient_neg = true;
                    }
                    x_phys[i] = if xi < 0.0 { 0.0 } else { xi };
                }
                self.xa_limits
                    .clean(k, &x_phys, min_limit, sum_limit, &mut x_clean)
                    .map_err(|rej| {
                        let cause =
                            usize::from(matches!(rej, Rejection::Sum { .. }));
                        self.safeguards
                            .record(|t| t.compose_rejected[cause] += 1);
                        let detail = match rej {
                            Rejection::Negative { cell, species, x } => {
                                format!(
                                "some xa < min_xa_hard_limit: cell {cell}, \
                                 species {species}, X {x:e} < {min_limit:e}"
                            )
                            }
                            Rejection::Sum { cell, sum } => format!(
                                "mass fractions > sum_xa_hard_limit: cell \
                                 {cell}, sum {sum:e}"
                            ),
                        };
                        recoverable(
                            SolveError::Diverged {
                                iteration: it,
                                detail: None,
                            },
                            detail,
                        )
                    })?;
                xc[off..off + n].copy_from_slice(&x_clean);
                let mut diff = false;
                for i in 0..n {
                    let raw = mass_number[i] * y[off + i];
                    if x_clean[i].to_bits() != raw.to_bits() {
                        diff = true;
                        break;
                    }
                }
                if diff {
                    for i in 0..n {
                        yc[off + i] = x_clean[i] / mass_number[i];
                    }
                }
            }
            let loop_timer = spyres_next_micro::timers::guard(
                spyres_next_micro::timers::Slot::ComposeNetLoop,
            );
            spyres_next_micro::timers::add(
                spyres_next_micro::timers::Slot::ComposeCalls,
                nz as u64,
            );
            let (y_used, blk, jac_all, eps_all, pp_all, eg_all, dn_all) = {
                let yraw = Arc::new(y.clone());
                let yy = Arc::new(yc.clone());
                let xca = Arc::new(xc.clone());
                let y_used = Arc::clone(&yy);
                let memo_prev = memo.take();
                let (y0a, lo2, up2) =
                    (Arc::clone(&y0a), Arc::clone(&lo), Arc::clone(&up));
                let (lr, lt) = (Arc::clone(&ln_rho_a), Arc::clone(&ln_t_a));
                let eta = Arc::clone(&eta_a);
                let (net, wss2) = (Arc::clone(&self.net), Arc::clone(&wss));
                let at_start = !extrapolated && it == 1;
                let sg = self.safeguards.clone();
                let dtc = Arc::clone(&dt_cells);
                let split = split.clone();
                let burn = self.burn_composition;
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
                        let lo_k = c * CHUNK;
                        let hi = ((c + 1) * CHUNK).min(nz);
                        let len = hi - lo_k;
                        let mut fb = Vec::with_capacity(len * n);
                        let mut rr = Vec::with_capacity(len * n);
                        let mut dd = Vec::with_capacity(len * nn);
                        let mut jj = Vec::with_capacity(if keep_jac {
                            len * nn
                        } else {
                            0
                        });
                        let mut eb = Vec::with_capacity(len);
                        let mut pq = Vec::with_capacity(len * n3);
                        let mut eg =
                            Vec::with_capacity(if burn_row { len } else { 0 });
                        let mut dn = Vec::with_capacity(if burn_row {
                            len * n
                        } else {
                            0
                        });
                        let mut xs = SpeciesMajor::zeros(n, 1);
                        let mut dydt = vec![0.0_f64; n];
                        let mut ppk = vec![0.0_f64; n3];
                        let mut dnk = vec![0.0_f64; n];
                        for k in lo_k..hi {
                            let off = k * n;
                            let reuse = memo.filter(|m| {
                                m.y[off..off + n]
                                    .iter()
                                    .zip(&y[off..off + n])
                                    .all(|(u, v)| u.to_bits() == v.to_bits())
                            });
                            let alone =
                                !burn || split.as_ref().is_some_and(|s| s[k]);
                            let (epsk, egk) = if alone {
                                for j in 0..n {
                                    for i in 0..n {
                                        dd.push(if i == j { 1.0 } else { 0.0 });
                                    }
                                }
                                if keep_jac {
                                    jj.extend(std::iter::repeat_n(0.0, nn));
                                }
                                dydt.fill(0.0);
                                ppk.fill(0.0);
                                dnk.fill(0.0);
                                ([0.0; 4], 0.0)
                            } else if let Some(m) = reuse {
                                dd.extend_from_slice(
                                    &m.blk.b[k * nn..(k + 1) * nn],
                                );
                                if keep_jac {
                                    jj.extend_from_slice(
                                        &m.jac[k * nn..(k + 1) * nn],
                                    );
                                }
                                dydt.copy_from_slice(&m.dydt[off..off + n]);
                                ppk.copy_from_slice(
                                    &m.pp[k * n3..(k + 1) * n3],
                                );
                                let egk =
                                    if burn_row { m.eps_gross[k] } else { 0.0 };
                                if burn_row {
                                    dnk.copy_from_slice(
                                        &m.d_eps_neu_dy[off..off + n],
                                    );
                                } else {
                                    dnk.fill(0.0);
                                }
                                (m.eps[k], egk)
                            } else {
                                let x = &xc[off..off + n];
                                for (i, &xi) in x.iter().enumerate() {
                                    xs.set(i, 0, xi);
                                }
                                let (abar, zbar) =
                                    abar_zbar(&net.species, &xs, 0);
                                if keep_jac {
                                    net.eval_zone::<P>(
                                        ws, x, lr[k], lt[k], abar, zbar,
                                        eta[k], zn,
                                    )
                                } else {
                                    net.eval_zone_compose::<P>(
                                        ws, x, lr[k], lt[k], abar, zbar,
                                        eta[k], zn,
                                    )
                                }
                                .map_err(
                                    |e| {
                                        let detail = format!(
                                            "network at zone {k}: {}",
                                            e.0
                                        );
                                        if at_start {
                                            return err(detail);
                                        }
                                        sg.record(|t| {
                                            t.compose_rejected[2] += 1;
                                        });
                                        recoverable(
                                            SolveError::Micro(
                                                MicroError::OutOfDomain {
                                                    provider:
                                                        "composition network",
                                                    zone: k,
                                                },
                                            ),
                                            detail,
                                        )
                                    },
                                )?;
                                dydt.copy_from_slice(&zn.dydt[..n]);
                                let jac = &zn.jac[..nn];
                                for j in 0..n {
                                    for i in 0..n {
                                        let mut v = -dtc[k] * jac[j * n + i];
                                        if i == j {
                                            v += 1.0;
                                        }
                                        dd.push(v);
                                    }
                                }
                                if keep_jac {
                                    jj.extend_from_slice(jac);
                                }
                                ppk.fill(0.0);
                                let mut epsk =
                                    [zn.eps_nuc, 0.0, 0.0, zn.eps_neu_total];
                                if keep_jac {
                                    ppk[..n].copy_from_slice(
                                        &zn.d_dydt_d_ln_rho[..n],
                                    );
                                    ppk[n..2 * n].copy_from_slice(
                                        &zn.d_dydt_d_ln_t[..n],
                                    );
                                    ppk[2 * n..]
                                        .copy_from_slice(&zn.d_eps_dy[..n]);
                                    epsk[1] = zn.d_eps_d_ln_rho;
                                    epsk[2] = zn.d_eps_d_ln_t;
                                }
                                let egk = if burn_row {
                                    net.gross_eps(ws, lt[k])
                                } else {
                                    0.0
                                };
                                dnk.fill(0.0);
                                if burn_row && zn.d_eps_neu_dy.len() >= n {
                                    dnk.copy_from_slice(&zn.d_eps_neu_dy[..n]);
                                }
                                (epsk, egk)
                            };
                            fb.extend_from_slice(&dydt);
                            for i in 0..n {
                                let mix_lo = if k > 0 {
                                    lo[k] * (y[(k - 1) * n + i] - y[off + i])
                                } else {
                                    0.0
                                };
                                let mix_up = if k + 1 < nz {
                                    up[k] * (y[(k + 1) * n + i] - y[off + i])
                                } else {
                                    0.0
                                };
                                rr.push(
                                    -(yr[off + i]
                                        - y0[off + i]
                                        - dtc[k] * dydt[i]
                                        - mix_lo
                                        - mix_up),
                                );
                            }
                            eb.push(epsk);
                            pq.extend_from_slice(&ppk);
                            if burn_row {
                                eg.push(egk);
                                dn.extend_from_slice(&dnk);
                            }
                        }
                        Ok::<_, EngineError>((fb, rr, dd, jj, eb, pq, eg, dn))
                    },
                );
                let mut parts = Vec::with_capacity(chunks.len());
                let mut jac_all =
                    Vec::with_capacity(if keep_jac { nz * nn } else { 0 });
                let mut eps_all = vec![[0.0; 4]; nz];
                let mut pp_all = vec![0.0_f64; nz * n3];
                let mut eg_all =
                    if burn_row { vec![0.0; nz] } else { Vec::new() };
                let mut dn_all = if burn_row {
                    vec![0.0_f64; nz * n]
                } else {
                    Vec::new()
                };
                for (c, res) in chunks.into_iter().enumerate() {
                    let (fb, rr, dd, jj, eb, pq, eg, dn) = res?;
                    let lo_k = c * CHUNK;
                    let len = eb.len();
                    eps_all[lo_k..lo_k + len].copy_from_slice(&eb);
                    pp_all[lo_k * n3..(lo_k + len) * n3].copy_from_slice(&pq);
                    if burn_row {
                        eg_all[lo_k..lo_k + len].copy_from_slice(&eg);
                        dn_all[lo_k * n..(lo_k + len) * n].copy_from_slice(&dn);
                    }
                    jac_all.extend_from_slice(&jj);
                    f_burn[lo_k * n..(lo_k + len) * n].copy_from_slice(&fb);
                    r[lo_k * n..(lo_k + len) * n].copy_from_slice(&rr);
                    parts.push(dd);
                }
                let blk = Blocks::from_parts(parts, nn);
                (y_used, blk, jac_all, eps_all, pp_all, eg_all, dn_all)
            };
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
            let (mut lo_s, mut up_s) = (lo.to_vec(), up.to_vec());
            lo_s[0] = 0.0;
            up_s[nz - 1] = 0.0;
            let sys = Arc::new(BlockSystem {
                n,
                b: blk,
                lo: lo_s,
                up: up_s,
                r: r.clone(),
            });
            let sol = block_solve::solve_with(
                &sys,
                &self.block,
                Some(spyres_next_micro::pool::global()),
            )
            .map_err(|f| {
                let (what, k) = match f {
                    BlockFailure::Singular(k) => ("singular block", k),
                    BlockFailure::NonFinite(k) => ("non-finite block solve", k),
                };
                recoverable(
                    SolveError::Linear(LinearError::Singular { zone: k }),
                    format!("{what} at zone {k}"),
                )
            })?;
            if sol.quiet_zones > 0 {
                self.safeguards
                    .record(|t| t.quiet_zones += sol.quiet_zones as u64);
            }
            let d = sol.d;
            let sblk = Arc::clone(&sys);
            memo = Some(Arc::new(MemoDyn {
                y: y_used,
                dydt: f_burn.clone(),
                blk: sys,
                jac: jac_all,
                eps: eps_all,
                pp: pp_all,
                eps_gross: eg_all,
                d_eps_neu_dy: dn_all,
            }));
            work.record(WorkEvent::Factorization, 1);
            drop(lin_timer);
            for k in 0..nz {
                let off = k * n;
                for i in 0..n {
                    x_all[off + i] = mass_number[i] * y[off + i];
                    dx_all[off + i] = mass_number[i] * d[off + i];
                }
            }
            let (lambda, limit) =
                self.xa_limits.damping(&x_all, &dx_all, n, min_limit);
            if !lambda.is_finite() {
                return Err(recoverable(
                    SolveError::Diverged {
                        iteration: it,
                        detail: None,
                    },
                    format!("non-finite damping factor at {limit:?}"),
                ));
            }
            let mut change: f64 = 0.0;
            for k in 0..nz {
                let off = k * n;
                for i in 0..n {
                    let s = lambda * d[off + i];
                    step[off + i] = s;
                    y[off + i] += s;
                    change = change.max((mass_number[i] * s).abs());
                }
            }
            if !change.is_finite() {
                let zone = (0..nz)
                    .find(|&k| {
                        d[k * n..(k + 1) * n].iter().any(|v| !v.is_finite())
                    })
                    .unwrap_or(0);
                return Err(recoverable(
                    SolveError::NonFinite { zone },
                    "non-finite Newton correction".into(),
                ));
            }
            let quiet_err = match self.block.quiet {
                Some(delta) => {
                    let (mut worst, mut q, mut c) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for k in 0..nz {
                        if k > 0 && lo[k] == 0.0 && up[k - 1] == 0.0 {
                            worst = worst.max(q * c);
                            (q, c) = (0.0, 0.0);
                        }
                        let bk = &sblk.b[k * nn..(k + 1) * nn];
                        let mut rho: f64 = 0.0;
                        for i in 0..n {
                            let mut row = 0.0;
                            for j in 0..n {
                                let id = if i == j { 1.0 } else { 0.0 };
                                row += (bk[j * n + i] - id).abs();
                            }
                            rho = rho.max(row);
                        }
                        if rho <= delta {
                            q = q.max(rho / (1.0 - rho));
                        }
                        for i in 0..n {
                            c = c.max((mass_number[i] * step[k * n + i]).abs());
                        }
                    }
                    worst.max(q * c)
                }
                _ => 0.0,
            };
            #[allow(clippy::float_cmp)]
            let stopped = change <= self.stop
                && lambda == 1.0
                && (!self.quiet_rule || quiet_err <= self.stop * self.stop);
            if stopped {
                let centre = nz - 1;
                let mut burn: f64 = 0.0;
                let mut at = (0, h1);
                for k in 0..nz {
                    let floor = if k == centre { self.x_floor } else { 1.0 };
                    for s in [h1, he4] {
                        let x = mass_number[s] * y[k * n + s];
                        let v = (dt * mass_number[s] * f_burn[k * n + s]).abs()
                            / x.max(floor);
                        if v > burn {
                            burn = v;
                            at = (k, s);
                        }
                    }
                }
                let mut moved = vec![0.0_f64; n];
                let mut moved_abs = vec![0.0_f64; n];
                let mut added = vec![0.0_f64; n];
                let mut mass = 0.0_f64;
                for k in 0..nz {
                    mass += state.dm[k];
                    let off = k * n;
                    for i in 0..n {
                        x_phys[i] = mass_number[i] * y[off + i];
                    }
                    self.xa_limits
                        .clean(k, &x_phys, min_limit, sum_limit, &mut x_clean)
                        .map_err(|rej| {
                            let cause = usize::from(matches!(
                                rej,
                                Rejection::Sum { .. }
                            ));
                            self.safeguards
                                .record(|t| t.compose_rejected[cause] += 1);
                            if matches!(rej, Rejection::Negative { .. }) {
                                if let Some(flag) = &self.neg_xa_retry {
                                    flag.store(
                                        true,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                }
                            }
                            let detail = match rej {
                                Rejection::Negative { cell, species, x } => {
                                    format!(
                                        "some xa < min_xa_hard_limit: cell \
                                         {cell}, species {species}, X {x:e} < \
                                         {min_limit:e}"
                                    )
                                }
                                Rejection::Sum { cell, sum } => format!(
                                    "mass fractions > sum_xa_hard_limit: cell \
                                     {cell}, sum {sum:e}"
                                ),
                            };
                            recoverable(
                                SolveError::Diverged {
                                    iteration: it,
                                    detail: None,
                                },
                                detail,
                            )
                        })?;
                    for i in 0..n {
                        let dx = x_clean[i] - x_phys[i];
                        added[i] = added[i].max(dx);
                        moved[i] += state.dm[k] * dx;
                        moved_abs[i] += state.dm[k] * dx.abs();
                        state.x.set(i, k, x_clean[i]);
                    }
                }
                self.safeguards.record(|t| {
                    t.xa_clean_solves += 1;
                    for v in [
                        &mut t.xa_clean_moved,
                        &mut t.xa_clean_moved_abs,
                        &mut t.xa_clean_max_rel,
                        &mut t.xa_clean_max_added,
                    ] {
                        if v.len() < n {
                            v.resize(n, 0.0);
                        }
                    }
                    for i in 0..n {
                        t.xa_clean_moved[i] += moved[i];
                        t.xa_clean_moved_abs[i] += moved_abs[i];
                        t.xa_clean_max_rel[i] =
                            t.xa_clean_max_rel[i].max(moved_abs[i] / mass);
                        t.xa_clean_max_added[i] =
                            t.xa_clean_max_added[i].max(added[i]);
                    }
                });
                if let Some(m) = memo.as_ref() {
                    let e: f64 = dt
                        * (0..nz)
                            .map(|k| state.dm[k] * m.eps[k][0])
                            .sum::<f64>();
                    let nu: f64 = dt
                        * (0..nz)
                            .map(|k| state.dm[k] * m.eps[k][3])
                            .sum::<f64>();
                    let (split_e, split_nu) = self
                        .op_split
                        .as_ref()
                        .and_then(|os| os.record().ok())
                        .filter(|r| {
                            r.key.is_some_and(|(age, d)| {
                                ends_at(age, state.age)
                                    && d.to_bits() == dt.to_bits()
                            })
                        })
                        .map_or((0.0, 0.0), |r| r.energies(&state.dm, dt));
                    self.safeguards.record(|t| {
                        t.burn_energy_last = e + split_e;
                        t.burn_neu_last = nu + split_nu;
                    });
                }
                let edge = (1..nz).rev().find(|&k| a[k] == 0.0).unwrap_or(0);
                crate::diag::set_core_edge(edge);
                if let (Some(_), Some(m)) = (self.pass_trigger, memo.as_ref()) {
                    let mut g = self
                        .trigger_track
                        .lock()
                        .map_err(|_| err("poisoned trigger memory".into()))?;
                    if !second {
                        g.0 = (0..nz)
                            .map(|k| state.dm[k] * m.eps[k][0].abs())
                            .collect();
                        g.1.clear();
                    }
                    let wm = weighted_mean(&g.0, &ln_t);
                    g.1.push(wm);
                }
                if let (Some(resp), Some(m)) = (self.response, memo.as_ref()) {
                    let cut = resp.fast_rate_above;
                    let (use_bind, bind_diff, bind_cells, eps_bind, eps_neu) =
                        if self.burn_row_compose {
                            if self.q_per_mol.len() != n {
                                return Err(err(
                                    "STAR_BURN_ROW=compose: nuclide binding Q \
                                     missing for network species"
                                        .into(),
                                ));
                            }
                            let eps_inst: Vec<f64> =
                                (0..nz).map(|k| m.eps[k][0]).collect();
                            let eps_neu: Vec<f64> =
                                (0..nz).map(|k| m.eps[k][3]).collect();
                            let eps_bind: Vec<f64> = (0..nz)
                                .map(|k| {
                                    let b_rate: f64 = (0..n)
                                        .map(|i| {
                                            self.q_per_mol[i]
                                                * m.dydt[k * n + i]
                                        })
                                        .sum();
                                    b_rate - eps_neu[k]
                                })
                                .collect();
                            let (u, d, c) = response::bind_heat_decision(
                                &eps_inst,
                                &eps_bind,
                                &m.eps_gross,
                                &state.dm,
                                &ln_t,
                            );
                            (u, d, c, eps_bind, eps_neu)
                        } else {
                            (Vec::new(), 0.0, 0, Vec::new(), Vec::new())
                        };
                    let mut d_bind_dy = vec![0.0_f64; n];
                    let eps: Vec<[f64; 5]> = (0..nz)
                        .map(|k| {
                            let jac = &m.jac[k * nn..(k + 1) * nn];
                            let pp = &m.pp[k * n3..(k + 1) * n3];
                            let e = &m.eps[k];
                            if self.burn_row_compose && use_bind[k] {
                                let inv_dt = if dt_r[k] > 0.0 {
                                    1.0 / dt_r[k]
                                } else {
                                    0.0
                                };
                                for i in 0..n {
                                    d_bind_dy[i] = self.q_per_mol[i] * inv_dt
                                        - m.d_eps_neu_dy[k * n + i];
                                }
                                let along_b = |df: &[f64]| {
                                    response::along_solution(
                                        dt_r[k], cut, jac, df, &d_bind_dy, 0.0,
                                    )
                                };
                                [
                                    eps_bind[k],
                                    along_b(&pp[..n]),
                                    along_b(&pp[n..2 * n]),
                                    ln_rho[k],
                                    ln_t[k],
                                ]
                            } else {
                                let along = |df: &[f64], fixed: f64| {
                                    response::along_solution(
                                        dt_r[k],
                                        cut,
                                        jac,
                                        df,
                                        &pp[2 * n..],
                                        fixed,
                                    )
                                };
                                [
                                    e[0],
                                    along(&pp[..n], e[1]),
                                    along(&pp[n..2 * n], e[2]),
                                    ln_rho[k],
                                    ln_t[k],
                                ]
                            }
                        })
                        .collect();
                    let eps_c: Vec<f64> = if self.burn_row_compose {
                        eps.iter().map(|e| e[0]).collect()
                    } else {
                        Vec::new()
                    };
                    let region = response::region_response(
                        (n, sp.h1, sp.he4),
                        &m.jac,
                        &m.pp,
                        &state.dm,
                        a,
                        &dt_r,
                    );
                    if let Some(cell) = &self.burn_record {
                        let mut rec = cell
                            .lock()
                            .map_err(|_| err("poisoned burn record".into()))?;
                        rec.eps = eps;
                        rec.region = region;
                    }
                    let mut t = self
                        .response_try
                        .lock()
                        .map_err(|_| err("poisoned response memory".into()))?;
                    t.jac = m.jac.clone();
                    t.pp = m.pp.clone();
                    t.dt = dt_r.clone();
                    t.ln_rho = ln_rho.clone();
                    t.ln_t = ln_t.clone();
                    if self.burn_row_compose {
                        t.burn_row_dt = dt;
                        t.burn_row_eps_c = eps_c;
                        t.burn_row_eps_gross = m.eps_gross.clone();
                        t.burn_row_eps_neu = eps_neu;
                        t.burn_row_bind_diff = bind_diff;
                        t.burn_row_bind_cells = bind_cells;
                    }
                    t.pending = true;
                }
                if self.corrector {
                    let xs: Vec<[f64; 2]> = (0..nz)
                        .map(|k| {
                            [
                                mass_number[h1] * y[k * n + h1],
                                mass_number[he4] * y[k * n + he4],
                            ]
                        })
                        .collect();
                    if let Ok(mut p) = self.passes.lock() {
                        if let Some((_, _, _, x1, cnt)) = p.as_mut() {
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
                                *x1 = xs;
                                *cnt = cnt.saturating_add(1);
                            } else {
                                *x1 = xs;
                                *cnt = 1;
                            }
                        }
                    }
                }
                if self.lte {
                    let dx: Vec<[f64; 2]> = (0..nz)
                        .map(|k| {
                            [
                                mass_number[h1]
                                    * (y[k * n + h1] - y0[k * n + h1]),
                                mass_number[he4]
                                    * (y[k * n + he4] - y0[k * n + he4]),
                            ]
                        })
                        .collect();
                    let x: Vec<[f64; 2]> = (0..nz)
                        .map(|k| {
                            [
                                mass_number[h1] * y[k * n + h1],
                                mass_number[he4] * y[k * n + he4],
                            ]
                        })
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
                            format!(
                                "lte cell {k} (change measure {burn:.3e} at \
                                 cell {}) core_edge_face {edge}",
                                at.0
                            ),
                        );
                        return Ok(e);
                    }
                }
                crate::diag::set(
                    "burn",
                    format!(
                        "cell {} {} core_edge_face {edge}",
                        at.0,
                        if at.1 == h1 { "h1" } else { "he4" }
                    ),
                );
                return Ok(burn);
            }
        }
        Err(recoverable(
            SolveError::NotConverged {
                iterations: 40,
                detail: None,
            },
            "no convergence in 40 iterations".into(),
        ))
    }

    /// See [`Composer::advance`]: `N` species, `NN = N * N`, `N3 = 3 N`.
    /// With [`Composer::bdf2`], each cell whose BDF2 solution fails the
    /// sign test ([`Composer::below_stop`]) goes to backward Euler and the
    /// system is solved again, until no BDF2 cell fails (`#2226`). The
    /// burn's own floor (`min_xa_hard_limit`) is too loose for this: the
    /// cleaning sets such values to zero, and a zero centre `h1` stops the
    /// run.
    fn solve<
        P: MathPolicy,
        const N: usize,
        const NN: usize,
        const N3: usize,
    >(
        &self,
        state: &mut State,
        a: &[f64],
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<f64, EngineError> {
        let prev = if self.bdf2 {
            self.bdf2_previous::<N>(state, dt)?
        } else {
            None
        };
        // Per cell: backward Euler (`true`) or BDF2. Each round adds at
        // least one cell, so this ends. A later pass of the same step
        // starts with the cells an earlier pass held.
        let nz = state.n_zones();
        let mut be = vec![prev.is_none(); nz];
        if prev.is_some() {
            self.held_cells(state, dt, &mut be)?;
        }
        let (mut rounds, mut failed) = (0usize, 0usize);
        loop {
            match self.solve_once::<P, N, NN, N3>(
                state,
                a,
                dt,
                work,
                &be,
                prev.as_ref(),
            ) {
                Ok(Pass::Done(burn)) => {
                    if let Some((w, _)) = &prev {
                        self.record_cells(&be, rounds, failed, &state.dm, *w);
                        self.increments
                            .lock()
                            .map_err(
                                |_| err("poisoned burn increments".into()),
                            )?
                            .held = Some(Held {
                            age: state.age,
                            dt,
                            dm: state.dm.clone(),
                            be,
                        });
                    }
                    return Ok(burn);
                }
                Ok(Pass::Negative(cells)) => {
                    rounds += 1;
                    for (b, c) in be.iter_mut().zip(&cells) {
                        *b |= *c;
                    }
                }
                // A solve with BDF2 cells that fails: first the cells whose
                // start `Y_n + c B_n` is negative go to backward Euler (a
                // fast species whose start overshoots zero can keep Newton
                // from converging), then every cell; a failure with every
                // cell on backward Euler is the step's.
                Err(EngineError::Solve(e)) if be.contains(&false) => {
                    failed += 1;
                    let Some((w, bn)) = &prev else {
                        return Err(EngineError::Solve(e));
                    };
                    let (c, _) = increment_weights(*w);
                    let am = &self.net.species.a()[..N];
                    let h1 = self.net.species.h1;
                    let mut added = false;
                    if failed == 1 {
                        for k in 0..nz {
                            if be[k] {
                                continue;
                            }
                            let start: [f64; N] = std::array::from_fn(|i| {
                                state.x.get(i, k) / am[i] + c * bn[k][i]
                            });
                            if self.below_stop(&start, am, h1, k + 1 == nz) {
                                be[k] = true;
                                added = true;
                            }
                        }
                    }
                    if !added {
                        be.fill(true);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// One solve of [`Composer::solve`] with the cells `be` on backward
    /// Euler and the others on BDF2 with `prev`, the step ratio `w` and
    /// the previous burn increment on this mesh: the burn measure, or the
    /// BDF2 cells whose solution is negative (the state then untouched).
    #[allow(clippy::too_many_lines)]
    fn solve_once<
        P: MathPolicy,
        const N: usize,
        const NN: usize,
        const N3: usize,
    >(
        &self,
        state: &mut State,
        a: &[f64],
        dt: f64,
        work: &mut CostCounters,
        be: &[bool],
        prev: Option<&Previous<N>>,
    ) -> Result<Pass, EngineError> {
        let _timer = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::Compose,
        );
        let sp = &self.net.species;
        let mass_number: [f64; N] = std::array::from_fn(|i| sp.a()[i]);
        let (h1, he4) = (sp.h1, sp.he4);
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
        // The network sees the accepted start state only on the first
        // iterate of a first pass at the start `rho`, `T`; an error there
        // stays fatal. Any other call is at an iterate or a predicted
        // state, where an error cuts the step (MESA's `ierr`, `#2225`).
        let (ln_rho, ln_t, extrapolated) = if second {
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
            (state.ln_rho.clone(), state.ln_t.clone(), true)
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
            .map(|k| {
                std::array::from_fn(|i| state.x.get(i, k) / mass_number[i])
            })
            .collect();
        let mut y = y0.clone();
        // Lab departure A'' (`#2226`): a BDF2 cell starts from `Y_n + c
        // B_n` and burns over `beta dt`; mixing keeps `dt` everywhere.
        let (dt_r, y0a): (Vec<f64>, Arc<Vec<[f64; N]>>) = match prev {
            Some((w, bn)) => {
                let (c, beta) = increment_weights(*w);
                (
                    (0..nz)
                        .map(|k| if be[k] { dt } else { beta * dt })
                        .collect(),
                    Arc::new(
                        (0..nz)
                            .map(|k| {
                                if be[k] {
                                    y0[k]
                                } else {
                                    std::array::from_fn(|i| {
                                        y0[k][i] + c * bn[k][i]
                                    })
                                }
                            })
                            .collect(),
                    ),
                )
            }
            None => (vec![dt; nz], Arc::new(y0.clone())),
        };
        let dt_cells = Arc::new(dt_r.clone());
        let (ln_rho_a, ln_t_a) =
            (Arc::new(ln_rho.clone()), Arc::new(ln_t.clone()));
        // Fixed within this solve, as `rho` and `T` are.
        let eta_a = Arc::new(self.eta_at(state, &ln_rho, &ln_t)?);
        // The reaction blocks of the last iteration (flat, `NN` per zone).
        let mut sblk: Arc<BlockSystem>;
        // The response corrector reads the Jacobians and the partials.
        let keep_jac = self.response.is_some();
        let burn_row = self.burn_row_compose;
        // Cells burned alone this step: no burn terms here.
        let split: Option<Arc<Vec<bool>>> = match &self.op_split {
            Some(os) => {
                let rec = os.record()?;
                if rec.cells.len() != nz {
                    return Err(err(format!(
                        "op_split_burn: the try burned {} cells, the solve has {nz}",
                        rec.cells.len()
                    )));
                }
                Some(Arc::new(rec.cells))
            }
            None => None,
        };
        let mut r = vec![[0.0; N]; nz];
        let mut f_burn = vec![[0.0; N]; nz];
        // Network outputs of the previous iteration, per zone: a zone whose
        // abundances are bitwise unchanged has bitwise the same network
        // inputs (T and rho are fixed in this solve), so its rates and
        // Jacobian are reused instead of recomputed (`#2228`).
        let mut memo: Option<Arc<NetMemo<N, NN, N3>>> = None;
        // MESA's hard limits at the central temperature of this solve
        // (`star_utils.f90:3162-3196`; T is fixed within the solve).
        let log_tc = ln_t[nz - 1] / crate::consts::LN10;
        let min_limit = self.xa_limits.min_xa_hard_limit_at(log_tc);
        let sum_limit = self.xa_limits.sum_xa_hard_limit_at(log_tc);
        let mut audit: Option<AuditStart<N>> = None;
        let mut it: u32 = 0;
        // The last two corrections (lab audit log only).
        let (mut c_last, mut c_stop) = (f64::NAN, (f64::NAN, f64::NAN));
        let mut had_transient_neg = false;
        loop {
            it += 1;
            let max_it = if had_transient_neg { 80 } else { 40 };
            if it > max_it && audit.is_none() {
                break;
            }
            // During intermediate iterates, clamp transient negative mass
            // fractions for the network evaluation without prematurely
            // rejecting on `min_xa_hard_limit`; the converged solution is
            // still checked strictly by `self.clean` after the loop stops.
            let (xc, yc, below_min) =
                self.clean_iterate(&y, &mass_number, min_limit, sum_limit, it)?;
            had_transient_neg = below_min;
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
            let (y_used, blk, jac_all, eps_all, pp_all, eg_all, dn_all) = {
                let yraw = Arc::new(y.clone());
                let yy = Arc::new(yc);
                let xca = Arc::new(xc);
                let y_used = Arc::clone(&yy);
                let memo_prev = memo.take();
                let (y0a, lo2, up2) =
                    (Arc::clone(&y0a), Arc::clone(&lo), Arc::clone(&up));
                let (lr, lt) = (Arc::clone(&ln_rho_a), Arc::clone(&ln_t_a));
                let eta = Arc::clone(&eta_a);
                let (net, wss2) = (Arc::clone(&self.net), Arc::clone(&wss));
                let at_start = !extrapolated && it == 1;
                let sg = self.safeguards.clone();
                let dtc = Arc::clone(&dt_cells);
                let split = split.clone();
                let burn = self.burn_composition;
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
                        let mut dd = Vec::with_capacity((hi - c * CHUNK) * NN);
                        let mut jj = Vec::with_capacity(if keep_jac {
                            (hi - c * CHUNK) * NN
                        } else {
                            0
                        });
                        let mut eb = Vec::with_capacity(hi - c * CHUNK);
                        let mut pq = Vec::with_capacity(hi - c * CHUNK);
                        let mut eg = Vec::with_capacity(if burn_row {
                            hi - c * CHUNK
                        } else {
                            0
                        });
                        let mut dn = Vec::with_capacity(if burn_row {
                            hi - c * CHUNK
                        } else {
                            0
                        });
                        let mut xs = SpeciesMajor::zeros(N, 1);
                        for k in c * CHUNK..hi {
                            let reuse = memo.filter(|m| {
                                m.y[k]
                                    .iter()
                                    .zip(&y[k])
                                    .all(|(a, b)| a.to_bits() == b.to_bits())
                            });
                            let alone =
                                !burn || split.as_ref().is_some_and(|c| c[k]);
                            let (dydt, epsk, ppk, egk, dnk) = if alone {
                                // No burn terms: the block is the
                                // identity (`hydro_chem_eqns.f90:113-114`;
                                // without `do_burn` likewise, `:114-118`).
                                for j in 0..N {
                                    for i in 0..N {
                                        dd.push(if i == j { 1.0 } else { 0.0 });
                                    }
                                }
                                if keep_jac {
                                    jj.extend(std::iter::repeat_n(0.0, NN));
                                }
                                ([0.0; N], [0.0; 4], [0.0; N3], 0.0, [0.0; N])
                            } else if let Some(m) = reuse {
                                // The same Jacobian at the same burn step
                                // (`dtc` is fixed within this solve): the
                                // same block.
                                dd.extend_from_slice(
                                    &m.blk.b[k * NN..(k + 1) * NN],
                                );
                                if keep_jac {
                                    jj.extend_from_slice(
                                        &m.jac[k * NN..(k + 1) * NN],
                                    );
                                }
                                let egk =
                                    if burn_row { m.eps_gross[k] } else { 0.0 };
                                let dnk = if burn_row {
                                    m.d_eps_neu_dy[k]
                                } else {
                                    [0.0; N]
                                };
                                (m.dydt[k], m.eps[k], m.pp[k], egk, dnk)
                            } else {
                                let x = xc[k];
                                for (i, &xi) in x.iter().enumerate() {
                                    xs.set(i, 0, xi);
                                }
                                let (abar, zbar) =
                                    abar_zbar(&net.species, &xs, 0);
                                // Without the response corrector the solve
                                // reads eps_nuc, dY/dt and the Jacobian
                                // only (#2228).
                                if keep_jac {
                                    net.eval_zone::<P>(
                                        ws, &x, lr[k], lt[k], abar, zbar,
                                        eta[k], zn,
                                    )
                                } else {
                                    net.eval_zone_compose::<P>(
                                        ws, &x, lr[k], lt[k], abar, zbar,
                                        eta[k], zn,
                                    )
                                }
                                .map_err(
                                    |e| {
                                        let detail = format!(
                                            "network at zone {k}: {}",
                                            e.0
                                        );
                                        if at_start {
                                            return err(detail);
                                        }
                                        sg.record(|t| {
                                            t.compose_rejected[2] += 1;
                                        });
                                        recoverable(
                                            SolveError::Micro(
                                                MicroError::OutOfDomain {
                                                    provider:
                                                        "composition network",
                                                    zone: k,
                                                },
                                            ),
                                            detail,
                                        )
                                    },
                                )?;
                                let mut dydt = [0.0; N];
                                dydt.copy_from_slice(&zn.dydt[..N]);
                                // The reaction block B_k = I - dt_k J_k
                                // (dt_k the cell's burn step, `dtc`),
                                // column-major [j*N + i], written in
                                // place; the mixing enters in the
                                // elimination ([`crate::block_solve`],
                                // `#2222`).
                                let jac = &zn.jac[..NN];
                                for j in 0..N {
                                    for i in 0..N {
                                        let mut v = -dtc[k] * jac[j * N + i];
                                        if i == j {
                                            v += 1.0;
                                        }
                                        dd.push(v);
                                    }
                                }
                                if keep_jac {
                                    jj.extend_from_slice(jac);
                                }
                                // The partials only for the response
                                // corrector, their one reader.
                                let mut ppk = [0.0; N3];
                                let mut epsk =
                                    [zn.eps_nuc, 0.0, 0.0, zn.eps_neu_total];
                                if keep_jac {
                                    ppk[..N].copy_from_slice(
                                        &zn.d_dydt_d_ln_rho[..N],
                                    );
                                    ppk[N..2 * N].copy_from_slice(
                                        &zn.d_dydt_d_ln_t[..N],
                                    );
                                    ppk[2 * N..]
                                        .copy_from_slice(&zn.d_eps_dy[..N]);
                                    epsk[1] = zn.d_eps_d_ln_rho;
                                    epsk[2] = zn.d_eps_d_ln_t;
                                }
                                let mut egk = 0.0;
                                let mut dnk = [0.0; N];
                                if burn_row {
                                    egk = net.gross_eps(ws, lt[k]);
                                    if zn.d_eps_neu_dy.len() >= N {
                                        dnk.copy_from_slice(
                                            &zn.d_eps_neu_dy[..N],
                                        );
                                    }
                                }
                                (dydt, epsk, ppk, egk, dnk)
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
                                    - dtc[k] * dydt[i]
                                    - mix_lo
                                    - mix_up);
                            }
                            fb.push(fk);
                            rr.push(rk);
                            eb.push(epsk);
                            pq.push(ppk);
                            if burn_row {
                                eg.push(egk);
                                dn.push(dnk);
                            }
                        }
                        Ok::<_, EngineError>((fb, rr, dd, jj, eb, pq, eg, dn))
                    },
                );
                let mut parts = Vec::with_capacity(chunks.len());
                let mut jac_all =
                    Vec::with_capacity(if keep_jac { nz * NN } else { 0 });
                let mut eps_all = vec![[0.0; 4]; nz];
                let mut pp_all = vec![[0.0; N3]; nz];
                let mut eg_all =
                    if burn_row { vec![0.0; nz] } else { Vec::new() };
                let mut dn_all = if burn_row {
                    vec![[0.0; N]; nz]
                } else {
                    Vec::new()
                };
                for (c, res) in chunks.into_iter().enumerate() {
                    let (fb, rr, dd, jj, eb, pq, eg, dn) = res?;
                    eps_all[c * CHUNK..c * CHUNK + eb.len()]
                        .copy_from_slice(&eb);
                    pp_all[c * CHUNK..c * CHUNK + pq.len()]
                        .copy_from_slice(&pq);
                    if burn_row {
                        eg_all[c * CHUNK..c * CHUNK + eg.len()]
                            .copy_from_slice(&eg);
                        dn_all[c * CHUNK..c * CHUNK + dn.len()]
                            .copy_from_slice(&dn);
                    }
                    jac_all.extend_from_slice(&jj);
                    let lo_k = c * CHUNK;
                    f_burn[lo_k..lo_k + fb.len()].copy_from_slice(&fb);
                    r[lo_k..lo_k + rr.len()].copy_from_slice(&rr);
                    parts.push(dd);
                }
                // Each chunk's blocks are handed over as they are.
                let blk = Blocks::from_parts(parts, NN);
                (y_used, blk, jac_all, eps_all, pp_all, eg_all, dn_all)
            };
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
            let (d, sys) = self.block_solve::<N, NN>(&lo, &up, blk, &r)?;
            sblk = Arc::clone(&sys);
            memo = Some(Arc::new(NetMemo {
                y: y_used,
                dydt: f_burn.clone(),
                blk: sys,
                jac: jac_all,
                eps: eps_all,
                pp: pp_all,
                eps_gross: eg_all,
                d_eps_neu_dy: dn_all,
            }));
            work.record(WorkEvent::Factorization, 1);
            drop(lin_timer);
            // MESA's damping for negative mass fractions
            // (`solver_support.f90:680-706`, `Bdomain`, `#2228`).
            let (lambda, limit) = {
                let x: Vec<f64> = y
                    .iter()
                    .flat_map(|yk| (0..N).map(move |i| mass_number[i] * yk[i]))
                    .collect();
                let dx: Vec<f64> = d
                    .iter()
                    .flat_map(|dk| (0..N).map(move |i| mass_number[i] * dk[i]))
                    .collect();
                self.xa_limits.damping(&x, &dx, N, min_limit)
            };
            if !lambda.is_finite() {
                return Err(recoverable(
                    SolveError::Diverged {
                        iteration: it,
                        detail: None,
                    },
                    format!("non-finite damping factor at {limit:?}"),
                ));
            }
            let mut change: f64 = 0.0;
            let mut step = vec![[0.0; N]; nz];
            for k in 0..nz {
                for i in 0..N {
                    let s = lambda * d[k][i];
                    step[k][i] = s;
                    y[k][i] += s;
                    change = change.max((mass_number[i] * s).abs());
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
            let c_prev = std::mem::replace(&mut c_last, change);
            let quiet_err = match self.block.quiet {
                Some(delta) => quiet_error::<N, NN>(
                    &sblk.b,
                    &mass_number,
                    &lo,
                    &up,
                    &step,
                    delta,
                ),
                _ => 0.0,
            };
            #[allow(clippy::float_cmp)]
            let mut stopped = change <= self.stop
                && lambda == 1.0
                && (!self.quiet_rule || quiet_err <= self.stop * self.stop);
            if let Some(a) = audit.as_mut() {
                if change > AUDIT_STOP && a.3 < AUDIT_ITERATIONS {
                    a.3 += 1;
                    continue;
                }
            }
            if let Some((ys, fs, c_at_stop, added)) = audit.take() {
                let mut real: f64 = 0.0;
                let mut at = (0, 0);
                for k in 0..nz {
                    for i in 0..N {
                        let e = (mass_number[i] * (y[k][i] - ys[k][i])).abs();
                        if e > real {
                            real = e;
                            at = (k, i);
                        }
                    }
                }
                if std::env::var("STAR_COMPOSE_AUDIT_LOG").is_ok() {
                    eprintln!(
                        "audit: dt {dt:.4e} it_stop {} added {added} c_at_stop {c_at_stop:.3e} real {real:.3e} c_prev {:.3e} c_stop {:.3e} rate_est {:.3e} at zone {} species {} lo {:.3e} up {:.3e}",
                        it - added - 1,
                        c_stop.0,
                        c_stop.1,
                        {
                            let th = c_stop.1 / c_stop.0;
                            if th < 1.0 { c_stop.1 * th / (1.0 - th) } else { f64::INFINITY }
                        },
                        at.0,
                        at.1,
                        lo[at.0],
                        up[at.0]
                    );
                }
                y = ys;
                f_burn = fs;
                stopped = true;
                self.safeguards.record(|t| {
                    t.audit_solves += 1;
                    t.audit_unconverged += u64::from(added >= AUDIT_ITERATIONS);
                    t.audit_max_real = t.audit_max_real.max(real);
                    t.audit_max_correction =
                        t.audit_max_correction.max(c_at_stop);
                    if c_at_stop > 0.0 {
                        t.audit_max_ratio =
                            t.audit_max_ratio.max(real / c_at_stop);
                    }
                    t.audit_over_stop += u64::from(real > self.stop);
                });
            } else if stopped && self.audit {
                c_stop = (c_prev, c_last);
                audit = Some((y.clone(), f_burn.clone(), change, 0));
                continue;
            }
            if stopped && prev.is_some() {
                let neg: Vec<bool> = (0..nz)
                    .map(|k| {
                        let centre = k + 1 == nz;
                        !be[k]
                            && self.below_stop(&y[k], &mass_number, h1, centre)
                    })
                    .collect();
                if neg.contains(&true) {
                    self.record_worst("solution", &y, &mass_number);
                    return Ok(Pass::Negative(neg));
                }
                self.record_small(&y, &mass_number, be);
            }
            if stopped {
                let centre = nz - 1;
                let mut burn: f64 = 0.0;
                let mut at = (0, h1);
                for k in 0..nz {
                    let floor = if k == centre { self.x_floor } else { 1.0 };
                    for s in [h1, he4] {
                        let x = mass_number[s] * y[k][s];
                        let v = (dt * mass_number[s] * f_burn[k][s]).abs()
                            / x.max(floor);
                        if v > burn {
                            burn = v;
                            at = (k, s);
                        }
                    }
                }
                // The solved mass fractions cleaned as in MESA's
                // `check1_chem` (`#2228`), and the mass that moves.
                let (xc, _) =
                    self.clean(&y, &mass_number, min_limit, sum_limit, it)?;
                if self.bdf2 {
                    let mixed: Vec<bool> =
                        (0..nz).map(|k| lo[k] != 0.0 || up[k] != 0.0).collect();
                    self.record_increment(
                        state,
                        dt,
                        &xc,
                        &Ends {
                            y0: &y0,
                            start: &y0a,
                            f: &f_burn,
                            dt_r: &dt_r,
                            mixed: &mixed,
                        },
                        &mass_number,
                    )?;
                }
                let mut moved = [0.0; N];
                let mut moved_abs = [0.0; N];
                let mut added = [0.0f64; N];
                let mut mass = 0.0;
                for k in 0..nz {
                    mass += state.dm[k];
                    for i in 0..N {
                        let dx = xc[k][i] - mass_number[i] * y[k][i];
                        added[i] = added[i].max(dx);
                        moved[i] += state.dm[k] * dx;
                        moved_abs[i] += state.dm[k] * dx.abs();
                        state.x.set(i, k, xc[k][i]);
                    }
                }
                self.safeguards.record(|t| {
                    t.xa_clean_solves += 1;
                    for v in [
                        &mut t.xa_clean_moved,
                        &mut t.xa_clean_moved_abs,
                        &mut t.xa_clean_max_rel,
                        &mut t.xa_clean_max_added,
                    ] {
                        if v.len() < N {
                            v.resize(N, 0.0);
                        }
                    }
                    for i in 0..N {
                        t.xa_clean_moved[i] += moved[i];
                        t.xa_clean_moved_abs[i] += moved_abs[i];
                        t.xa_clean_max_rel[i] =
                            t.xa_clean_max_rel[i].max(moved_abs[i] / mass);
                        t.xa_clean_max_added[i] =
                            t.xa_clean_max_added[i].max(added[i]);
                    }
                });
                // The burn's released energy, from the network at the
                // last iterate (one correction short of `y`, within the
                // stop). Cells burned alone by `op_split_burn` have zero
                // `m.eps` here, so adding their integrated energy and
                // reaction neutrinos causes no double counting.
                if let Some(m) = memo.as_ref() {
                    let e: f64 = dt
                        * (0..nz)
                            .map(|k| state.dm[k] * m.eps[k][0])
                            .sum::<f64>();
                    let nu: f64 = dt
                        * (0..nz)
                            .map(|k| state.dm[k] * m.eps[k][3])
                            .sum::<f64>();
                    let (split_e, split_nu) = self
                        .op_split
                        .as_ref()
                        .and_then(|os| os.record().ok())
                        .filter(|r| {
                            r.key.is_some_and(|(a, d)| {
                                ends_at(a, state.age)
                                    && d.to_bits() == dt.to_bits()
                            })
                        })
                        .map_or((0.0, 0.0), |r| r.energies(&state.dm, dt));
                    self.safeguards.record(|t| {
                        t.burn_energy_last = e + split_e;
                        t.burn_neu_last = nu + split_nu;
                    });
                }
                let edge = (1..nz).rev().find(|&k| a[k] == 0.0).unwrap_or(0);
                crate::diag::set_core_edge(edge);
                if let (Some(_), Some(m)) = (self.pass_trigger, memo.as_ref()) {
                    let mut g = self
                        .trigger_track
                        .lock()
                        .map_err(|_| err("poisoned trigger memory".into()))?;
                    if !second {
                        g.0 = (0..nz)
                            .map(|k| state.dm[k] * m.eps[k][0].abs())
                            .collect();
                        g.1.clear();
                    }
                    let v = weighted_mean(&g.0, &ln_t);
                    g.1.push(v);
                }
                if let (Some(r), Some(m)) = (self.response, memo.as_ref()) {
                    self.record_response(
                        r, m, state, a, dt, &dt_r, &ln_rho, &ln_t,
                    )?;
                }
                if self.corrector {
                    let xs: Vec<[f64; 2]> = (0..nz)
                        .map(|k| {
                            [
                                mass_number[h1] * y[k][h1],
                                mass_number[he4] * y[k][he4],
                            ]
                        })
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
                                mass_number[h1] * (y[k][h1] - y0[k][h1]),
                                mass_number[he4] * (y[k][he4] - y0[k][he4]),
                            ]
                        })
                        .collect();
                    let x: Vec<[f64; 2]> = (0..nz)
                        .map(|k| {
                            [
                                mass_number[h1] * y[k][h1],
                                mass_number[he4] * y[k][he4],
                            ]
                        })
                        .collect();
                    let le = self.local_error(state.age, dt, dx, &x);
                    if le.is_none() {
                        crate::diag::set(
                            "burn",
                            "first step: no estimate".into(),
                        );
                        return Ok(Pass::Done(0.0));
                    }
                    if let Some((e, k)) = le {
                        crate::diag::set(
                            "burn",
                            format!("lte cell {k} (change measure {burn:.3e} at cell {}) core_edge_face {edge}", at.0),
                        );
                        return Ok(Pass::Done(e));
                    }
                }
                crate::diag::set(
                    "burn",
                    format!(
                        "cell {} {} core_edge_face {edge}",
                        at.0,
                        if at.1 == h1 { "h1" } else { "he4" }
                    ),
                );
                return Ok(Pass::Done(burn));
            }
        }
        Err(recoverable(
            SolveError::NotConverged {
                iterations: 40,
                detail: None,
            },
            "no convergence in 40 iterations".into(),
        ))
    }
}

impl Composer {
    /// Writes the burn's scheme word of the current try into
    /// [`Composer::scheme_record`]: `bdf2`, `bdf2 partial` (some cells on
    /// backward Euler), `failed solve`, or why the whole star ran backward
    /// Euler (`no history`, `Y<0 solution`).
    pub(crate) fn record_scheme(&self, word: &'static str) {
        if let Some(slot) = &self.scheme_record {
            if let Ok(mut g) = slot.lock() {
                *g = Some(word);
            }
        }
    }

    /// The BDF2 sign test of one cell's molar abundances `y` (`#2226`):
    /// whether a mass fraction `A Y` lies below `-stop` (the Newton stop,
    /// the size of a value the solve cannot tell from zero), or `h1`'s
    /// below `0` in the centre cell (`centre`: a cleaned zero of hydrogen
    /// there ends the run) and below `-min(H1_OFF_CENTRE_FLOOR, stop)`
    /// elsewhere. Backward Euler accepts such values too; they reach
    /// MESA's clean-up like any other.
    fn below_stop<const N: usize>(
        &self,
        y: &[f64; N],
        mass_number: &[f64],
        h1: usize,
        centre: bool,
    ) -> bool {
        let h1_floor = if centre {
            0.0
        } else {
            -H1_OFF_CENTRE_FLOOR.min(self.stop)
        };
        (0..N).any(|i| {
            let floor = if i == h1 { h1_floor } else { -self.stop };
            y[i] * mass_number[i] < floor
        })
    }

    /// With diagnostics on, records (`bdf2_small`) the mass fractions of
    /// the accepted solution `y` in `[-stop, 0)`, in cells on BDF2 and on
    /// backward Euler (`be`), and the most negative of them.
    fn record_small<const N: usize>(
        &self,
        y: &[[f64; N]],
        mass_number: &[f64; N],
        be: &[bool],
    ) {
        if !crate::diag::enabled() {
            return;
        }
        let (mut n_bdf2, mut n_be, mut worst) = (0usize, 0usize, 0.0f64);
        for (k, yk) in y.iter().enumerate() {
            for i in 0..N {
                let x = yk[i] * mass_number[i];
                if x < 0.0 && x >= -self.stop {
                    if be[k] {
                        n_be += 1;
                    } else {
                        n_bdf2 += 1;
                    }
                    worst = worst.min(x);
                }
            }
        }
        crate::diag::set(
            "bdf2_small",
            format!("bdf2 {n_bdf2} be {n_be} min {worst:.2e}"),
        );
    }

    /// With diagnostics on, records (`bdf2_worst`) where a BDF2 fallback
    /// came from: the most negative mass fraction of `what` (`start` or
    /// `solution`), its species and cell, and the cells below `-stop` per
    /// species.
    fn record_worst<const N: usize>(
        &self,
        what: &str,
        y: &[[f64; N]],
        mass_number: &[f64; N],
    ) {
        if !crate::diag::enabled() {
            return;
        }
        let f = -self.stop;
        let mut worst = (0.0, 0, 0);
        let mut cells = [0usize; N];
        for (k, yk) in y.iter().enumerate() {
            for i in 0..N {
                let x = yk[i] * mass_number[i];
                if x < f {
                    cells[i] += 1;
                }
                if x < worst.0 {
                    worst = (x, i, k);
                }
            }
        }
        let names = self.net.species.names();
        let per: Vec<String> = (0..N)
            .filter(|i| cells[*i] > 0)
            .map(|i| format!("{} {}", names[i], cells[i]))
            .collect();
        crate::diag::set(
            "bdf2_worst",
            format!(
                "{what} X {:.2e} {} cell {} of {}; cells {}",
                worst.0,
                names[worst.1],
                worst.2,
                y.len(),
                per.join(" ")
            ),
        );
    }

    /// The previous step's burn increment for [`Composer::bdf2`] on this
    /// mesh, with the step ratio `w = dt / dt_prev` (`#2226`); `None`
    /// (backward Euler) without one: on the first step, or when the
    /// accepted increment does not end at this start. The last solve's
    /// increment becomes the accepted one at the first call of a step that
    /// starts where it ended. On another mesh the increment is placed on
    /// this one by [`remap_cells`].
    fn bdf2_previous<const N: usize>(
        &self,
        state: &State,
        dt: f64,
    ) -> Result<Option<Previous<N>>, EngineError> {
        let ends_here =
            |e: &Increment| ends_at(e.age + e.dt, state.age) && e.dt > 0.0;
        let mut g = self
            .increments
            .lock()
            .map_err(|_| err("poisoned burn increments".into()))?;
        #[allow(clippy::float_cmp)]
        if g.last.as_ref().is_some_and(|l| l.age != state.age) {
            g.accepted = g.last.take().filter(ends_here);
        }
        let usable = g.accepted.as_ref().filter(|e| {
            ends_here(e)
                && e.b.len() == e.dm.len()
                && e.b.first().is_some_and(|r| r.len() == N)
        });
        let Some(e) = usable else {
            crate::diag::set("bdf2", "backward Euler (no history)".into());
            self.record_scheme("no history");
            return Ok(None);
        };
        let b: Vec<[f64; N]> =
            e.b.iter().map(|r| std::array::from_fn(|i| r[i])).collect();
        let same = e.dm.len() == state.dm.len()
            && e.dm
                .iter()
                .zip(&state.dm)
                .all(|(u, v)| u.to_bits() == v.to_bits());
        let b = if same {
            b
        } else {
            remap_cells(&e.dm, &b, &state.dm)
        };
        Ok(Some((dt / e.dt, b)))
    }

    /// Records the last solve's burn increment (`#2226`) per cell. In an
    /// unmixed cell it is `B = X / A - Y_n` from the cleaned mass
    /// fractions `xc` (the whole composition change). In a mixed cell it is
    /// `B = (start - Y_n) + dt_r f` from the two-step start
    /// (`Y_n + c B_n`), the cell's burn step and the network rates of the
    /// last iterate (`ends`). Taking the mixing increment off the change
    /// instead multiplies the solve's rounding and the clean-up by the
    /// mixing coefficient, `1e10` and more in a convective core: the
    /// recorded `B` then held `sum A B` of `1e-3`. What is given up: in a
    /// mixed cell `B` differs from the burn's true change by the Newton
    /// residual (the rates are one correction short of the solution), so
    /// the summed `B` and the species-mass change agree to the Newton stop
    /// and not to rounding (`3e-13` of the change in the unit test).
    fn record_increment<const N: usize>(
        &self,
        state: &State,
        dt: f64,
        xc: &[[f64; N]],
        ends: &Ends<'_, N>,
        mass_number: &[f64; N],
    ) -> Result<(), EngineError> {
        let b: Vec<Vec<f64>> = (0..xc.len())
            .map(|k| {
                (0..N)
                    .map(|i| {
                        if ends.mixed[k] {
                            (ends.start[k][i] - ends.y0[k][i])
                                + ends.dt_r[k] * ends.f[k][i]
                        } else {
                            xc[k][i] / mass_number[i] - ends.y0[k][i]
                        }
                    })
                    .collect()
            })
            .collect();
        let mut g = self
            .increments
            .lock()
            .map_err(|_| err("poisoned burn increments".into()))?;
        g.last = Some(Increment {
            age: state.age,
            dt,
            dm: state.dm.clone(),
            b,
        });
        Ok(())
    }

    /// Puts on backward Euler (`be`) the cells an earlier pass of this
    /// step held there ([`Held`]): same start age and step, bitwise, and
    /// the same cell masses.
    fn held_cells(
        &self,
        state: &State,
        dt: f64,
        be: &mut [bool],
    ) -> Result<(), EngineError> {
        let g = self
            .increments
            .lock()
            .map_err(|_| err("poisoned burn increments".into()))?;
        if let Some(h) = &g.held {
            let same = h.age.to_bits() == state.age.to_bits()
                && h.dt.to_bits() == dt.to_bits()
                && h.dm.len() == state.dm.len()
                && h.dm
                    .iter()
                    .zip(&state.dm)
                    .all(|(u, v)| u.to_bits() == v.to_bits());
            if same {
                for (b, h) in be.iter_mut().zip(&h.be) {
                    *b |= *h;
                }
            }
        }
        Ok(())
    }

    /// Records the burn's schemes of a BDF2 solve (`#2226`): the word
    /// (`bdf2`; `bdf2 partial` when some cells ran backward Euler; `Y<0
    /// solution` when all did; `failed solve` when a solve failed and
    /// cells went to backward Euler for it) and, in the diagnostics, the
    /// step ratio
    /// `w`, the cells on backward Euler (`be`), the solves taken again for
    /// negative solutions (`rounds`) and after a failed solve (`failed`),
    /// and the mass fraction on backward Euler (`dm` per cell).
    fn record_cells(
        &self,
        be: &[bool],
        rounds: usize,
        failed: usize,
        dm: &[f64],
        w: f64,
    ) {
        let n_be = be.iter().filter(|b| **b).count();
        self.record_scheme(if failed > 0 {
            "failed solve"
        } else if n_be == 0 {
            "bdf2"
        } else if n_be < be.len() {
            "bdf2 partial"
        } else {
            "Y<0 solution"
        });
        if crate::diag::enabled() {
            let total: f64 = dm.iter().sum();
            let held =
                (0..dm.len()).filter(|&k| be[k]).fold(0.0, |s, k| s + dm[k]);
            crate::diag::set(
                "bdf2",
                format!(
                    "w {w:.3} be {n_be}/{} (rounds {rounds}, failed {failed}) mass {:.3e}",
                    be.len(),
                    held / total
                ),
            );
        }
    }

    /// At the stop of a pass with the response corrector: the burn record
    /// the structure reads ([`crate::response::BurnRecord`]) and the
    /// network data and prediction the back substitution reuses, all
    /// from the last network evaluation per zone (`m`).
    #[allow(clippy::too_many_arguments)]
    fn record_response<const N: usize, const NN: usize, const N3: usize>(
        &self,
        r: ResponseCorrector,
        m: &NetMemo<N, NN, N3>,
        state: &State,
        a: &[f64],
        dt_full: f64,
        dt: &[f64],
        ln_rho: &[f64],
        ln_t: &[f64],
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        let cut = r.fast_rate_above;
        let (use_bind, bind_diff, bind_cells, eps_bind, eps_neu) = if self
            .burn_row_compose
        {
            if self.q_per_mol.len() != N {
                return Err(err(
                    "STAR_BURN_ROW=compose: nuclide binding Q missing for \
                         network species"
                        .into(),
                ));
            }
            let eps_inst: Vec<f64> = (0..nz).map(|k| m.eps[k][0]).collect();
            let eps_neu: Vec<f64> = (0..nz).map(|k| m.eps[k][3]).collect();
            let eps_bind: Vec<f64> = (0..nz)
                .map(|k| {
                    let b_rate: f64 =
                        (0..N).map(|i| self.q_per_mol[i] * m.dydt[k][i]).sum();
                    b_rate - eps_neu[k]
                })
                .collect();
            let (u, d, c) = response::bind_heat_decision(
                &eps_inst,
                &eps_bind,
                &m.eps_gross,
                &state.dm,
                ln_t,
            );
            (u, d, c, eps_bind, eps_neu)
        } else {
            (Vec::new(), 0.0, 0, Vec::new(), Vec::new())
        };
        let eps: Vec<[f64; 5]> = (0..nz)
            .map(|k| {
                let (jac, pp, e) =
                    (&m.jac[k * NN..(k + 1) * NN], &m.pp[k], &m.eps[k]);
                if self.burn_row_compose && use_bind[k] {
                    let mut d_bind_dy = [0.0; N];
                    let inv_dt = if dt[k] > 0.0 { 1.0 / dt[k] } else { 0.0 };
                    for i in 0..N {
                        d_bind_dy[i] =
                            self.q_per_mol[i] * inv_dt - m.d_eps_neu_dy[k][i];
                    }
                    let along_b = |df: &[f64]| {
                        response::along_solution(
                            dt[k], cut, jac, df, &d_bind_dy, 0.0,
                        )
                    };
                    [
                        eps_bind[k],
                        along_b(&pp[..N]),
                        along_b(&pp[N..2 * N]),
                        ln_rho[k],
                        ln_t[k],
                    ]
                } else {
                    let along = |df: &[f64], fixed: f64| {
                        response::along_solution(
                            dt[k],
                            cut,
                            jac,
                            df,
                            &pp[2 * N..],
                            fixed,
                        )
                    };
                    [
                        e[0],
                        along(&pp[..N], e[1]),
                        along(&pp[N..2 * N], e[2]),
                        ln_rho[k],
                        ln_t[k],
                    ]
                }
            })
            .collect();
        let eps_c: Vec<f64> = if self.burn_row_compose {
            eps.iter().map(|e| e[0]).collect()
        } else {
            Vec::new()
        };
        let jac: Vec<f64> = m.jac.clone();
        let pp: Vec<f64> = m.pp.iter().flatten().copied().collect();
        let sp = &self.net.species;
        let region = response::region_response(
            (N, sp.h1, sp.he4),
            &jac,
            &pp,
            &state.dm,
            a,
            dt,
        );
        if let Some(cell) = &self.burn_record {
            let mut rec = cell
                .lock()
                .map_err(|_| err("poisoned burn record".into()))?;
            rec.eps = eps;
            rec.region = region;
        }
        let mut t = self
            .response_try
            .lock()
            .map_err(|_| err("poisoned response memory".into()))?;
        t.jac = jac;
        t.pp = pp;
        t.dt = dt.to_vec();
        t.ln_rho = ln_rho.to_vec();
        t.ln_t = ln_t.to_vec();
        if self.burn_row_compose {
            t.burn_row_dt = dt_full;
            t.burn_row_eps_c = eps_c;
            t.burn_row_eps_gross = m.eps_gross.clone();
            t.burn_row_eps_neu = eps_neu;
            t.burn_row_bind_diff = bind_diff;
            t.burn_row_bind_cells = bind_cells;
            if self.burn_row_trace_model.is_some_and(|tm| {
                state.model_number == tm || state.model_number + 1 == tm
            }) {
                t.burn_row_trace_model = Some(state.model_number);
                t.burn_row_trace_h1 = (0..nz)
                    .map(|k| state.x.get(self.net.species.h1, k))
                    .collect();
                t.burn_row_trace_pos = (0..nz)
                    .map(|k| {
                        let out_mix = a.get(k).copied().unwrap_or(0.0) > 0.0;
                        let in_mix = k + 1 < nz
                            && a.get(k + 1).copied().unwrap_or(0.0) > 0.0;
                        match (out_mix, in_mix) {
                            (true, true) => "inside",
                            (true, false) | (false, true) => "edge",
                            (false, false) => "outside",
                        }
                    })
                    .collect();
            } else {
                t.burn_row_trace_model = None;
                t.burn_row_trace_h1.clear();
                t.burn_row_trace_pos.clear();
                t.burn_row_trace_log.clear();
            }
        }
        t.pending = true;
        Ok(())
    }

    /// Whether the transport pass of `state` over `dt` (s) is a second pass
    /// that the swing trigger does not run. It is then marked skipped
    /// ([`Composer::take_skipped`]), and the transport must leave
    /// everything as the first pass did: the mixing it would form again
    /// (convective boundaries, face coefficients) sets the next mesh.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] when the pass memory is poisoned.
    pub fn trigger_skips(
        &self,
        state: &State,
        dt: f64,
    ) -> Result<bool, EngineError> {
        if self.pass_trigger.is_none() || !self.later_pass(state, dt) {
            return Ok(false);
        }
        let mut t = self
            .response_try
            .lock()
            .map_err(|_| err("poisoned response memory".into()))?;
        if t.go {
            return Ok(false);
        }
        t.skipped = true;
        if let Ok(mut se) = self.split_error.lock() {
            *se = 0.0; // no splitting estimate for a skipped pass
        }
        self.safeguards.record(|s| s.response_skipped += 1);
        Ok(true)
    }

    /// Whether the last pass was skipped by the response corrector
    /// ([`Composer::advance`]); reading clears it.
    pub fn take_skipped(&self) -> bool {
        self.response_try
            .lock()
            .is_ok_and(|mut t| std::mem::take(&mut t.skipped))
    }

    /// After a structure solve with the response corrector: estimates the
    /// neglected burn energy of the pass ([`crate::response::estimate`]),
    /// which decides whether the try's second pass runs, then moves the
    /// burn's end composition along its response to the change of `ln
    /// rho`, `ln T` from the burn's prediction to `trial`'s
    /// ([`crate::response::zone_response`] plus the region term), clipping
    /// negative mass fractions (counted) and keeping `sum X = 1` per cell.
    /// With diagnostics on, records (`burn_energy`) the mass-weighted
    /// mismatch between the structure's `eps_nuc` and the network's at the
    /// final composition and `rho`, `T`. Returns whether `trial` changed.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] for a singular response block, or when the
    /// network fails in the diagnostic.
    pub fn after_structure<P: MathPolicy>(
        &self,
        trial: &mut State,
    ) -> Result<bool, EngineError> {
        if let Some(off) = self.pass_trigger {
            self.trigger_step(trial, off)?;
        }
        let Some(r) = self.response else {
            if let Some(m0) = self.mismatch_gate {
                self.gate::<P>(trial, m0)?;
            }
            return Ok(false);
        };
        let mut t = self
            .response_try
            .lock()
            .map_err(|_| err("poisoned response memory".into()))?;
        if !std::mem::take(&mut t.pending) {
            return Ok(false);
        }
        let nz = trial.n_zones();
        let rec = self
            .burn_record
            .as_ref()
            .and_then(|c| c.lock().ok().map(|v| v.clone()))
            .unwrap_or_default();
        if t.ln_t.len() != nz || t.dt.len() != nz || rec.eps.len() != nz {
            return Err(err(format!(
                "response corrector: records for {} zones, state has {nz}",
                t.ln_t.len()
            )));
        }
        self.refuse_split_cells()?;
        t.pass += 1;
        if self.burn_row_compose {
            return self.check_burn_row(&mut t, trial, &rec);
        }
        let est =
            response::estimate(&rec.eps, &trial.dm, &trial.ln_rho, &trial.ln_t);
        t.estimate = est;
        t.go = est > r.second_pass_above;
        let first = t.pass == 1;
        let s = response::region_h1_change(
            &rec.region,
            &trial.ln_rho,
            &trial.ln_t,
            |j| t.ln_rho[j],
            |j| t.ln_t[j],
        );
        let sp = &self.net.species;
        let n = sp.n();
        let mut changed = false;
        let mut clipped = 0u64;
        let mut max_clip = 0.0f64;
        // The largest `|sum X - 1|` of a cell after the move and the clip,
        // before the renormalisation, with its cell.
        let (mut sum_dev, mut sum_cell) = (0.0f64, 0usize);
        let mut inc: Option<Vec<Vec<f64>>> = if self.bdf2 {
            self.increments
                .lock()
                .ok()
                .and_then(|g| g.last.as_ref().map(|l| l.b.clone()))
                .filter(|b| b.len() == nz)
        } else {
            None
        };
        for k in 0..nz {
            let mut dy = response::zone_response(
                t.dt[k],
                r.fast_rate_above,
                &t.jac[k * n * n..(k + 1) * n * n],
                &t.pp[k * 3 * n..(k + 1) * 3 * n],
                trial.ln_rho[k] - t.ln_rho[k],
                trial.ln_t[k] - t.ln_t[k],
            )
            .ok_or_else(|| {
                err(format!("response corrector: singular block {k}"))
            })?;
            dy[sp.h1] += s[k];
            dy[sp.he4] -= 0.25 * s[k];
            let mut clip = 0.0;
            let mut x: Vec<f64> = (0..n)
                .map(|i| {
                    let v = trial.x.get(i, k) + sp.a()[i] * dy[i];
                    if v < 0.0 {
                        clipped += 1;
                        clip -= v;
                        0.0
                    } else {
                        v
                    }
                })
                .collect();
            max_clip = max_clip.max(clip);
            let sum: f64 = x.iter().sum();
            // A NaN sum is taken as the worst deviation, so the guard
            // rejects it.
            let dev = (sum - 1.0).abs();
            if dev.is_nan() || dev > sum_dev {
                (sum_dev, sum_cell) =
                    (if dev.is_nan() { f64::NAN } else { dev }, k);
            }
            for v in &mut x {
                *v /= sum;
            }
            for (i, &v) in x.iter().enumerate() {
                if v.to_bits() != trial.x.get(i, k).to_bits() {
                    changed = true;
                }
                if let Some(b) = inc.as_mut() {
                    b[k][i] += (v - trial.x.get(i, k)) / sp.a()[i];
                }
                trial.x.set(i, k, v);
            }
        }
        if first {
            self.step_control(r, &t, trial, &rec, max_clip)?;
        }
        // MESA's `check1_chem` on the moved composition (`#2226`): a cell
        // whose mass fractions sum off 1 by more than `sum_xa_hard_limit`
        // (at the solved central temperature) rejects the try, as the
        // composition solve's own check does.
        let log_tc = trial.ln_t[nz - 1] / crate::consts::LN10;
        let sum_limit = self.xa_limits.sum_xa_hard_limit_at(log_tc);
        // A NaN deviation fails the guard.
        if sum_dev.is_nan() || sum_dev > sum_limit {
            self.safeguards.record(|s| s.response_sum_rejected += 1);
            return Err(recoverable(
                SolveError::Micro(MicroError::OutOfDomain {
                    provider: "response corrector sum of mass fractions",
                    zone: sum_cell,
                }),
                format!(
                    "response corrector: mass fractions sum off 1 by \
                     {sum_dev:.3e} in cell {sum_cell} after the move \
                     (sum_xa_hard_limit {sum_limit:.1e})"
                ),
            ));
        }
        drop(t);
        // The correction is part of the step's burn increment (`#2226`).
        if let Some(b) = inc {
            if let Ok(mut g) = self.increments.lock() {
                if let Some(l) = g.last.as_mut() {
                    l.b = b;
                }
            }
        }
        if clipped > 0 {
            self.safeguards.record(|s| s.response_clipped += clipped);
        }
        if crate::diag::enabled() {
            self.energy_mismatch::<P>(trial, &rec)?;
        }
        Ok(changed)
    }

    /// `STAR_BURN_ROW=compose`: checks that the heat the structure solve
    /// actually used (`e_s`) matches compose's released heat (`e_c`)
    /// within [`response::BURN_ROW_GAP_TOL`] (summed) and
    /// `self.burn_row_cell_tol` (weighted-share per cell:
    /// `|gap_k| * dm_k <= cell_tol * sum_j(|e_c[j]| * dm_j)`). On mismatch,
    /// asks for another sweep at the accepted `(T, rho)` until
    /// `self.burn_row_max_sweeps` is reached, then rejects the try for a
    /// half-length retry (`0.5 * dt`). Never overwrites `e_s` or `trial.x`
    /// after the solve.
    fn check_burn_row(
        &self,
        t: &mut response::ResponseTry,
        trial: &State,
        rec: &response::BurnRecord,
    ) -> Result<bool, EngineError> {
        let nz = trial.n_zones();
        if t.burn_row_eps_c.len() != nz
            || t.burn_row_eps_gross.len() != nz
            || t.burn_row_eps_neu.len() != nz
        {
            return Err(err(format!(
                "STAR_BURN_ROW=compose: burn-row buffers for {}/{}/{} zones, \
                 state has {nz}",
                t.burn_row_eps_c.len(),
                t.burn_row_eps_gross.len(),
                t.burn_row_eps_neu.len()
            )));
        }
        let mut e_s = vec![0.0; nz];
        let (mut d_r, mut d_t) = (vec![0.0; nz], vec![0.0; nz]);
        if !response::structure_eps(
            rec,
            &trial.ln_rho,
            &trial.ln_t,
            &mut e_s,
            &mut d_r,
            &mut d_t,
        ) {
            return Err(err(
                "STAR_BURN_ROW=compose: burn record does not match mesh".into(),
            ));
        }
        let check = response::burn_row_consistent(
            &e_s,
            &t.burn_row_eps_c,
            &t.burn_row_eps_gross,
            &trial.dm,
            response::BURN_ROW_GAP_TOL,
            self.burn_row_cell_tol,
            self.burn_row_l1_tol,
        );
        let dt_step = if t.burn_row_dt > 0.0 {
            t.burn_row_dt
        } else {
            t.dt.first().copied().unwrap_or(0.0)
        };
        let l1_share = if check.sum_abs_c > 0.0 {
            check.l1_gap / check.sum_abs_c
        } else if check.l1_gap > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        if let Some(m_start) = t.burn_row_trace_model {
            if check.worst_cell < nz {
                let k = check.worst_cell;
                let h1 =
                    t.burn_row_trace_h1.get(k).copied().unwrap_or(f64::NAN);
                let pos =
                    t.burn_row_trace_pos.get(k).copied().unwrap_or("unknown");
                let ec = t.burn_row_eps_c[k];
                let es = e_s[k];
                let gap = es - ec;
                let share = if check.sum_abs_c > 0.0 {
                    trial.dm[k] * gap.abs() / check.sum_abs_c
                } else {
                    f64::INFINITY
                };
                t.burn_row_trace_log.push(format!(
                    "m_start={m_start} dt={dt_step:.3e} round={} k={k} \
                     h1={h1:.6} eps_s={es:.4e} eps_c={ec:.4e} gap={gap:+.4e} \
                     share={share:.3e} pos={pos}",
                    t.pass
                ));
            }
            crate::diag::set(
                "burn_row_trace",
                t.burn_row_trace_log.join(" | "),
            );
        }
        if crate::diag::enabled() {
            crate::diag::set(
                "burn_row",
                format!(
                    "sweep {}/{} ok {} worst_gap {:.3e} at {} share {:.3e} \
                     rel {:.3e} l1_share {:.3e} sum_gap {:.3e} sum_c {:.3e} \
                     bind_diff {:.3e} bind_cells {}",
                    t.pass,
                    self.burn_row_max_sweeps,
                    check.ok,
                    check.worst_gap_rel,
                    check.worst_cell,
                    check.worst_cell_share,
                    check.worst_cell_rel,
                    l1_share,
                    check.sum_gap,
                    check.sum_c,
                    t.burn_row_bind_diff,
                    t.burn_row_bind_cells
                ),
            );
        }
        if check.ok {
            t.go = false;
            let e_c_total = dt_step * check.sum_c;
            let neu_total = dt_step
                * (0..nz)
                    .map(|k| trial.dm[k] * t.burn_row_eps_neu[k])
                    .sum::<f64>();
            let passes = u64::from(t.pass);
            let bind_cells = t.burn_row_bind_cells as u64;
            let bind_diff = t.burn_row_bind_diff;
            let sum_gap_e = dt_step * check.sum_gap;
            let max_gap = check.worst_gap_rel;
            self.safeguards.record(|s| {
                s.burn_energy_last = e_c_total;
                s.burn_neu_last = neu_total;
                s.burn_row_steps += 1;
                s.burn_row_pass1_accepted += u64::from(passes == 1);
                s.burn_row_sweeps += passes;
                s.burn_row_bind_steps += u64::from(bind_cells > 0);
                s.burn_row_bind_cells += bind_cells;
                s.burn_row_max_gap_rel = s.burn_row_max_gap_rel.max(max_gap);
                s.burn_row_max_bind_diff =
                    s.burn_row_max_bind_diff.max(bind_diff);
                s.burn_row_sum_gap += sum_gap_e;
                s.burn_row_sum_c += e_c_total;
            });
            return Ok(false);
        }
        if (t.pass as usize) < self.burn_row_max_sweeps {
            t.go = true;
            return Ok(false);
        }
        self.safeguards.record(|s| {
            s.burn_row_retries += 1;
            match (check.sum_ok, check.cell_ok, check.l1_ok) {
                (true, false, true) => s.burn_row_retry_cell += 1,
                (false, true, true) => s.burn_row_retry_sum += 1,
                (true, true, false) => s.burn_row_retry_l1 += 1,
                _ => s.burn_row_retry_both += 1,
            }
        });
        let worst_k = check.worst_cell;
        // Surface-first layout: enclosed mass at outer face of cell k.
        let worst_m_msun = (trial.inner.m
            + trial.dm.iter().skip(worst_k).copied().sum::<f64>())
            / crate::consts::M_SUN;
        let worst_t =
            trial.ln_t.get(worst_k).copied().map_or(f64::NAN, f64::exp);
        self.dt_hint.set(Some(0.5 * dt_step));
        Err(recoverable(
            SolveError::Micro(MicroError::OutOfDomain {
                provider: crate::time::BURN_ROW_RETRY,
                zone: worst_k,
            }),
            format!(
                "STAR_BURN_ROW=compose: BURN_ROW_RETRY k={worst_k} \
                 m={worst_m_msun:.6}Msun T={worst_t:.3e}K share={:.3e} \
                 rel={:.3e} l1_share={l1_share:.3e} worst_gap={:.3e} \
                 sum_ok={} cell_ok={} l1_ok={} after {} sweeps (sum_tol {:.2}, \
                 cell_tol {:.3}, l1_tol {:.4}); retrying at 0.5 * dt",
                check.worst_cell_share,
                check.worst_cell_rel,
                check.worst_gap_rel,
                check.sum_ok,
                check.cell_ok,
                check.l1_ok,
                t.pass,
                response::BURN_ROW_GAP_TOL,
                self.burn_row_cell_tol,
                self.burn_row_l1_tol
            ),
        ))
    }

    /// Refuses a try in which a cell burned alone (`op_split_burn`): the
    /// response corrector has no burn record to move it by (`#2226`).
    fn refuse_split_cells(&self) -> Result<(), EngineError> {
        match &self.op_split {
            Some(os) if os.record()?.cells.iter().any(|&c| c) => Err(err(
                "response corrector: a cell burned alone (op_split_burn) has \
                 no burn record for the move; not supported (#2226)"
                    .into(),
            )),
            _ => Ok(()),
        }
    }

    /// The response corrector's step control after the first structure
    /// stage of a try (`#2226`): the neglected burn energy against the
    /// gross burning ([`response::estimate_gross`]) sets the bound on the
    /// next step, `0.9 dt (limit / estimate)^(1 / order)`
    /// ([`ResponseCorrector::est_order`]), and the try is rejected,
    /// recoverably, when the estimate is over
    /// [`ResponseCorrector::reject_est_above`] or the move clipped more
    /// than [`ResponseCorrector::reject_clip_above`] from one cell
    /// (`max_clip`, a mass fraction). The retry takes the bound
    /// ([`crate::time::StarController`]).
    fn step_control(
        &self,
        r: ResponseCorrector,
        t: &ResponseTry,
        trial: &State,
        rec: &response::BurnRecord,
        max_clip: f64,
    ) -> Result<(), EngineError> {
        let on = r.reject_est_above.is_finite();
        if !on && !r.reject_clip_above.is_finite() {
            return Ok(());
        }
        let est = response::estimate_gross(
            &rec.eps,
            &trial.dm,
            &trial.ln_rho,
            &trial.ln_t,
        );
        let dt = t.dt.first().copied().unwrap_or(0.0);
        let hint = (on && r.est_order > 0.0).then(|| {
            if est > 0.0 {
                0.9 * dt
                    * <spyres_next_num::Exact as MathPolicy>::pow(
                        r.reject_est_above / est,
                        1.0 / r.est_order,
                    )
            } else {
                f64::MAX
            }
        });
        self.dt_hint.set(hint);
        if crate::diag::enabled() {
            // The largest per-cell value, `(d ln eps)^2 / 2` against the
            // cell's own burning, and that cell's share of the star's
            // gross burning (lab diagnostic).
            let (mut cmax, mut kmax) = (0.0f64, 0usize);
            for (k, &[e, er, et, lr, lt]) in rec.eps.iter().enumerate() {
                if e > 0.0 {
                    let d = (er * (trial.ln_rho[k] - lr)
                        + et * (trial.ln_t[k] - lt))
                        / e;
                    if 0.5 * d * d > cmax {
                        (cmax, kmax) = (0.5 * d * d, k);
                    }
                }
            }
            let gross: f64 = rec
                .eps
                .iter()
                .zip(&trial.dm)
                .map(|(e, m)| m * e[0].abs())
                .sum();
            let share = rec
                .eps
                .get(kmax)
                .map_or(0.0, |e| trial.dm[kmax] * e[0].abs() / gross);
            crate::diag::set(
                "response_step",
                format!(
                    "estimate {est:.3e} clipped {max_clip:.3e} dt {dt:.4e} \
                     bound {:.4e} cell max {cmax:.3e} at {kmax} share \
                     {share:.3e}",
                    hint.unwrap_or(f64::NAN)
                ),
            );
        }
        let regrow = r.regrow_factor > 0.0;
        if est > r.reject_est_above || max_clip > r.reject_clip_above {
            if regrow {
                if let Some(h) =
                    self.regrowth.rejected(dt, est, r.reject_est_above)
                {
                    self.dt_hint.set(Some(h));
                }
            }
            self.safeguards.record(|s| s.response_rejected += 1);
            return Err(recoverable(
                SolveError::Micro(MicroError::OutOfDomain {
                    provider: crate::time::RESPONSE_REJECT,
                    zone: 0,
                }),
                format!(
                    "response corrector: try rejected, estimate {est:.3e} \
                     (limit {:.1e}), clipped mass fraction {max_clip:.3e} \
                     (limit {:.1e})",
                    r.reject_est_above, r.reject_clip_above
                ),
            ));
        }
        if regrow {
            self.regrowth
                .judged(dt, est, r.reject_est_above, r.regrow_factor);
            if crate::diag::enabled() {
                let g = self.regrowth.state();
                crate::diag::set(
                    "regrowth",
                    format!(
                        "target {:?} cap {:?} power {:.3} memory {} quiet {} \
                         retry power {:.3}",
                        g.target,
                        g.cap,
                        g.power,
                        g.memory,
                        g.quiet,
                        g.retry_power
                    ),
                );
            }
        }
        Ok(())
    }

    /// The swing trigger ([`Composer::pass_trigger`]) after a structure
    /// solve of `trial`: after the first, whether the second pass runs;
    /// after the second, the pass's `lambda` from the burn-weighted `ln T`
    /// (rate and solved values in turn). Either records the try's state.
    fn trigger_step(&self, trial: &State, off: f64) -> Result<(), EngineError> {
        let mut tr = self
            .trigger_track
            .lock()
            .map_err(|_| err("poisoned trigger memory".into()))?;
        if tr.0.len() != trial.n_zones() || tr.1.is_empty() {
            return Ok(());
        }
        let v = weighted_mean(&tr.0, &trial.ln_t);
        tr.1.push(v);
        let tc = trial.ln_t.last().copied().unwrap_or(0.0);
        let mut g = self
            .trigger
            .lock()
            .map_err(|_| err("poisoned trigger memory".into()))?;
        let c = g.committed;
        let (s, lambda) = match tr.1.as_slice() {
            [_, _] => {
                let (go, s) = c.first(tc);
                self.response_try
                    .lock()
                    .map_err(|_| err("poisoned response memory".into()))?
                    .go = go;
                (s, f64::NAN)
            }
            [t0, t1, _, t2] => {
                let lambda = (t2 - t1) / (t1 - t0);
                let try_state = g.pending.map_or(c, |p| p.1);
                (c.second(try_state, tc, lambda, off), lambda)
            }
            _ => return Ok(()),
        };
        g.record(s);
        crate::diag::set(
            "pass_trigger",
            format!(
                "dtc {:+.3e} flips {} calm {} on {} lambda {lambda:+.3}",
                s.dtc, s.flips, s.calm, s.on
            ),
        );
        Ok(())
    }

    /// The lab gate ([`Composer::mismatch_gate`]) after the first
    /// structure solve of a try: the structure's nuclear energy over the
    /// step, `dt sum dm eps_nuc` with the network at `trial`'s `rho`, `T`
    /// and composition (what the structure rows used at the converged
    /// iterate), against the first pass's burn energy. The second pass
    /// runs when `|E_struct / E_burn - 1| > m0`. Records `mismatch_gate`.
    fn gate<P: MathPolicy>(
        &self,
        trial: &State,
        m0: f64,
    ) -> Result<(), EngineError> {
        let (e_burn, dt) = {
            let Ok(mut g) = self.gate_try.lock() else {
                return Err(err("poisoned gate memory".into()));
            };
            if !std::mem::take(&mut g.2) {
                return Ok(());
            }
            (g.0, g.1)
        };
        let nz = trial.n_zones();
        let eta = self.eta_at(trial, &trial.ln_rho, &trial.ln_t)?;
        let mut ws = self.net.workspace();
        let mut zn = ZoneNet::default();
        let sp = &self.net.species;
        let n = sp.n();
        let mut xs = SpeciesMajor::zeros(n, 1);
        let mut x = vec![0.0; n];
        let mut e = 0.0;
        for k in 0..nz {
            for (i, xi) in x.iter_mut().enumerate() {
                *xi = trial.x.get(i, k);
                xs.set(i, 0, *xi);
            }
            let (abar, zbar) = abar_zbar(sp, &xs, 0);
            self.net
                .eval_zone::<P>(
                    &mut ws,
                    &x,
                    trial.ln_rho[k],
                    trial.ln_t[k],
                    abar,
                    zbar,
                    eta[k],
                    &mut zn,
                )
                .map_err(|e| err(format!("mismatch gate zone {k}: {}", e.0)))?;
            e += trial.dm[k] * zn.eps_nuc;
        }
        e *= dt;
        let m = (e / e_burn - 1.0).abs();
        let go = m > m0 || m.is_nan();
        if let Ok(mut t) = self.response_try.lock() {
            t.go = go;
        }
        crate::diag::set(
            "mismatch_gate",
            format!("m {m:.4e} struct {e:.6e} burn {e_burn:.6e} pass {go}"),
        );
        Ok(())
    }

    /// Diagnostic (`burn_energy`): `sum (eps_struct - eps_net) dm / sum
    /// |eps_net| dm` and the worst cell, with `eps_net` the network at
    /// `trial` and `eps_struct` the structure's value from `rec`
    /// ([`crate::response::structure_eps`]).
    fn energy_mismatch<P: MathPolicy>(
        &self,
        trial: &State,
        rec: &response::BurnRecord,
    ) -> Result<(), EngineError> {
        let nz = trial.n_zones();
        let mut used = vec![0.0; nz];
        let (mut d_r, mut d_t) = (vec![0.0; nz], vec![0.0; nz]);
        if !response::structure_eps(
            rec,
            &trial.ln_rho,
            &trial.ln_t,
            &mut used,
            &mut d_r,
            &mut d_t,
        ) {
            return Ok(());
        }
        let eta = self.eta_at(trial, &trial.ln_rho, &trial.ln_t)?;
        let mut ws = self.net.workspace();
        let mut zn = ZoneNet::default();
        let sp = &self.net.species;
        let n = sp.n();
        let mut xs = SpeciesMajor::zeros(n, 1);
        let mut x = vec![0.0; n];
        let (mut num, mut den, mut worst, mut at) = (0.0, 0.0, 0.0f64, 0);
        for k in 0..nz {
            for (i, xi) in x.iter_mut().enumerate() {
                *xi = trial.x.get(i, k);
            }
            for (i, &xi) in x.iter().enumerate() {
                xs.set(i, 0, xi);
            }
            let (abar, zbar) = abar_zbar(sp, &xs, 0);
            self.net
                .eval_zone::<P>(
                    &mut ws,
                    &x,
                    trial.ln_rho[k],
                    trial.ln_t[k],
                    abar,
                    zbar,
                    eta[k],
                    &mut zn,
                )
                .map_err(|e| err(format!("energy check zone {k}: {}", e.0)))?;
            let d = (used[k] - zn.eps_nuc) * trial.dm[k];
            num += d;
            den += zn.eps_nuc.abs() * trial.dm[k];
            let rel =
                (used[k] - zn.eps_nuc).abs() / zn.eps_nuc.abs().max(1e-30);
            if zn.eps_nuc.abs() * trial.dm[k] > 1e-6 * den && rel > worst {
                worst = rel;
                at = k;
            }
        }
        crate::diag::set(
            "burn_energy",
            format!(
                "mismatch (eps_struct - eps_net(final)) dm / |eps| dm {:.3e}; worst cell {at} {worst:.3e}",
                num / den.max(1e-300)
            ),
        );
        Ok(())
    }
}

/// Whether two compositions agree in every bit.
fn same_bits(a: &SpeciesMajor, b: &SpeciesMajor) -> bool {
    a.n_species() == b.n_species()
        && (0..a.n_species()).all(|s| {
            let (u, v) = (a.species(s), b.species(s));
            u.len() == v.len()
                && u.iter().zip(v).all(|(p, q)| p.to_bits() == q.to_bits())
        })
}

/// Per-species binding energy `Q_i` (erg mol^-1) from
/// [`spyres_chem::NuclideCatalog`], matching the heat ledger in
/// `star_run`. Returns empty if any species is absent (synthetic test nets).
fn load_q_per_mol(sp: &crate::species::Species) -> Vec<f64> {
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let mut out = Vec::with_capacity(sp.names().len());
    for name in sp.names() {
        let Some(id) = cat.get_nuclide_index(name) else {
            return Vec::new();
        };
        let Ok(q_mev) = cat.get_q(id) else {
            return Vec::new();
        };
        out.push(q_mev * crate::consts::AVO * 1.602_176_634e-6);
    }
    out
}

/// `sum w x / sum w`.
fn weighted_mean(w: &[f64], x: &[f64]) -> f64 {
    let (mut a, mut b) = (0.0, 0.0);
    for (wi, xi) in w.iter().zip(x) {
        a += wi * xi;
        b += wi;
    }
    a / b
}

/// Maximum total passes permitted by the adaptive-contraction splitting rule.
pub const ADAPTIVE_MAX_PASSES: usize = 6;
/// Required error contraction factor per extra pass (`e_new <= 0.1 * e_prev`).
pub const ADAPTIVE_CONTRACTION: f64 = 0.1;

/// Action taken after a corrector pass finishes with `e_new` against `limit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptivePassAction {
    /// Within `limit`: accept the attempt's pass count.
    Accept,
    /// Take one more `(Transport, Structure)` corrector pass.
    TakeExtraPass,
    /// Retry at `0.5 * dt` because contraction stalled, pass 6 was reached,
    /// or an error/limit value was non-finite or non-positive.
    RetryHalfDt {
        /// Typed reason for the retry cause.
        reason: spyres_next_engine::split::AdaptiveRetryReason,
    },
}

/// Evaluates the general adaptive-contraction splitting pass rule:
/// - Non-finite or non-positive `limit`: `RetryHalfDt(InvalidLimit)`.
/// - Non-finite `e_new`: `RetryHalfDt(NonFiniteError)`.
/// - Below or equal to `limit`: `Accept` (bit-identical to fixed passes).
/// - At or past pass `6`: `RetryHalfDt(PassLimit)`.
/// - First out-of-limit pass (`e_prev` is `None`): `TakeExtraPass`.
/// - Subsequent pass with `e_new <= 0.1 * e_prev`: `TakeExtraPass`.
/// - Otherwise: `RetryHalfDt(Contraction)`.
#[must_use]
pub fn adaptive_pass_decision(
    pass: usize,
    e_prev: Option<f64>,
    e_new: f64,
    limit: f64,
) -> AdaptivePassAction {
    use spyres_next_engine::split::AdaptiveRetryReason;
    if !limit.is_finite() || !(limit > 0.0) {
        return AdaptivePassAction::RetryHalfDt {
            reason: AdaptiveRetryReason::InvalidLimit,
        };
    }
    if !e_new.is_finite() {
        return AdaptivePassAction::RetryHalfDt {
            reason: AdaptiveRetryReason::NonFiniteError,
        };
    }
    if e_new <= limit {
        return AdaptivePassAction::Accept;
    }
    if pass >= ADAPTIVE_MAX_PASSES {
        return AdaptivePassAction::RetryHalfDt {
            reason: AdaptiveRetryReason::PassLimit,
        };
    }
    match e_prev {
        None => AdaptivePassAction::TakeExtraPass,
        Some(prev)
            if prev.is_finite()
                && prev > 0.0
                && e_new <= ADAPTIVE_CONTRACTION * prev =>
        {
            AdaptivePassAction::TakeExtraPass
        }
        Some(_) => AdaptivePassAction::RetryHalfDt {
            reason: AdaptiveRetryReason::Contraction,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Accepted steps with central `ln T` `tcs` through the trigger
    /// (first solves only, every try accepted); the pass decision of each.
    fn trigger_run(tcs: &[f64]) -> Vec<bool> {
        let mut m = TriggerMem::default();
        let mut age = 0.0;
        tcs.iter()
            .map(|&tc| {
                m.begin(age, 1.0);
                let (go, s) = m.committed.first(tc);
                m.record(s);
                age += 1.0;
                go
            })
            .collect()
    }

    #[test]
    fn the_trigger_fires_after_the_third_change_of_sign_not_the_second() {
        // Changes +, -, + : two sign changes; the step after them keeps
        // the pass off.
        let two = trigger_run(&[18.0, 18.1, 18.05, 18.12, 18.13]);
        assert!(two.iter().all(|g| !g), "{two:?}");
        // +, -, +, - : the third change, at the fifth state; the pass
        // runs from the next try on.
        let three = trigger_run(&[18.0, 18.1, 18.05, 18.12, 18.06, 18.07]);
        assert_eq!(three, [false, false, false, false, false, true]);
        // Growth without a change of sign never fires.
        let grow = trigger_run(&[18.0, 18.1, 18.3, 18.7, 19.5, 21.0]);
        assert!(grow.iter().all(|g| !g), "{grow:?}");
    }

    #[test]
    fn the_first_step_of_a_run_counts_no_change() {
        let (go, s) = TriggerState::default().first(18.0);
        assert!(!go);
        assert_eq!((s.dtc, s.flips), (0.0, 0.0));
        // A fall on the next step is not a sign change against the
        // first step's zero.
        let (_, s2) = s.first(17.9);
        assert_eq!(s2.flips, 0.0);
    }

    #[test]
    fn the_pass_stays_on_through_one_small_lambda_and_stops_after_three() {
        let on = TriggerState {
            tc: 18.0,
            dtc: 0.01,
            flips: 0.0,
            calm: 0.0,
            on: true,
        };
        let mut c = on;
        let mut seen = Vec::new();
        for lambda in [0.1, 0.4, 0.1, 0.1, 0.1] {
            let (go, t) = c.first(c.tc + 0.01);
            assert!(go);
            c = c.second(
                t,
                c.tc + 0.01,
                lambda,
                crate::recipe::PASS_TRIGGER_LAMBDA,
            );
            seen.push((c.calm, c.on));
        }
        assert_eq!(
            seen,
            [
                (1.0, true),
                (0.0, true),
                (1.0, true),
                (2.0, true),
                (3.0, false)
            ]
        );
        // A sign change keeps it on whatever lambda says.
        let (_, t) = on.first(on.tc - 0.01);
        let s =
            on.second(t, on.tc - 0.01, 0.0, crate::recipe::PASS_TRIGGER_LAMBDA);
        assert_eq!((s.flips, s.calm, s.on), (1.0, 0.0, true));
    }

    #[test]
    fn a_rejected_try_leaves_the_trigger_state_untouched() {
        let mut m = TriggerMem::default();
        m.begin(0.0, 1.0);
        let (_, s) = m.committed.first(18.0);
        m.record(s);
        m.begin(1.0, 1.0); // accepted: the try ended at 1.0
        let accepted = m.committed;
        assert_eq!(accepted, s);
        let (_, r) = m.committed.first(18.5);
        m.record(r); // this try is rejected ...
        m.begin(1.0, 0.5); // ... and retried from the same age
        assert_eq!(m.committed, accepted);
        assert_eq!(m.pending, None);
    }

    #[test]
    fn at_an_age_a_step_does_not_move_accept_and_reject_decide_the_trigger_state(
    ) {
        // `#2226`: a step below half an ulp of the age ends where it
        // began, so `begin` alone would take a rejected try for accepted.
        let age = 1.2e16;
        assert_eq!(age + 0.36, age);
        let mut m = TriggerMem::default();
        m.begin(age, 0.36);
        let (_, r) = m.committed.first(18.0);
        m.record(r);
        m.reject();
        m.begin(age, 0.18);
        assert_eq!(m.committed, TriggerState::default());
        let (_, s) = m.committed.first(18.5);
        m.record(s);
        m.accept();
        assert_eq!((m.committed, m.pending), (s, None));
    }

    #[test]
    fn an_accepted_try_leaves_no_pass_record_for_a_step_from_the_same_age() {
        // `#2226`: the next step can start at the same age with the same
        // step; it must not be taken for a later pass of this one.
        let s =
            zone(1e13, &[<Exact as MathPolicy>::ln(1e4); 3], &[comp(0.7); 3]);
        let mut c = composer();
        c.corrector = true;
        *c.passes.lock().expect("lock") =
            Some((s.age, 2e12, Vec::new(), Vec::new(), 1));
        assert!(c.later_pass(&s, 2e12));
        c.on_accept();
        assert!(!c.later_pass(&s, 2e12));
    }
    use spyres_next_num::Exact;

    /// A star of `nz` cells, outer cells refined geometrically as under the
    /// boundary refinement, total mass `m_tot` (g), at `age` (s), with
    /// `ln T` and `ln rho` given as functions of the cell-centre `q`.
    fn star(
        nz: usize,
        m_tot: f64,
        age: f64,
        ln_t: impl Fn(f64) -> f64,
    ) -> State {
        // Weights grow by 3 % per cell inward from the surface.
        let mut w = vec![1.0; nz];
        for k in 1..nz {
            w[k] = w[k - 1] * 1.03;
        }
        let sum: f64 = w.iter().sum();
        let dm: Vec<f64> = w.iter().map(|v| m_tot * v / sum).collect();
        let q = q_of(&dm);
        State {
            ln_rho: q.iter().map(|&v| -10.0 + 12.0 * (1.0 - v)).collect(),
            ln_t: q.iter().map(|&v| ln_t(v)).collect(),
            dm,
            age,
            ..State::default()
        }
    }

    /// Cell-centre mass fractions, computed apart from the code under test.
    fn q_of(dm: &[f64]) -> Vec<f64> {
        let total: f64 = dm.iter().sum();
        let mut below = 0.0;
        let mut q = vec![0.0; dm.len()];
        for k in (0..dm.len()).rev() {
            q[k] = (below + 0.5 * dm[k]) / total;
            below += dm[k];
        }
        q
    }

    fn composer() -> Composer {
        let net = Arc::new(
            crate::species::StarNetwork::from_name("basic.net").expect("net"),
        );
        let mut c = Composer::new(net, 0.01);
        c.mesh_generation = Some(Arc::new(AtomicU64::new(0)));
        c
    }

    /// `ln T` of the previous start and the change to the current one.
    fn t0(q: f64) -> f64 {
        16.5 - 7.0 * q * q
    }
    fn dt1(q: f64) -> f64 {
        1e-3 * (1.0 - q) * (1.0 - q)
    }

    #[test]
    fn a_remesh_that_only_removes_surface_mass_keeps_the_predicted_change() {
        let m = 2.6e33;
        let (age0, age1, dt) = (1e15, 2e15, 3e15);
        // Without a remesh: the same cells, the change by index.
        let c = composer();
        c.predict(&star(400, m, age0, t0), dt).expect("record");
        let s1 = star(400, m, age1, |q| t0(q) + dt1(q));
        let (_, plain, extrapolated) = c.predict(&s1, dt).expect("predict");
        assert!(extrapolated);
        // The same current cells after a remesh that removed 2e28 g (the
        // outer ~190 cells of the previous star) and kept every cell's q.
        let c = composer();
        c.predict(&star(400, m, age0, t0), dt).expect("record");
        c.mesh_generation
            .as_ref()
            .expect("set")
            .fetch_add(1, Ordering::AcqRel);
        let s1r = star(400, m - 2e28, age1, |q| t0(q) + dt1(q));
        let (_, moved, _) = c.predict(&s1r, dt).expect("predict");
        for k in 0..400 {
            let (a, b) = (plain[k] - s1.ln_t[k], moved[k] - s1r.ln_t[k]);
            assert!((a - b).abs() <= 1e-12, "cell {k}: {a:e} vs {b:e}");
        }
        // A remesh to 333 cells with the same loss: the change is the
        // analytic one to the linear interpolation error of the previous
        // ln T, (dq_max^2 / 8) max |t0''| f.
        let c = composer();
        let s0 = star(400, m, age0, t0);
        let q0 = q_of(&s0.dm);
        let dq_max = q0.windows(2).map(|w| w[0] - w[1]).fold(0.0, f64::max);
        c.predict(&s0, dt).expect("record");
        c.mesh_generation
            .as_ref()
            .expect("set")
            .fetch_add(1, Ordering::AcqRel);
        let s1n = star(333, m - 2e28, age1, |q| t0(q) + dt1(q));
        let (_, coarse, _) = c.predict(&s1n, dt).expect("predict");
        let f = dt / (age1 - age0);
        let bound = dq_max * dq_max / 8.0 * 14.0 * f + 1e-12;
        let q1 = q_of(&s1n.dm);
        for k in 0..333 {
            // Cells outside the previous end cells take its end values.
            if q1[k] > q0[0] || q1[k] < q0[399] {
                continue;
            }
            let want = dt1(q1[k]) * f;
            let got = coarse[k] - s1n.ln_t[k];
            assert!(
                (got - want).abs() <= bound,
                "cell {k}: {got:e} vs {want:e}"
            );
        }
    }

    #[test]
    fn a_start_carried_through_the_remesh_is_used_by_index_not_interpolated() {
        let m = 2.6e33;
        let (age0, age1, dt) = (1e15, 2e15, 3e15);
        let s0 = star(400, m, age0, t0);
        let s1 = star(333, m, age1, |q| t0(q) + dt1(q));
        // The carry stands in for the remesher: it returns the previous
        // start on the 333 new cells as `ln T = t0(q)` exactly.
        let q1 = q_of(&s1.dm);
        let want_t: Vec<f64> = q1.iter().map(|&q| t0(q)).collect();
        let want_r = s1.ln_rho.clone();
        let c = composer();
        c.predict(&s0, dt).expect("record");
        c.mesh_generation
            .as_ref()
            .expect("set")
            .fetch_add(1, Ordering::AcqRel);
        let mut calls = 0;
        c.carry_starts(&s1.dm, &mut |lr: &[f64], lt: &[f64]| {
            calls += 1;
            assert_eq!((lr.len(), lt.len()), (400, 400));
            Ok(Some((want_r.clone(), want_t.clone())))
        })
        .expect("carry");
        assert_eq!(calls, 1);
        let (_, got, extrapolated) = c.predict(&s1, dt).expect("predict");
        assert!(extrapolated);
        // With the carried start the change is exactly the analytic one,
        // with no interpolation error.
        let f = dt / (age1 - age0);
        for k in 0..333 {
            let want = s1.ln_t[k] + (s1.ln_t[k] - want_t[k]) * f;
            assert!(
                (got[k] - want).abs() <= 1e-12,
                "cell {k}: {} vs {want}",
                got[k]
            );
        }
    }

    #[test]
    fn the_sign_test_tolerates_minus_the_newton_stop_and_less_in_hydrogen() {
        // Mass fractions are Y A: with A = 4 a molar abundance of
        // -2.5e-14 is X = -1e-13, the stop.
        let c = composer();
        let a = [1.0, 4.0];
        assert_eq!(c.stop.to_bits(), 1e-13f64.to_bits());
        assert!(!c.below_stop(&[0.1, -2.5e-14], &a, 0, true), "X = -stop");
        assert!(c.below_stop(&[0.1, -2.6e-14], &a, 0, true));
        assert!(!c.below_stop(&[0.1, -0.0], &a, 0, true));
        // Hydrogen: any negative value.
        assert!(c.below_stop(&[-1e-300, 0.2], &a, 0, true));
        assert!(!c.below_stop(&[0.0, 0.2], &a, 0, true));
        assert!(!c.below_stop(&[-1e-300, 0.2], &a, 1, true));
        // Hydrogen off the centre: down to -min(1e-12, stop), here the
        // stop 1e-13; with a stop of 1e-7, down to -1e-12.
        assert!(!c.below_stop(&[-1e-13, 0.2], &a, 0, false));
        assert!(c.below_stop(&[-1.1e-13, 0.2], &a, 0, false));
        let mut loose = composer();
        loose.stop = 1e-7;
        assert!(!loose.below_stop(&[-1e-12, 0.2], &a, 0, false));
        assert!(loose.below_stop(&[-1.1e-12, 0.2], &a, 0, false));
        assert!(!loose.below_stop(&[0.1, -2.5e-8], &a, 0, false));
    }

    /// `basic.net` mass fractions `h1 he3 he4 c12 n14 o16 ne20 mg24` with
    /// `h1 = h`.
    fn comp(h: f64) -> [f64; 8] {
        let rest = 1e-5 + 3e-3 + 1e-3 + 1e-2 + 2e-3 + 1e-3;
        [h, 1e-5, 1.0 - h - rest, 3e-3, 1e-3, 1e-2, 2e-3, 1e-3]
    }

    /// A zone of cells of 1e32 g at `rho = 50` with `ln T` and mass
    /// fractions per cell, at `age` (s).
    fn zone(age: f64, ln_t: &[f64], x: &[[f64; 8]]) -> State {
        let nz = ln_t.len();
        let mut xs = SpeciesMajor::zeros(8, nz);
        for (k, xk) in x.iter().enumerate() {
            for (i, v) in xk.iter().enumerate() {
                xs.set(i, k, *v);
            }
        }
        State {
            ln_rho: vec![<Exact as MathPolicy>::ln(50.0); nz],
            ln_t: ln_t.to_vec(),
            dm: vec![1e32; nz],
            age,
            x: xs,
            ..State::default()
        }
    }

    /// Mixing per face for `nz` cells: `lo = up = l` over `dt` between
    /// cells `k - 1` and `k` for `k` in `mixed`.
    fn faces(nz: usize, mixed: &[usize], l: f64, dt: f64) -> Vec<f64> {
        let mut a = vec![0.0; nz + 1];
        for &k in mixed {
            a[k] = l * 1e32 / dt;
        }
        a
    }

    fn bdf2() -> Composer {
        let mut c = composer();
        c.bdf2 = true;
        c.scheme_record = Some(Arc::new(Mutex::new(None)));
        c
    }

    /// One step of `dt` (s): the state is advanced and its age moved on.
    fn step(c: &Composer, s: &mut State, a: &[f64], dt: f64) {
        c.advance::<Exact>(s, a, dt, &mut CostCounters::default())
            .expect("solve");
        s.age += dt;
    }

    fn word(c: &Composer) -> Option<&'static str> {
        c.scheme_record
            .as_ref()
            .and_then(|r| *r.lock().expect("lock"))
    }

    #[test]
    fn a_cell_mixed_on_one_step_and_left_alone_on_the_next_does_not_change() {
        // Two cold cells (1e4 K, no burning) of different composition,
        // mixed over the first step and unmixed over the second. A
        // two-step start built from Y_n - Y_n-1 would move each by a third
        // of the first step's mixing change; the burn increment is zero.
        let dt = 1e13;
        let cold = <Exact as MathPolicy>::ln(1e4);
        let mut s = zone(dt, &[cold, cold], &[comp(0.7), comp(0.5)]);
        let c = bdf2();
        step(&c, &mut s, &faces(2, &[1], 0.3, dt), dt);
        let first = s.clone();
        let moved = (first.x.get(0, 0) - 0.7).abs();
        assert!(moved > 0.01, "the mixing moved h1 by {moved:e}");
        step(&c, &mut s, &faces(2, &[], 0.0, dt), dt);
        assert_eq!(word(&c), Some("bdf2"));
        for k in 0..2 {
            for i in 0..8 {
                let (u, v) = (s.x.get(i, k), first.x.get(i, k));
                assert!(
                    (u - v).abs() <= 4.0 * f64::EPSILON * v.abs(),
                    "cell {k} species {i}: {u:e} after {v:e}"
                );
            }
        }
    }

    #[test]
    fn a_step_accepted_without_bdf2_leaves_no_burn_increment_behind() {
        let hot = <Exact as MathPolicy>::ln(2.5e7);
        let mut s = zone(1e13, &[hot, hot], &[comp(0.7), comp(0.6)]);
        let c = bdf2();
        step(&c, &mut s, &faces(2, &[], 0.0, 1.0), 2e13);
        assert!(c.bdf2_previous::<8>(&s, 2e13).expect("ok").is_some());
        c.forget_increments();
        assert!(c.bdf2_previous::<8>(&s, 2e13).expect("ok").is_none());
        assert_eq!(word(&c), Some("no history"));
    }

    #[test]
    fn without_mixing_the_start_is_bdf2s_to_four_ulp() {
        // B_n = Y_n - Y_n-1 exactly, and Y_n + c B_n = a Y_n - b Y_n-1 to
        // rounding, with a = 1 + c, b = c, at w = 0.6.
        let hot = <Exact as MathPolicy>::ln(2.5e7);
        let mut s = zone(1e13, &[hot, hot], &[comp(0.7), comp(0.6)]);
        let a = faces(2, &[], 0.0, 1.0);
        let c = bdf2();
        step(&c, &mut s, &a, 2e13);
        let y = |s: &State| -> Vec<[f64; 8]> {
            let am = c.net.species.a().to_vec();
            (0..2)
                .map(|k| std::array::from_fn(|i| s.x.get(i, k) / am[i]))
                .collect()
        };
        let y1 = y(&s);
        step(&c, &mut s, &a, 2e13);
        let y2 = y(&s);
        let (w, b) = c.bdf2_previous::<8>(&s, 1.2e13).expect("ok").expect("b");
        assert_eq!(w.to_bits(), 0.6f64.to_bits());
        let (cw, _) = increment_weights(w);
        let (aw, bw) = (1.0 + cw, cw);
        for k in 0..2 {
            for i in 0..8 {
                assert_eq!(b[k][i].to_bits(), (y2[k][i] - y1[k][i]).to_bits());
                let start = y2[k][i] + cw * b[k][i];
                let bdf = aw * y2[k][i] - bw * y1[k][i];
                let ulp = f64::EPSILON * (aw * y2[k][i]).abs();
                assert!(
                    (start - bdf).abs() <= 4.0 * ulp,
                    "cell {k} species {i}: {start:e} vs {bdf:e}"
                );
            }
        }
    }

    /// Centre `h1` of cell `k` after `n` equal steps over `total` (s) in a
    /// zone with `ln T` per cell and mixing faces `mixed` at `l`, with BDF2
    /// on or off.
    fn h1_after(
        on: bool,
        n: usize,
        total: f64,
        ln_t: &[f64],
        mixed: &[usize],
        l: f64,
    ) -> Vec<f64> {
        let nz = ln_t.len();
        let mut s = zone(1e13, ln_t, &vec![comp(0.7); nz]);
        let dt = total / f64::from(u32::try_from(n).expect("a small count"));
        let a = faces(nz, mixed, l, dt);
        let mut c = bdf2();
        c.bdf2 = on;
        for _ in 0..n {
            step(&c, &mut s, &a, dt);
            if on && n > 1 {
                assert_ne!(word(&c), Some("bdf2 partial"));
            }
        }
        (0..nz).map(|k| s.x.get(0, k)).collect()
    }

    /// The observed order of a sequence `e(n), e(2n), e(4n)` of errors
    /// (the coarser pair's and the finer pair's log2 ratios).
    fn orders(f: impl Fn(usize) -> f64, reference: f64) -> (f64, f64) {
        let e: Vec<f64> = [8, 16, 32]
            .iter()
            .map(|&n| (f(n) - reference).abs())
            .collect();
        let log2 = |r: f64| {
            <Exact as MathPolicy>::ln(r) / spyres_next_num::consts::LN_2
        };
        (log2(e[0] / e[1]), log2(e[1] / e[2]))
    }

    #[test]
    fn the_burn_increment_is_second_order_in_a_burn_and_in_a_mixed_zone() {
        // Hydrogen burning at 2.5e7 K for 5e14 s (h1 0.7 to about 0.4):
        // one cell, and four cells at different temperatures joined by
        // fast mixing.
        let total = 5e14;
        let hot = <Exact as MathPolicy>::ln(2.5e7);
        let t4: Vec<f64> = [2.3e7, 2.4e7, 2.5e7, 2.6e7]
            .iter()
            .map(|t| <Exact as MathPolicy>::ln(*t))
            .collect();
        let cases: [(&[f64], &[usize], usize); 2] =
            [(&[hot], &[], 0), (&t4, &[1, 2, 3], 3)];
        for (ln_t, mixed, k) in cases {
            let reference = h1_after(true, 512, total, ln_t, mixed, 1e3)[k];
            let (p1, p2) = orders(
                |n| h1_after(true, n, total, ln_t, mixed, 1e3)[k],
                reference,
            );
            assert!(p1 > 1.8 && p2 > 1.8, "BDF2 orders {p1:.2} {p2:.2}");
            let reference = h1_after(false, 512, total, ln_t, mixed, 1e3)[k];
            let (q1, q2) = orders(
                |n| h1_after(false, n, total, ln_t, mixed, 1e3)[k],
                reference,
            );
            assert!(
                q1 < 1.3 && q2 < 1.3,
                "backward Euler orders {q1:.2} {q2:.2}"
            );
        }
    }

    #[test]
    fn without_burning_and_mixing_a_hot_zone_keeps_every_mass_fraction() {
        // MESA's `dxdt_nuc_factor = 0` (`struct_burn_mix.f90:79`): four
        // hot cells that burn with the default lose hydrogen; with
        // `burn_composition` off and no mixing every mass fraction keeps
        // its bits, so each cell's sum and each species' total too.
        let dt = 2e14;
        let t4: Vec<f64> = [2.3e7, 2.4e7, 2.5e7, 2.6e7]
            .iter()
            .map(|t| <Exact as MathPolicy>::ln(*t))
            .collect();
        let x: Vec<[f64; 8]> =
            [0.7, 0.65, 0.6, 0.55].iter().map(|h| comp(*h)).collect();
        let start = zone(1e13, &t4, &x);
        let still = faces(4, &[], 0.0, dt);
        let mut on = start.clone();
        step(&composer(), &mut on, &still, dt);
        for k in 0..4 {
            assert!(on.x.get(0, k) < start.x.get(0, k), "cell {k} burns");
        }
        let mut off_c = composer();
        off_c.burn_composition = false;
        let mut off = start.clone();
        step(&off_c, &mut off, &still, dt);
        for k in 0..4 {
            for i in 0..8 {
                assert_eq!(
                    off.x.get(i, k).to_bits(),
                    start.x.get(i, k).to_bits(),
                    "species {i} cell {k}"
                );
            }
        }
    }

    #[test]
    fn without_mixing_and_burning_a_mixed_zone_keeps_every_mass_fraction() {
        // MESA's `mix_factor = 0` with `dxdt_nuc_factor = 0`
        // (`relax.f90:372`, `:3880`): four hot cells of different
        // hydrogen joined by mixed faces even out with mixing on; with
        // `mix_composition` and `burn_composition` off every mass
        // fraction keeps its bits (the solve is skipped).
        let dt = 2e14;
        let t4: Vec<f64> = [2.3e7, 2.4e7, 2.5e7, 2.6e7]
            .iter()
            .map(|t| <Exact as MathPolicy>::ln(*t))
            .collect();
        let x: Vec<[f64; 8]> =
            [0.7, 0.65, 0.6, 0.55].iter().map(|h| comp(*h)).collect();
        let start = zone(1e13, &t4, &x);
        let a = faces(4, &[1, 2, 3], 3.0, dt);
        let mut mixed_c = composer();
        mixed_c.burn_composition = false;
        let mut mixed = start.clone();
        step(&mixed_c, &mut mixed, &a, dt);
        let spread = |s: &State| s.x.get(0, 0) - s.x.get(0, 3);
        assert!(spread(&mixed) < 0.5 * spread(&start), "the zone mixes");
        // Mixing off with burning on burns each cell as with no mixed
        // face at all, bit for bit.
        let mut burn_c = composer();
        burn_c.mix_composition = false;
        let (mut burnt, mut alone) = (start.clone(), start.clone());
        step(&burn_c, &mut burnt, &a, dt);
        step(&composer(), &mut alone, &faces(4, &[], 0.0, dt), dt);
        for k in 0..4 {
            for i in 0..8 {
                assert_eq!(
                    burnt.x.get(i, k).to_bits(),
                    alone.x.get(i, k).to_bits(),
                    "burn only: species {i} cell {k}"
                );
            }
        }
        let mut off_c = composer();
        off_c.burn_composition = false;
        off_c.mix_composition = false;
        let mut off = start.clone();
        step(&off_c, &mut off, &a, dt);
        for k in 0..4 {
            for i in 0..8 {
                assert_eq!(
                    off.x.get(i, k).to_bits(),
                    start.x.get(i, k).to_bits(),
                    "species {i} cell {k}"
                );
            }
        }
    }

    #[test]
    fn mixing_moves_no_species_mass_and_each_cell_sums_to_one() {
        // A hot mixed zone of four cells over three steps: the species
        // mass changes by the summed burn increments alone (the mixing
        // moves none), to the Newton stop: the mixed cells' increments use
        // the rates of the last iterate, one correction short of the
        // solution (`1e-9` of the change; measured `3e-13`).
        let dt = 2e14;
        let t4: Vec<f64> = [2.3e7, 2.4e7, 2.5e7, 2.6e7]
            .iter()
            .map(|t| <Exact as MathPolicy>::ln(*t))
            .collect();
        let x: Vec<[f64; 8]> =
            [0.7, 0.65, 0.6, 0.55].iter().map(|h| comp(*h)).collect();
        let mut s = zone(1e13, &t4, &x);
        let a = faces(4, &[1, 2, 3], 3.0, dt);
        let c = bdf2();
        let am = c.net.species.a().to_vec();
        for _ in 0..3 {
            let before = s.clone();
            step(&c, &mut s, &a, dt);
            let b = c
                .increments
                .lock()
                .expect("lock")
                .last
                .clone()
                .expect("increment")
                .b;
            for i in 0..8 {
                let change: f64 = (0..4)
                    .map(|k| {
                        s.dm[k] * (s.x.get(i, k) - before.x.get(i, k)) / am[i]
                    })
                    .sum();
                let burn: f64 = (0..4).map(|k| s.dm[k] * b[k][i]).sum();
                let mass: f64 =
                    (0..4).map(|k| s.dm[k] * s.x.get(i, k) / am[i]).sum();
                assert!(
                    (change - burn).abs() <= 1e-9 * change.abs() + 1e-14 * mass,
                    "species {i}: change {change:e} burn {burn:e} of {mass:e}"
                );
            }
            for k in 0..4 {
                let sum: f64 = (0..8).map(|i| s.x.get(i, k)).sum();
                assert!((sum - 1.0).abs() <= 1e-14, "cell {k}: sum X {sum}");
            }
        }
        assert_eq!(word(&c), Some("bdf2"));
    }

    /// The remap as first written (every old cell tested for every new
    /// one), kept as the reference for [`remap_cells`].
    fn remap_cells_all_pairs(
        dm_old: &[f64],
        v: &[[f64; 2]],
        dm_new: &[f64],
    ) -> Vec<[f64; 2]> {
        let faces = |dm: &[f64]| -> Vec<(f64, f64)> {
            let mut out = vec![(0.0, 0.0); dm.len()];
            let mut below = 0.0;
            for k in (0..dm.len()).rev() {
                out[k] = (below, below + dm[k]);
                below += dm[k];
            }
            out
        };
        let (fo, fnew) = (faces(dm_old), faces(dm_new));
        (0..dm_new.len())
            .map(|j| {
                let (lo, hi) = fnew[j];
                let tol = 1e-12 * dm_new[j];
                let over: Vec<usize> = (0..dm_old.len())
                    .filter(|&k| fo[k].1 > lo + tol && fo[k].0 < hi - tol)
                    .collect();
                match over.as_slice() {
                    [] => v[0],
                    [k] => v[*k],
                    ks => {
                        let mut acc = [0.0; 2];
                        let mut mass = 0.0;
                        for &k in ks {
                            let m = fo[k].1.min(hi) - fo[k].0.max(lo);
                            mass += m;
                            for i in 0..2 {
                                acc[i] += m * v[k][i];
                            }
                        }
                        std::array::from_fn(|i| acc[i] / mass)
                    }
                }
            })
            .collect()
    }

    #[test]
    fn the_walking_remap_gives_the_all_pairs_remaps_bits() {
        // Meshes from a fixed linear congruential sequence: masses from
        // 1e-6 to 1 (g, scaled), new meshes made by splitting, merging and
        // moving old faces, and a mesh with no relation to the old one.
        let mut state = 12_345u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 8) / f64::from(1u32 << 24)
        };
        for _ in 0..200 {
            let n_old = 1 + (0..60).filter(|_| next() < 0.5).count();
            let dm_old: Vec<f64> =
                (0..n_old).map(|_| 1e32 * (1e-6 + next())).collect();
            let v: Vec<[f64; 2]> =
                (0..n_old).map(|_| [next() - 0.5, next() * 1e-3]).collect();
            let mut dm_new = Vec::new();
            for &m in &dm_old {
                let r = next();
                if r < 0.3 {
                    dm_new.push(m * 0.5);
                    dm_new.push(m - m * 0.5);
                } else if r < 0.5 && !dm_new.is_empty() {
                    let last = dm_new.len() - 1;
                    dm_new[last] += m;
                } else if r < 0.7 {
                    let f = 0.2 + 0.6 * next();
                    dm_new.push(m * f);
                    dm_new.push(m * (1.0 - f));
                } else {
                    dm_new.push(m);
                }
            }
            let fresh: Vec<f64> =
                (0..n_old + 3).map(|_| 1e32 * (1e-6 + next())).collect();
            for new in [&dm_new, &fresh] {
                let got = remap_cells(&dm_old, &v, new);
                let want = remap_cells_all_pairs(&dm_old, &v, new);
                for (g, w) in got.iter().zip(&want) {
                    for i in 0..2 {
                        assert_eq!(g[i].to_bits(), w[i].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn a_failed_solve_puts_the_cells_with_a_negative_start_on_backward_euler() {
        // A hot cell burns h1 from 0.7 to 0.34 over 5e14 s, then takes a
        // step three times longer: w = 3, c = 9 / 7, and the start Y_n + c
        // B_n of h1 is -0.12. Newton fails from it (40 iterations); the
        // hot cell goes to backward Euler and the step is that of backward
        // Euler from the same state (h1 0.076). The cold cell beside it
        // does not burn. (At w = 5 backward Euler fails too.)
        let hot = <Exact as MathPolicy>::ln(2.5e7);
        let cold = <Exact as MathPolicy>::ln(1e4);
        let mut s = zone(1e13, &[hot, cold], &[comp(0.7), comp(0.7)]);
        let a = faces(2, &[], 0.0, 1.0);
        let c = bdf2();
        step(&c, &mut s, &a, 5e14);
        let after_first = s.clone();
        step(&c, &mut s, &a, 1.5e15);
        assert_eq!(word(&c), Some("failed solve"));
        let mut be = after_first;
        let mut c_be = bdf2();
        c_be.bdf2 = false;
        step(&c_be, &mut be, &a, 1.5e15);
        for i in 0..8 {
            let (u, v) = (s.x.get(i, 0), be.x.get(i, 0));
            assert!(
                (u - v).abs() <= 1e-12 * v.abs().max(1e-30),
                "species {i}: {u:e} vs backward Euler {v:e}"
            );
        }
        assert!(s.x.get(0, 0) >= 0.0);
    }

    #[test]
    fn a_later_pass_of_the_same_step_starts_with_the_held_cells() {
        let cold = <Exact as MathPolicy>::ln(1e4);
        let s = zone(1e13, &[cold; 3], &[comp(0.7); 3]);
        let c = bdf2();
        c.increments.lock().expect("lock").held = Some(Held {
            age: 1e13,
            dt: 2e12,
            dm: s.dm.clone(),
            be: vec![false, true, false],
        });
        let mut be = vec![false; 3];
        c.held_cells(&s, 2e12, &mut be).expect("ok");
        assert_eq!(be, [false, true, false]);
        // Another step, or another mesh: nothing held.
        let mut be = vec![false; 3];
        c.held_cells(&s, 1e12, &mut be).expect("ok");
        assert_eq!(be, [false; 3]);
        let mut moved = s.clone();
        moved.dm[0] *= 1.0 + f64::EPSILON;
        c.held_cells(&moved, 2e12, &mut be).expect("ok");
        assert_eq!(be, [false; 3]);
    }

    #[test]
    fn a_remeshed_increment_is_the_parents_in_split_cells_and_conserved_in_merges(
    ) {
        // Old cells (surface first) 1, 2, 3, 4 g; new: the outer two
        // merged, the third split in two, the centre cell kept.
        let dm_old = [1.0, 2.0, 3.0, 4.0];
        let v = [[1.0], [4.0], [-2.0], [0.5]];
        let dm_new = [3.0, 1.5, 1.5, 4.0];
        let got = remap_cells(&dm_old, &v, &dm_new);
        assert_eq!(got[0][0], (1.0 * 1.0 + 2.0 * 4.0) / 3.0);
        assert_eq!(got[1][0].to_bits(), (-2.0f64).to_bits());
        assert_eq!(got[2][0].to_bits(), (-2.0f64).to_bits());
        assert_eq!(got[3][0].to_bits(), 0.5f64.to_bits());
        let m0: f64 = dm_old.iter().zip(&v).map(|(m, x)| m * x[0]).sum();
        let m1: f64 = dm_new.iter().zip(&got).map(|(m, x)| m * x[0]).sum();
        assert!((m0 - m1).abs() <= 1e-15 * m0.abs());
    }

    #[test]
    fn a_cloned_composer_keeps_the_mismatch_gate() {
        // `#2226`: a clone that dropped the gate would run the corrector
        // pass on every try.
        let mut c = composer();
        c.corrector = true;
        c.mismatch_gate = Some(1e-2);
        let d = c.clone();
        assert_eq!(d.mismatch_gate, Some(1e-2));
        assert!(d.corrector);
    }

    #[test]
    fn burn_row_compose_sweeps_then_retries_at_half_dt_when_not_converged() {
        let mut c = composer();
        c.corrector = true;
        c.response = Some(ResponseCorrector {
            second_pass_above: f64::INFINITY,
            reject_est_above: f64::INFINITY,
            reject_clip_above: f64::INFINITY,
            regrow_factor: 0.0,
            ..ResponseCorrector::default()
        });
        c.burn_row_compose = true;
        c.burn_row_max_sweeps = 2;
        let rec = Arc::new(Mutex::new(response::BurnRecord {
            eps: vec![[1.0e10, 0.0, 5.0e10, 0.0, 0.0]],
            region: vec![[0.0; 4]],
        }));
        c.burn_record = Some(Arc::clone(&rec));
        let dt = 1.0e5;
        let mut trial = zone(1.0e13, &[1.0e-2], &[comp(0.7)]);
        let x_before = trial.x.clone();
        let arm = |c: &Composer| {
            let mut t = c.response_try.lock().expect("lock");
            t.dt = vec![dt];
            t.burn_row_dt = dt;
            t.ln_rho = vec![0.0];
            t.ln_t = vec![0.0];
            t.burn_row_eps_c = vec![1.0e10];
            t.burn_row_eps_gross = vec![1.0e10];
            t.burn_row_eps_neu = vec![0.0];
            t.pending = true;
        };

        // Sweep 1: e_s = 1.05e10 (5% gap > 1%) -> requests sweep 2, no overwrite.
        arm(&c);
        let changed = c.after_structure::<Exact>(&mut trial).expect("sweep 1");
        assert!(!changed);
        assert!(same_bits(&trial.x, &x_before));
        assert!(c.response_try.lock().expect("lock").go);

        // Sweep 2: still 5% gap -> retries at 0.5 * dt with BURN_ROW_RETRY.
        arm(&c);
        let err = c
            .after_structure::<Exact>(&mut trial)
            .expect_err("sweep 2 retries");
        match err {
            EngineError::Solve(SolveError::Micro(
                MicroError::OutOfDomain { provider, zone },
            )) => {
                assert_eq!(provider, crate::time::BURN_ROW_RETRY);
                assert_eq!(zone, 0);
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(c.dt_hint.take(), Some(0.5 * dt));
        assert_eq!(c.safeguards.tally().burn_row_retries, 1);
        assert!(same_bits(&trial.x, &x_before));
        assert!(c.clone().burn_row_compose);
        assert_eq!(c.clone().burn_row_max_sweeps, 2);

        // Converged case: e_s = 1.0005e10 (0.05% gap <= 0.1% L1) -> accepts.
        {
            let mut t = c.response_try.lock().expect("lock");
            t.pass = 0;
            t.go = true;
        }
        trial.ln_t[0] = 1.0e-4;
        arm(&c);
        let changed = c.after_structure::<Exact>(&mut trial).expect("accept");
        assert!(!changed);
        assert!(same_bits(&trial.x, &x_before));
        assert!(!c.response_try.lock().expect("lock").go);
        let sg = c.safeguards.tally();
        assert_eq!(sg.burn_row_steps, 1);
        assert_eq!(sg.burn_row_pass1_accepted, 1);
        assert_eq!(sg.burn_row_sweeps, 1);

        // Even with core_edge (`bdf2_by_core`), sweep 1 accepts immediately
        // when check.ok holds (`sum_ok && cell_ok && l1_ok`).
        c.bdf2_by_core = true;
        {
            let mut t = c.response_try.lock().expect("lock");
            t.pass = 0;
            t.go = true;
        }
        arm(&c);
        c.after_structure::<Exact>(&mut trial)
            .expect("pass 1 accept");
        assert!(!c.response_try.lock().expect("lock").go);
        let sg2 = c.safeguards.tally();
        assert_eq!(sg2.burn_row_steps, 2);
        assert_eq!(sg2.burn_row_pass1_accepted, 2);
        assert_eq!(sg2.burn_row_sweeps, 2);

        // When sweep 1 fails check.ok and sweep 2 passes, pass1_accepted does
        // not increment.
        {
            let mut t = c.response_try.lock().expect("lock");
            t.pass = 0;
            t.go = true;
        }
        trial.ln_t[0] = 0.01;
        arm(&c);
        c.after_structure::<Exact>(&mut trial)
            .expect("sweep 1 reject");
        assert!(c.response_try.lock().expect("lock").go);
        trial.ln_t[0] = 1.0e-4;
        arm(&c);
        c.after_structure::<Exact>(&mut trial)
            .expect("sweep 2 accept");
        assert!(!c.response_try.lock().expect("lock").go);
        let sg3 = c.safeguards.tally();
        assert_eq!(sg3.burn_row_steps, 3);
        assert_eq!(sg3.burn_row_pass1_accepted, 2);
        assert_eq!(sg3.burn_row_sweeps, 4);
    }

    #[test]
    fn compose_intermediate_negative_iterate_clamps_without_premature_reject() {
        let c = composer();
        let a = [1.0, 4.0];
        let y = [[0.7, (0.3 + 5.38e-5) / 4.0], [-5.38e-5, 1.0000538 / 4.0]];
        let (xc, yc, below_min) = c
            .clean_iterate(&y, &a, -1.0e-5, 1.0e-4, 3)
            .expect("intermediate negative iterate must clamp cleanly");
        assert!(below_min);
        assert_eq!(xc[1][0], 0.0);
        assert_eq!(yc[1][0], 0.0);
        assert!((xc[1][0] + xc[1][1] - 1.0).abs() <= 1.0e-12);
        // Converged strict check still rejects persistent negative mass fraction.
        let err = c
            .clean(&y, &a, -1.0e-5, 1.0e-4, 3)
            .expect_err("strict clean must still reject X < min_xa_hard_limit");
        assert!(
            err.to_string().contains("diverged at iteration 3"),
            "unexpected error: {err}"
        );
        assert_eq!(c.safeguards.tally().compose_rejected[0], 1);
    }

    #[test]
    fn adaptive_pass_accepts_below_limit_with_zero_extra_passes() {
        assert_eq!(
            adaptive_pass_decision(2, None, 5.0e-4, 1.0e-3),
            AdaptivePassAction::Accept
        );
    }

    #[test]
    fn adaptive_pass_takes_extra_pass_on_10x_contraction_and_succeeds() {
        assert_eq!(
            adaptive_pass_decision(2, None, 4.1e-1, 1.0e-2),
            AdaptivePassAction::TakeExtraPass
        );
        assert_eq!(
            adaptive_pass_decision(3, Some(4.1e-1), 2.7e-6, 1.0e-2),
            AdaptivePassAction::Accept
        );
    }

    #[test]
    fn adaptive_pass_retries_half_dt_when_contraction_stalls() {
        assert_eq!(
            adaptive_pass_decision(3, Some(0.4), 0.2, 1.0e-2),
            AdaptivePassAction::RetryHalfDt {
                reason:
                    spyres_next_engine::split::AdaptiveRetryReason::Contraction,
            }
        );
    }

    #[test]
    fn adaptive_pass_retries_half_dt_at_pass_6_still_above_limit() {
        assert_eq!(
            adaptive_pass_decision(6, Some(1.0), 0.05, 1.0e-2),
            AdaptivePassAction::RetryHalfDt {
                reason:
                    spyres_next_engine::split::AdaptiveRetryReason::PassLimit,
            }
        );
    }

    #[test]
    fn adaptive_pass_never_accepts_nonfinite_error_or_nonpositive_limit() {
        use spyres_next_engine::split::AdaptiveRetryReason;
        for bad_err in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                adaptive_pass_decision(2, None, bad_err, 1.0e-2),
                AdaptivePassAction::RetryHalfDt {
                    reason: AdaptiveRetryReason::NonFiniteError,
                },
                "e_new={bad_err}"
            );
        }
        for bad_limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                adaptive_pass_decision(2, None, 1.0e-5, bad_limit),
                AdaptivePassAction::RetryHalfDt {
                    reason: AdaptiveRetryReason::InvalidLimit,
                },
                "limit={bad_limit}"
            );
        }
    }

    #[test]
    fn solve_dyn_matches_solve_n_at_n8() {
        let net =
            Arc::new(StarNetwork::from_name("basic.net").expect("basic.net"));
        let sp = &net.species;
        assert_eq!(sp.n(), 8);
        let nz = 4;
        let mut x = SpeciesMajor::zeros(8, nz);
        for k in 0..nz {
            let h = 0.65 - 0.05 * k as f64;
            let he = 0.33 + 0.05 * k as f64;
            x.set(sp.h1, k, h);
            x.set(sp.he4, k, he);
            if let Some(i) = sp.index("c12") {
                x.set(i, k, 0.005);
            }
            if let Some(i) = sp.index("n14") {
                x.set(i, k, 0.01);
            }
            if let Some(i) = sp.index("o16") {
                x.set(i, k, 0.005);
            }
        }
        let mk_state = || State {
            dm: vec![1.0e32, 1.2e32, 0.9e32, 1.1e32],
            ln_rho: vec![3.0, 3.2, 3.5, 3.7],
            ln_t: vec![17.0, 17.2, 17.4, 17.5],
            x: x.clone(),
            ..State::default()
        };
        let a = [0.0, 1.0e22, 5.0e21, 0.0, 0.0];
        let dt = 1.0e11;
        let c_fix = Composer::new(Arc::clone(&net), 1.0e-5);
        let c_dyn = Composer::new(Arc::clone(&net), 1.0e-5);
        let mut s_fix = mk_state();
        let mut s_dyn = mk_state();
        let mut w_fix = CostCounters::default();
        let mut w_dyn = CostCounters::default();
        let b_fix = c_fix
            .solve::<Exact, 8, 64, 24>(&mut s_fix, &a, dt, &mut w_fix)
            .expect("solve_n");
        let b_dyn = c_dyn
            .solve_dyn::<Exact>(&mut s_dyn, &a, dt, &mut w_dyn)
            .expect("solve_dyn");
        assert!(
            (b_fix - b_dyn).abs() <= 1.0e-13 * b_fix.abs().max(1.0),
            "burn measure mismatch: fix={b_fix:e} dyn={b_dyn:e}"
        );
        for k in 0..nz {
            for i in 0..8 {
                let vf = s_fix.x.get(i, k);
                let vd = s_dyn.x.get(i, k);
                assert!(
                    (vf - vd).abs() <= 1.0e-13,
                    "zone={k} species={i}: fix={vf:.17e} dyn={vd:.17e}"
                );
            }
        }
        let tf = c_fix.safeguards.tally();
        let td = c_dyn.safeguards.tally();
        assert!(
            (tf.burn_energy_last - td.burn_energy_last).abs()
                <= 1.0e-13 * tf.burn_energy_last.abs().max(1.0),
            "energy mismatch: fix={:e} dyn={:e}",
            tf.burn_energy_last,
            td.burn_energy_last
        );
        assert!(
            (tf.burn_neu_last - td.burn_neu_last).abs()
                <= 1.0e-13 * tf.burn_neu_last.abs().max(1.0),
            "neu mismatch: fix={:e} dyn={:e}",
            tf.burn_neu_last,
            td.burn_neu_last
        );
    }
}
