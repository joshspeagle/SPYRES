// SPDX-License-Identifier: GPL-3.0-or-later
//! Premixing's cells with this crate's microphysics (`#2225`): MESA's
//! `update_model_` (`star/private/conv_premix.f90:1283-1350`) in its
//! default fixed-`P_gas` mode, as [`crate::premix::PremixCells`].
//!
//! A cell mixed to a new composition keeps its temperature and the gas
//! pressure of the try's start state, its density found by Newton's method
//! on `ln P_gas(ln rho)` to round-off ([`solve_pgas_t`]; MESA stops at
//! `1e-8` in `log rho` and writes the gas pressure it reached back, so its
//! target moves by up to that much with each update of the cell). The
//! opacity takes the cell's new density, free-electron number and `eta`
//! (MESA's `store_eos_for_cell` writes them before `set_micro_vars`,
//! `star/private/micro.f90:379, 398`), and the convection of each face inside
//! the zone takes the two cells' new values, with the composition term of
//! the Ledoux criterion zero. Time-dependent convection is not supported
//! here (the faces would need the step's start speeds).
//!
//! A cell whose mass fractions are bit for bit those of its last solve is
//! not solved again. The stage ([`PremixStage::run`]) searches with the
//! fast path ([`LabPremix::set_fast`]): MESA's stopping tolerance in the
//! density search, and lazy face updates ([`Lazy`]); at its end every
//! cell it changed is solved to round-off and every face it classed is
//! classed again, and if any class differs the stage is repeated from its
//! start on the exact path.

use std::borrow::Cow;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use spyres_next_engine::state::{Derived, State};
use spyres_next_eos::{FastEos, ZoneEos};
use spyres_next_micro::{finish_zone, OracleKap};
use spyres_next_num::{MathPolicy, Plain, Real};

use crate::consts::G;
use crate::ledoux_term::I_LN_PGAS;
use crate::mlt::{Convection, MixClass};
use crate::physics::{face_mixing_with, Cell, CellData};
use crate::predictive_trial::solve_pgas_t;
use crate::premix::PremixCells;
#[cfg(doc)]
use crate::premix::PremixSettings;
use crate::tdc::TdcStep;

/// Index of the mean molecular weight in the EOS results (`i_mu`).
const I_MU: usize = 3;

/// Fewest cells a parallel task of an update takes.
const MIN_CELLS_PER_TASK: usize = 8;

/// MESA's stopping tolerance of the density search at fixed `P_gas` and
/// `T`, `1e-8` in `log10 P_gas` (`LOGPGAS_TOL`,
/// `star/private/micro.f90:311`), here in `ln P_gas`.
const SEARCH_TOL: f64 = 1e-8 * std::f64::consts::LN_10;

/// Largest `|dX|` (summed over species) taken as round-off of the
/// renormalised mass fractions rather than a change of composition
/// ([`Lazy`]).
const DX_ROUND_OFF: f64 = 1e-12;

/// How far the search tolerance can move a face's distance `y` from the
/// class boundary ([`Lazy`]): `(1 + |y|) * SEARCH_TOL`, the density's
/// error at `|d ln P_gas / d ln rho|` near one moving `grad_rad / grad_ad`
/// by about its own size times it.
fn search_noise(y: f64) -> f64 {
    (1.0 + y.abs()) * SEARCH_TOL
}

/// Safety factor of lazy face updates on the learned sensitivity
/// ([`Lazy`]; 10 left a measured ratio of 7.2 too close, 20 costs about
/// 7 % more solves).
const LAZY_FACTOR: f64 = 20.0;

/// One cell's microphysics after an update (`mu` NaN: the cell is still
/// the start state's, whose molecular weight is evaluated when read).
#[derive(Clone)]
struct CellState<P: MathPolicy> {
    cell: Cell<Plain<P>>,
    mu: f64,
}

/// The cells of one state for premixing, with this crate's EOS, opacity
/// and mixing length.
pub struct LabPremix<P: MathPolicy> {
    nz: usize,
    species: usize,
    dm: Vec<f64>,
    m: Vec<f64>,
    r: Vec<f64>,
    grav: Vec<f64>,
    ln_t: Vec<f64>,
    /// `ln P_gas` and the mean molecular weight of each cell at the start
    /// state, evaluated when first read.
    start: Vec<OnceLock<Result<(f64, f64), String>>>,
    /// The first failure of such an evaluation where it could not be
    /// returned.
    start_error: Mutex<Option<String>>,
    /// The start state's density and mass fractions (cell-major).
    ln_rho0: Vec<f64>,
    xa0: Vec<f64>,
    /// Current density and mass fractions (cell-major).
    ln_rho: Vec<f64>,
    xa: Vec<f64>,
    /// The mass fractions of each cell's last solve (`NaN`: none yet).
    solved_x: Vec<f64>,
    cells: Vec<CellState<P>>,
    /// Face class (convective), convective velocity (cm s^-1) and mixing
    /// length (cm).
    conv_f: Vec<bool>,
    vc: Vec<f64>,
    ml: Vec<f64>,
    conv: Convection,
    /// Alpha per face (empty: `conv.alpha` at every face).
    alpha: Vec<f64>,
    /// Time-dependent convection's context per face (empty, or `None` at
    /// a face: the local theory there).
    tdc: Vec<Option<TdcStep>>,
    /// Rotational `ft_rot / fp_rot` multiplier per face on `grad_rad`
    /// (`turb_info.f90:125-129`; empty: `1.0` at every face).
    gradr_face: Vec<f64>,
    eos: Arc<FastEos>,
    kap: OracleKap,
    /// Largest `|ln P_gas - target|` left by an updated cell.
    pub max_residual: f64,
    /// The fast path's record (`None`: the exact path).
    lazy: Option<Lazy>,
}

/// The fast path: the density search stops at MESA's tolerance, and a
/// face inside a zone keeps its class while its distance from the class
/// boundary at its last evaluation stays above a bound on how far the
/// zone's composition change since then can move it.
///
/// The distance is `y = grad_rad / grad_ad - 1` (the zone's faces take no
/// composition term), which sets the class of a face of the local theories
/// where its sign agrees with the class. A face is skipped while
/// `LAZY_FACTOR * (s * |dX| + e + t) < |y|`, with `|dX|` the change of its two
/// cells' mass fractions (summed over species) since its last evaluation,
/// `s` the largest `(|dy| - e) / |dX|` seen at the face or its two
/// neighbours (before the face has one, at any face of the call), and `e`
/// the largest `|dy|` seen where `|dX|` was round-off (the start state's
/// microphysics against the cells' own), and `t` what the search
/// tolerance can move `y` by ([`search_noise`]); its two cells are then
/// not solved either. The faces next to an interior face that stopped
/// convecting and the new edge face of the update that ends an advance
/// are always evaluated, and a speed read anywhere else is made on demand
/// from the current mass fractions, so the order of the boundaries and
/// the zone table see the values an evaluation gives (the molecular
/// weight and mixing length, read only for the unported time limit, are
/// not: see [`LabPremix::mu`](PremixCells::mu)). A face keeps the class it started
/// with (its `y` from the start state's microphysics) only once `e`
/// includes a face's first evaluation against its start value.
///
/// What is checked: at the end every changed cell is solved to round-off
/// and every face the call classed is classed again ([`LabPremix::
/// finish_fast`]); a class that differs means the bound failed, and the
/// stage is repeated on the exact path. A class that changed and changed
/// back while carried within the search is not seen by that check; it
/// needs the face's sensitivity to exceed `LAZY_FACTOR` times the largest
/// one seen. The ratio of a carried face's change at its next evaluation
/// to the change its bound assumed ([`LazyStats::max_ratio`]) measured at
/// most 1.08 on the band models of the premix oracle and 7.2 over the
/// 16 Msun `conv_premix` test case's second stage (an envelope face first
/// evaluated against its start value, and faces at the core's edge
/// approaching the class boundary), against a factor of 20.
struct Lazy {
    /// The call's largest `|dy| / |dX|`, net of [`Lazy::noise`].
    s: f64,
    /// The call's largest `|dy|` where `|dX|` is round-off: the
    /// difference between the start state's microphysics and the cells'
    /// own.
    noise: f64,
    /// Whether `noise` includes a face's first evaluation against its
    /// start state's value; until then no face keeps the class it
    /// started with.
    seed_noise_seen: bool,
    /// Per face: `y` at its last evaluation (`NaN`: never skip), its own
    /// largest `|dy| / |dX|` (zero: none yet), the sensitivity the last
    /// update that carried its class assumed, whether its class is now
    /// carried, and whether it was in the update range when either of its
    /// cells last changed.
    faces: Vec<FaceRec>,
    /// Per face: the mass fractions of its two cells at its last
    /// evaluation (`2 * species`).
    x: Vec<f64>,
    /// Per cell: whether its mass fractions changed since its last solve,
    /// and whether that solve stopped at the search tolerance.
    stale: Vec<bool>,
    rough: Vec<bool>,
    /// The cell range of the last update.
    last_range: (usize, usize),
    /// Measurements of the call ([`LazyStats`]).
    stats: LazyStats,
    on_demand: std::sync::atomic::AtomicUsize,
}

/// One face of [`Lazy`].
#[derive(Clone, Copy)]
struct FaceRec {
    y: f64,
    s: f64,
    s_carried: f64,
    noise_carried: f64,
    carried: bool,
    seeded: bool,
    tracked: bool,
}

/// What the fast path did in one stage.
#[derive(Debug, Clone, Copy, Default)]
pub struct LazyStats {
    /// Cells solved.
    pub solved: usize,
    /// Face evaluations in updates.
    pub evaluated: usize,
    /// Face classes carried in updates.
    pub carried: usize,
    /// Faces whose speed or mixing length was made on demand.
    pub on_demand: usize,
    /// Largest ratio, at a carried face's next evaluation, of its
    /// `|dy| / |dX|` since its last evaluation to the sensitivity its
    /// carrying assumed (the bound holds below `LAZY_FACTOR`).
    pub max_ratio: f64,
    /// Faces whose class at the end differed from the one the search
    /// held.
    pub failed: usize,
}

/// A cell's mixed state, its `ln rho` and its `ln Pgas` residual, or why
/// it could not be made.
type Made<P> = Result<(CellState<P>, f64, f64), String>;

/// The fast path's record over the cells and faces of a [`LabSaved`].
type LazySaved = (Vec<FaceRec>, Vec<f64>, Vec<bool>, Vec<bool>);

/// What [`LabPremix`] keeps for a restore.
pub struct LabSaved<P: MathPolicy> {
    kc_t: usize,
    ln_rho: Vec<f64>,
    xa: Vec<f64>,
    solved_x: Vec<f64>,
    cells: Vec<CellState<P>>,
    conv_f: Vec<bool>,
    vc: Vec<f64>,
    ml: Vec<f64>,
    lazy: Option<LazySaved>,
}

/// The density of a cell at `ln T = ln_t` and composition `xa` with
/// `ln P_gas = target`, from `ln rho = guess`: Newton's method until the
/// residual is within [`SEARCH_TOL`]. Returns the EOS there and the
/// residual.
fn solve_pgas_t_search(
    eos: &FastEos,
    target: f64,
    ln_t: f64,
    xa: &[f64],
    guess: f64,
    zone: usize,
) -> Result<(f64, ZoneEos, f64), String> {
    const MAX_NEWTON: usize = 50;
    let mut x = guess;
    let mut r = eos
        .eval_zone(x, ln_t, xa, zone)
        .map_err(|e| e.to_string())?;
    let mut f = r.res[I_LN_PGAS] - target;
    for _ in 0..MAX_NEWTON {
        if f.abs() <= SEARCH_TOL {
            return Ok((x, r, f.abs()));
        }
        let d = r.d_dlnd[I_LN_PGAS];
        if !(d.is_finite() && d != 0.0) {
            break;
        }
        x -= f / d;
        r = eos
            .eval_zone(x, ln_t, xa, zone)
            .map_err(|e| e.to_string())?;
        f = r.res[I_LN_PGAS] - target;
    }
    // Where the search does not settle, the round-off solve decides.
    solve_pgas_t(eos, target, ln_t, xa, guess, zone)
}

impl<P: MathPolicy> LabPremix<P> {
    /// The cells of `state` with its microphysics `derived`, the faces
    /// classed with the composition term `glc[k]` (empty: zero), alpha
    /// `alpha[k]` (empty: `conv.alpha`) and, under time-dependent
    /// convection, the context `tdc[k]` (empty: none), on the exact path.
    ///
    /// Under time-dependent convection every evaluation of a face during
    /// premixing takes the step's start speed and the try's step, as
    /// MESA's `update_model_` calls `set_mlt_vars` with `mlt_vc_old` and
    /// `s%dt` (`star/private/conv_premix.f90:1340-1347`,
    /// `turb_support.f90:312-335`).
    ///
    /// # Errors
    ///
    /// A failure of time-dependent convection at a face of the start
    /// state.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        state: &State,
        derived: &Derived,
        conv: Convection,
        alpha: Vec<f64>,
        glc: &[f64],
        tdc: Vec<Option<TdcStep>>,
        eos: Arc<FastEos>,
        kap: OracleKap,
    ) -> Result<Self, String> {
        Self::new_with_gradr(
            state,
            derived,
            conv,
            alpha,
            glc,
            tdc,
            Vec::new(),
            eos,
            kap,
        )
    }

    /// As [`Self::new`], applying per-face `gradr_factor` (`ft_rot / fp_rot`,
    /// `turb_info.f90:125-129`) to `grad_rad` at every face evaluation (empty:
    /// `1.0` at every face).
    ///
    /// # Errors
    ///
    /// A failure of time-dependent convection at a face of the start
    /// state.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_gradr(
        state: &State,
        derived: &Derived,
        conv: Convection,
        alpha: Vec<f64>,
        glc: &[f64],
        tdc: Vec<Option<TdcStep>>,
        gradr_face: Vec<f64>,
        eos: Arc<FastEos>,
        kap: OracleKap,
    ) -> Result<Self, String> {
        let nz = state.n_zones();
        let sp = state.x.n_species();
        let data = CellData {
            trial: state,
            derived,
            net: None,
            eps_neu_start: None,
        };
        let xa: Vec<f64> = (0..nz)
            .flat_map(|k| (0..sp).map(move |s| (s, k)))
            .map(|(s, k)| state.x.get(s, k))
            .collect();
        let cells = (0..nz)
            .map(|k| CellState {
                cell: data.plain::<P>(k),
                mu: f64::NAN,
            })
            .collect();
        // MESA's `m`, `M_center` included (`#2225` G18).
        let m = crate::rotation::enclosed_masses(state);
        let r: Vec<f64> = state.ln_r.iter().map(|&l| P::exp(l)).collect();
        let grav = (0..nz).map(|k| G * m[k] / (r[k] * r[k])).collect();
        let mut p = Self {
            nz,
            species: sp,
            dm: state.dm.clone(),
            m,
            r,
            grav,
            ln_t: state.ln_t.clone(),
            start: (0..nz).map(|_| OnceLock::new()).collect(),
            start_error: Mutex::new(None),
            ln_rho0: state.ln_rho.clone(),
            xa0: xa.clone(),
            ln_rho: state.ln_rho.clone(),
            solved_x: vec![f64::NAN; xa.len()],
            xa,
            cells,
            conv_f: vec![false; nz],
            vc: vec![0.0; nz],
            ml: vec![0.0; nz],
            conv,
            alpha,
            tdc,
            gradr_face,
            eos,
            kap,
            max_residual: 0.0,
            lazy: None,
        };
        for k in 1..nz {
            p.face(k, glc.get(k).copied().unwrap_or(0.0));
        }
        p.start_failure()?;
        Ok(p)
    }

    /// Turns on the fast path ([`Lazy`]); call before the search. Under
    /// time-dependent convection it stays off: a face's class there
    /// depends on its start speed and the step, not on the sign of its
    /// distance alone, so the bound does not hold.
    pub fn set_fast(&mut self) {
        if self.tdc.iter().any(Option::is_some) {
            return;
        }
        let (nz, sp) = (self.nz, self.species);
        // Each face's distance at the start state without the composition
        // term, where it convects and that class is the one it starts with.
        let y: Vec<f64> = (0..nz)
            .into_par_iter()
            .with_min_len(64)
            .map(|k| {
                if k == 0 || !self.conv_f[k] {
                    return f64::NAN;
                }
                let (c, _, _, y) = self.face_values(k, 0.0);
                if c {
                    y
                } else {
                    f64::NAN
                }
            })
            .collect();
        let mut x = vec![0.0; 2 * sp * nz];
        for k in 1..nz {
            x[2 * sp * k..2 * sp * (k + 1)]
                .copy_from_slice(&self.xa[(k - 1) * sp..(k + 1) * sp]);
        }
        let faces = y
            .into_iter()
            .map(|y| FaceRec {
                y,
                s: 0.0,
                s_carried: 0.0,
                noise_carried: 0.0,
                carried: false,
                seeded: y.is_finite(),
                tracked: false,
            })
            .collect();
        self.lazy = Some(Lazy {
            s: 0.0,
            noise: 0.0,
            seed_noise_seen: false,
            faces,
            x,
            stale: vec![false; nz],
            rough: vec![false; nz],
            last_range: (usize::MAX, usize::MAX),
            stats: LazyStats::default(),
            on_demand: std::sync::atomic::AtomicUsize::new(0),
        });
    }

    /// Classes face `k` from its two cells with the composition term
    /// `glc`; returns its distance from the class boundary ([`Lazy`]; NaN
    /// where its sign disagrees with the class).
    fn face(&mut self, k: usize, glc: f64) -> f64 {
        let (c, vc, ml, y) = self.face_values(k, glc);
        self.conv_f[k] = c;
        self.vc[k] = vc;
        self.ml[k] = ml;
        y
    }

    /// Face `k` from its two cells with the composition term `glc`: its
    /// class (convective), convective velocity (cm s^-1), mixing length
    /// (cm) and distance as [`Self::face`] returns it.
    fn face_values(&self, k: usize, glc: f64) -> (bool, f64, f64, f64) {
        self.face_of(&self.cells[k - 1], &self.cells[k], k, glc)
    }

    /// [`Self::face_values`] of face `k` with the cells `up` and `own`.
    fn face_of(
        &self,
        up: &CellState<P>,
        own: &CellState<P>,
        k: usize,
        glc: f64,
    ) -> (bool, f64, f64, f64) {
        let conv = match self.alpha.get(k) {
            Some(&alpha) => Convection { alpha, ..self.conv },
            None => self.conv,
        };
        let tdc = self.tdc.get(k).and_then(Option::as_ref);
        let gradr_factor = self.gradr_face.get(k).copied().unwrap_or(1.0);
        let (_, fo, class) = match face_mixing_with(
            &up.cell,
            &own.cell,
            self.dm[k - 1],
            self.dm[k],
            self.m[k],
            conv,
            glc,
            tdc,
            gradr_factor,
            G,
        ) {
            Ok(r) => r,
            Err(e) => {
                // Returned after the search ([`Self::start_failure`]), as
                // MESA stops on it (`conv_premix.f90:1343-1346`).
                self.record_failure(format!(
                    "conv_premix: time-dependent convection at face {k}: {e:?}"
                ));
                return (false, 0.0, 0.0, f64::NAN);
            }
        };
        let c = class == MixClass::Convective;
        let ml = if c { conv.alpha * fo.h_p.val() } else { 0.0 };
        let grad_ad = 0.5 * (up.cell.grad_ad.val() + own.cell.grad_ad.val());
        let y = fo.grad_rad.val() / grad_ad - 1.0;
        let y = if (y > 0.0) == c { y } else { f64::NAN };
        (c, fo.v_c.val(), ml, y)
    }

    /// `ln P_gas` and the mean molecular weight of cell `k` at the start
    /// state.
    fn start_eos(&self, k: usize) -> Result<(f64, f64), String> {
        let sp = self.species;
        self.start[k]
            .get_or_init(|| {
                let r = self
                    .eos
                    .eval_zone(
                        self.ln_rho0[k],
                        self.ln_t[k],
                        &self.xa0[k * sp..(k + 1) * sp],
                        k,
                    )
                    .map_err(|e| format!("premix start EOS, cell {k}: {e}"))?;
                Ok((r.res[I_LN_PGAS], r.res[I_MU]))
            })
            .clone()
    }

    /// The first failure of a start-state evaluation that could not be
    /// returned where it happened.
    ///
    /// # Errors
    ///
    /// That failure.
    pub fn start_failure(&self) -> Result<(), String> {
        match self.start_error.lock() {
            Ok(g) => g.clone().map_or(Ok(()), Err),
            Err(_) => Err("premix: start-state record poisoned".to_owned()),
        }
    }

    /// Cell `k` at mass fractions `xa`: its density at the start gas
    /// pressure (to the search tolerance when `rough`, else to
    /// round-off), then its EOS and opacity there.
    fn mixed_cell(&self, k: usize, xa: &[f64], rough: bool) -> Made<P> {
        let c = |v: f64| Plain::<P>::new(v);
        let target = self.start_eos(k)?.0;
        let solve = if rough {
            solve_pgas_t_search
        } else {
            solve_pgas_t
        };
        let (ln_rho, r, res) =
            solve(&self.eos, target, self.ln_t[k], xa, self.ln_rho[k], k)?;
        let (f, side) = finish_zone(&r, ln_rho, self.ln_t[k], xa);
        let kap = self
            .kap
            .zone(xa, ln_rho, self.ln_t[k], side.lnfree_e, side.eta, k)
            .map_err(|e| e.to_string())?;
        let base = &self.cells[k].cell;
        let cell = Cell {
            ln_rho: c(ln_rho),
            ln_t: base.ln_t,
            ln_p: c(f[0][0]),
            e: c(f[1][0]),
            grad_ad: c(f[3][0]),
            cp: c(f[4][0]),
            chi_rho: c(f[6][0]),
            chi_t: c(f[7][0]),
            kap: c(kap[0]),
            eps: base.eps,
            ln_r: base.ln_r,
            lum: base.lum,
        };
        Ok((
            CellState {
                cell,
                mu: r.res[I_MU],
            },
            ln_rho,
            res,
        ))
    }

    /// Whether cell `k`'s mass fractions are bit for bit those of its last
    /// solve.
    fn solved_as_is(&self, k: usize) -> bool {
        let sp = self.species;
        self.solved_x[k * sp..(k + 1) * sp]
            .iter()
            .zip(&self.xa[k * sp..(k + 1) * sp])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// Solves cells `ks` at their current mass fractions (to the search
    /// tolerance when `rough`).
    fn solve_cells(&mut self, ks: &[usize], rough: bool) -> Result<(), String> {
        let sp = self.species;
        let this = &*self;
        let made: Vec<Made<P>> = ks
            .par_iter()
            .with_min_len(MIN_CELLS_PER_TASK)
            .map(|&k| this.mixed_cell(k, &this.xa[k * sp..(k + 1) * sp], rough))
            .collect();
        for (&k, d) in ks.iter().zip(made) {
            let (cell, ln_rho, res) = d?;
            if res > self.max_residual && !rough {
                self.max_residual = res;
            }
            self.cells[k] = cell;
            self.ln_rho[k] = ln_rho;
            self.solved_x[k * sp..(k + 1) * sp]
                .copy_from_slice(&self.xa[k * sp..(k + 1) * sp]);
        }
        if let Some(lz) = &mut self.lazy {
            for &k in ks {
                lz.stale[k] = false;
                lz.rough[k] = rough;
            }
            lz.stats.solved += ks.len();
        }
        Ok(())
    }

    /// `|dX|` of face `k` since its last evaluation ([`Lazy`]).
    fn dx(&self, lz: &Lazy, k: usize) -> f64 {
        let sp = self.species;
        lz.x[2 * sp * k..2 * sp * (k + 1)]
            .iter()
            .zip(&self.xa[(k - 1) * sp..(k + 1) * sp])
            .map(|(a, b)| (a - b).abs())
            .sum()
    }

    /// The sensitivity under which interior face `k` may keep its class,
    /// if it may ([`Lazy`]).
    fn may_carry(&self, k: usize) -> Option<(f64, f64)> {
        let lz = self.lazy.as_ref()?;
        let s = if lz.faces[k].s > 0.0 {
            let (lo, hi) =
                (k.saturating_sub(1).max(1), (k + 1).min(self.nz - 1));
            lz.faces[lo..=hi].iter().map(|f| f.s).fold(0.0, f64::max)
        } else {
            lz.s
        };
        let y = lz.faces[k].y;
        if lz.faces[k].seeded && !lz.seed_noise_seen {
            return None;
        }
        (s > 0.0
            && y.is_finite()
            && LAZY_FACTOR * (s * self.dx(lz, k) + lz.noise + search_noise(y))
                < y.abs())
        .then_some((s, lz.noise))
    }

    /// Evaluates face `k` (its two cells solved) on the fast path and
    /// learns the sensitivity there.
    fn lazy_face(&mut self, k: usize) {
        let y = self.face(k, 0.0);
        let sp = self.species;
        let Some(lz) = &self.lazy else { return };
        let dx = self.dx(lz, k);
        let Some(lz) = &mut self.lazy else { return };
        let f = &mut lz.faces[k];
        if f.y.is_finite() && y.is_finite() {
            let dy = (y - f.y).abs();
            let floor = search_noise(f.y);
            if f.carried {
                let expected = f.s_carried * dx + f.noise_carried + floor;
                lz.stats.max_ratio = lz.stats.max_ratio.max(dy / expected);
            }
            if dx <= DX_ROUND_OFF {
                lz.noise = lz.noise.max(dy);
                lz.seed_noise_seen |= f.seeded;
            } else {
                let slope = (dy - lz.noise - floor).max(0.0) / dx;
                lz.s = lz.s.max(slope);
                f.s = f.s.max(slope);
            }
        }
        f.carried = false;
        f.seeded = false;
        f.y = y;
        lz.x[2 * sp * k..2 * sp * (k + 1)]
            .copy_from_slice(&self.xa[(k - 1) * sp..(k + 1) * sp]);
    }

    /// The update of cells `kc_t..=kc_b` on the fast path.
    fn lazy_update(&mut self, kc_t: usize, kc_b: usize) -> Result<(), String> {
        let n = kc_b - kc_t;
        // The update that ends an advance covers the range of the one
        // before it and the absorbed cell; its new edge face is evaluated.
        // The far edge face keeps its class under the bound like any
        // other, and its speed, when read, is made on demand
        // ([`Self::vc_now`]).
        let mut new_edge = None;
        if let Some(lz) = &mut self.lazy {
            let (t0, b0) = lz.last_range;
            if kc_t + 1 == t0 && kc_b == b0 {
                new_edge = Some(kc_t + 1);
            } else if kc_t == t0 && kc_b == b0 + 1 {
                new_edge = Some(kc_b);
            }
            lz.last_range = (kc_t, kc_b);
        }
        let stale: Vec<usize> =
            (kc_t..=kc_b).filter(|&k| !self.solved_as_is(k)).collect();
        let mut carry: Vec<Option<(f64, f64)>> = (kc_t + 1..=kc_b)
            .map(|k| {
                if new_edge == Some(k) {
                    None
                } else {
                    self.may_carry(k)
                }
            })
            .collect();
        if let Some(lz) = &mut self.lazy {
            for &k in &stale {
                lz.stale[k] = true;
            }
            for f in &mut lz.faces[kc_t + 1..=kc_b] {
                f.tracked = true;
            }
            lz.faces[kc_t].tracked = false;
            if kc_b + 1 < self.nz {
                lz.faces[kc_b + 1].tracked = false;
            }
        }
        let mut done = vec![false; n];
        loop {
            // The cells of the faces to evaluate that are not solved.
            let ks: Vec<usize> = (kc_t..=kc_b)
                .filter(|&k| {
                    let eval = |kf: usize| {
                        kf > kc_t
                            && kf <= kc_b
                            && carry[kf - kc_t - 1].is_none()
                    };
                    (eval(k) || eval(k + 1))
                        && self.lazy.as_ref().is_some_and(|lz| lz.stale[k])
                })
                .collect();
            self.solve_cells(&ks, true)?;
            for k in kc_t + 1..=kc_b {
                if carry[k - kc_t - 1].is_none() && !done[k - kc_t - 1] {
                    self.lazy_face(k);
                    done[k - kc_t - 1] = true;
                }
            }
            // The neighbours of an interior face that stopped convecting
            // become zone edges if the zone splits.
            let mut more = false;
            for k in kc_t + 1..=kc_b {
                if done[k - kc_t - 1] && !self.conv_f[k] {
                    for kn in [k - 1, k + 1] {
                        if kn > kc_t
                            && kn <= kc_b
                            && carry[kn - kc_t - 1].is_some()
                        {
                            carry[kn - kc_t - 1] = None;
                            more = true;
                        }
                    }
                }
            }
            if !more {
                break;
            }
        }
        if let Some(lz) = &mut self.lazy {
            for (i, c) in carry.iter().enumerate() {
                if let Some((s, noise)) = *c {
                    let f = &mut lz.faces[kc_t + 1 + i];
                    f.carried = true;
                    f.s_carried = s;
                    f.noise_carried = noise;
                    lz.stats.carried += 1;
                } else {
                    lz.stats.evaluated += 1;
                }
            }
        }
        Ok(())
    }

    /// Ends the fast path's search: solves every cell it changed to
    /// round-off and classes again every face it classed. Returns what it
    /// did, with [`LazyStats::failed`] the faces whose class then differs
    /// (`None` on the exact path).
    ///
    /// # Errors
    ///
    /// On a failure of the microphysics.
    pub fn finish_fast(&mut self) -> Result<Option<LazyStats>, String> {
        let Some(lz) = &self.lazy else {
            return Ok(None);
        };
        let ks: Vec<usize> = (0..self.nz)
            .filter(|&k| lz.stale[k] || lz.rough[k])
            .collect();
        let faces: Vec<usize> =
            (1..self.nz).filter(|&k| lz.faces[k].tracked).collect();
        self.solve_cells(&ks, false)?;
        let failed = faces
            .par_iter()
            .with_min_len(64)
            .filter(|&&k| self.face_values(k, 0.0).0 != self.conv_f[k])
            .count();
        let Some(lz) = &mut self.lazy else {
            return Ok(None);
        };
        lz.stats.failed = failed;
        lz.stats.on_demand =
            lz.on_demand.load(std::sync::atomic::Ordering::Relaxed);
        Ok(Some(lz.stats))
    }

    /// Cell `k` as an update would leave it now: solved where its mass
    /// fractions changed since its last solve on the fast path.
    fn cell_now(&self, k: usize) -> Cow<'_, CellState<P>> {
        let sp = self.species;
        match &self.lazy {
            Some(lz) if lz.stale[k] => {
                match self.mixed_cell(k, &self.xa[k * sp..(k + 1) * sp], true) {
                    Ok((c, _, _)) => Cow::Owned(c),
                    Err(e) => {
                        self.record_failure(e);
                        Cow::Borrowed(&self.cells[k])
                    }
                }
            }
            _ => Cow::Borrowed(&self.cells[k]),
        }
    }

    /// Keeps the first failure met where it cannot be returned.
    fn record_failure(&self, e: String) {
        if let Ok(mut g) = self.start_error.lock() {
            g.get_or_insert(e);
        }
    }

    /// Convective velocity (cm s^-1) of face `k` as an evaluation would
    /// give it now (made on demand where its class is carried or a cell
    /// is stale on the fast path).
    fn vc_now(&self, k: usize) -> f64 {
        let fresh = self.lazy.as_ref().is_none_or(|lz| {
            !(lz.faces[k].carried || lz.stale[k - 1] || lz.stale[k])
        });
        if fresh {
            return self.vc[k];
        }
        if let Some(lz) = &self.lazy {
            lz.on_demand
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let (up, own) = (self.cell_now(k - 1), self.cell_now(k));
        self.face_of(&up, &own, k, 0.0).1
    }

    /// Current density of each cell.
    #[must_use]
    pub fn ln_rho(&self) -> &[f64] {
        &self.ln_rho
    }

    /// Current specific internal energy of each cell (erg g^-1).
    #[must_use]
    pub fn energy(&self) -> Vec<f64> {
        self.cells.iter().map(|c| c.cell.e.val()).collect()
    }

    /// Whether face `k` is convective now.
    #[must_use]
    pub fn face_convective(&self, k: usize) -> bool {
        self.conv_f[k]
    }
}

impl<P: MathPolicy> PremixCells for LabPremix<P> {
    type Saved = LabSaved<P>;

    fn nz(&self) -> usize {
        self.nz
    }
    fn species(&self) -> usize {
        self.species
    }
    fn dm(&self) -> &[f64] {
        &self.dm
    }
    fn r(&self, k: usize) -> f64 {
        self.r[k]
    }
    fn grav(&self, k: usize) -> f64 {
        self.grav[k]
    }
    // The molecular weight and mixing length set only the boundaries'
    // penetration speeds, which set only their clocks, and the clocks
    // decide nothing while `conv_premix_time_factor` is not ported (its
    // limit is refused at intake): on the fast path they are the values of
    // the cell's last solve and the face's last evaluation. With that
    // limit ported they would need [`Self::cell_now`] and
    // [`Self::vc_now`].
    fn mu(&self, k: usize) -> f64 {
        let mu = self.cells[k].mu;
        if !mu.is_nan() {
            return mu;
        }
        match self.start_eos(k) {
            Ok((_, mu)) => mu,
            Err(e) => {
                self.record_failure(e);
                f64::NAN
            }
        }
    }
    fn convective(&self, k: usize) -> bool {
        self.conv_f[k]
    }
    fn vc(&self, k: usize) -> f64 {
        self.vc_now(k)
    }
    fn mixing_length(&self, k: usize) -> f64 {
        self.ml[k]
    }
    fn xa(&self) -> &[f64] {
        &self.xa
    }
    fn xa_mut(&mut self) -> &mut [f64] {
        &mut self.xa
    }

    fn update(&mut self, kc_t: usize, kc_b: usize) -> Result<(), String> {
        if self.lazy.is_some() {
            return self.lazy_update(kc_t, kc_b);
        }
        let ks: Vec<usize> =
            (kc_t..=kc_b).filter(|&k| !self.solved_as_is(k)).collect();
        self.solve_cells(&ks, false)?;
        for k in kc_t + 1..=kc_b {
            self.face(k, 0.0);
        }
        Ok(())
    }

    fn save(&self, kc_t: usize, kc_b: usize) -> LabSaved<P> {
        let sp = self.species;
        LabSaved {
            kc_t,
            ln_rho: self.ln_rho[kc_t..=kc_b].to_vec(),
            xa: self.xa[kc_t * sp..(kc_b + 1) * sp].to_vec(),
            solved_x: self.solved_x[kc_t * sp..(kc_b + 1) * sp].to_vec(),
            cells: self.cells[kc_t..=kc_b].to_vec(),
            conv_f: self.conv_f[kc_t + 1..=kc_b].to_vec(),
            vc: self.vc[kc_t + 1..=kc_b].to_vec(),
            ml: self.ml[kc_t + 1..=kc_b].to_vec(),
            lazy: self.lazy.as_ref().map(|lz| {
                (
                    lz.faces[kc_t + 1..=kc_b].to_vec(),
                    lz.x[2 * sp * (kc_t + 1)..2 * sp * (kc_b + 1)].to_vec(),
                    lz.stale[kc_t..=kc_b].to_vec(),
                    lz.rough[kc_t..=kc_b].to_vec(),
                )
            }),
        }
    }

    fn restore(&mut self, s: &LabSaved<P>) {
        let sp = self.species;
        let (lo, n) = (s.kc_t, s.ln_rho.len());
        self.ln_rho[lo..lo + n].copy_from_slice(&s.ln_rho);
        self.xa[lo * sp..(lo + n) * sp].copy_from_slice(&s.xa);
        self.solved_x[lo * sp..(lo + n) * sp].copy_from_slice(&s.solved_x);
        self.cells[lo..lo + n].clone_from_slice(&s.cells);
        self.conv_f[lo + 1..lo + n].copy_from_slice(&s.conv_f);
        self.vc[lo + 1..lo + n].copy_from_slice(&s.vc);
        self.ml[lo + 1..lo + n].copy_from_slice(&s.ml);
        if let (Some(lz), Some((faces, x, stale, rough))) =
            (&mut self.lazy, &s.lazy)
        {
            lz.faces[lo + 1..lo + n].copy_from_slice(faces);
            lz.x[2 * sp * (lo + 1)..2 * sp * (lo + n)].copy_from_slice(x);
            lz.stale[lo..lo + n].copy_from_slice(stale);
            lz.rough[lo..lo + n].copy_from_slice(rough);
        }
    }
}

/// Convective premixing as a stage of each try
/// ([`crate::mixing::ConvectiveMixing::premix`], `#2225`): the settings
/// and the microphysics its cells take.
#[derive(Debug, Clone)]
pub struct PremixStage {
    /// The settings.
    pub settings: crate::premix::PremixSettings,
    /// The EOS of the mixed cells (`None`: it could not be built, and the
    /// try is refused).
    pub eos: Option<Arc<FastEos>>,
    /// The opacity of the mixed cells (the run's own).
    pub kap: OracleKap,
    /// Why premixing cannot run in this configuration, if it cannot; the
    /// try is refused with it.
    pub refused: Option<String>,
}

/// What one premixing stage did: the search's report, what its fast path
/// did, whether it was repeated on the exact path, and its wall time (s).
#[derive(Debug, Clone)]
pub struct PremixOutcome {
    /// The report of the search whose result was kept.
    pub report: crate::premix::PremixReport,
    /// What the fast path did.
    pub fast: LazyStats,
    /// Whether the stage was repeated on the exact path.
    pub repeated: bool,
    /// Wall time (s).
    pub wall: f64,
}

impl PremixStage {
    /// Premixes the trial `state` (microphysics `derived`) over the step
    /// `dt` (s) with convection `conv`, per-face alpha `alpha` (empty:
    /// `conv.alpha`) and the faces first classed with the composition term
    /// `glc` (empty: zero): writes the mixed cells' mass fractions and
    /// density into `state` and returns MESA's `eps_pre_mix` per cell
    /// (erg g^-1 s^-1; empty when no cell was absorbed).
    ///
    /// Under time-dependent convection `tdc` holds each face's context
    /// over the try (empty: none; [`LabPremix::new`]).
    ///
    /// The search takes the fast path (unless [`PremixSettings::lazy`] is
    /// off, or time-dependent convection keeps it off); when a class at
    /// its end differs from the one it held, the stage is repeated from
    /// its start on the exact path.
    ///
    /// # Errors
    ///
    /// When it is refused, or the microphysics or MESA's checks of the
    /// zone table fail.
    #[allow(clippy::too_many_arguments)]
    pub fn run<P: MathPolicy>(
        &self,
        state: &mut State,
        derived: &Derived,
        conv: Convection,
        alpha: Vec<f64>,
        glc: &[f64],
        tdc: &[Option<TdcStep>],
        gradr_face: &[f64],
        dt: f64,
    ) -> Result<(Vec<f64>, PremixOutcome), String> {
        if let Some(why) = &self.refused {
            return Err(format!("conv_premix refused: {why}"));
        }
        let eos = self.eos.clone().ok_or_else(|| {
            "conv_premix: its EOS could not be built".to_owned()
        })?;
        let t0 = std::time::Instant::now();
        let make = |alpha: Vec<f64>| {
            LabPremix::<P>::new_with_gradr(
                state,
                derived,
                conv,
                alpha,
                glc,
                tdc.to_vec(),
                gradr_face.to_vec(),
                eos.clone(),
                self.kap.clone(),
            )
        };
        let mut cells = make(alpha.clone())?;
        let e0 = cells.energy();
        // Disable the lazy fast path while rotational `gradr_face` factors
        // are active until its sensitivity bound is calibrated with rotation.
        if self.settings.lazy && gradr_face.is_empty() {
            cells.set_fast();
        }
        let mut report = crate::premix::conv_premix(&mut cells)?;
        cells.start_failure()?;
        let fast = cells.finish_fast()?.unwrap_or_default();
        let repeated = fast.failed > 0;
        if repeated {
            cells = make(alpha)?;
            report = crate::premix::conv_premix(&mut cells)?;
            cells.start_failure()?;
        }
        let mut eps = Vec::new();
        if report.absorbed > 0 {
            let nz = state.n_zones();
            let sp = state.x.n_species();
            for k in 0..nz {
                state.ln_rho[k] = cells.ln_rho[k];
                for s in 0..sp {
                    state.x.set(s, k, cells.xa[k * sp + s]);
                }
            }
            let e1 = cells.energy();
            eps = e0.iter().zip(&e1).map(|(a, b)| (a - b) / dt).collect();
        }
        Ok((
            eps,
            PremixOutcome {
                report,
                fast,
                repeated,
                wall: t0.elapsed().as_secs_f64(),
            },
        ))
    }
}
