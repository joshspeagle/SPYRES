// SPDX-License-Identifier: GPL-3.0-or-later
//! Prototype `P-TIME` (`#2226`): error-controlled time steps of first and
//! second order on the toy star.
//!
//! Arms (the experiment registration holds the authoritative text):
//!
//! - `be-ec`: backward Euler with the toy's Lie splitting, steps set by a
//!   Milne local-error estimate instead of the MESA-style change limits;
//! - `be-ec-pred`: the same with a linear predictor as Newton's start;
//! - `trbdf2`: TR-BDF2 for the structure, Strang splitting of burning and
//!   mixing with second-order (SDIRK2) sub-integrators along the predicted
//!   structure path, composition interpolated in time inside the stages;
//! - `trbdf2-pred`: the same with predicted Newton starts.
//!
//! **Local-error estimates.** Both use the last two accepted steps, carried
//! across remeshes ([`crate::mesh::SplitMerge`]'s `remap_vector`), only
//! through their difference `d = x_n - x_{n-1}` (step `h1`), which is
//! added to the current start `x_n` so that the remap of the state and of
//! the predictor vectors never mix. Backward Euler: with
//! `P1 = x_n + (dt / h1) d`, `LTE = dt / (dt + h1) |x_{n+1} - P1|`.
//! TR-BDF2 (`gamma = 2 - sqrt 2`, error constant `C = (-3 gamma^2 + 4 gamma
//! - 2) / (12 (2 - gamma))`): with `q` the quadratic through
//! `x_n - d`, `x_n`, `x_gamma` at `-h1, 0, gamma dt`,
//! `LTE = 6 |C| dt / ((dt + h1)(1 - gamma)) |x_{n+1} - q(dt)|`. The norm
//! is the toy's `varcontrol` norm (mean weighted absolute value, weight 1
//! on the logarithms and `1 / max(|L|, 1e-3 max|L|)` on `L`). Without two
//! past steps, backward Euler reports zero (the step grows by at most the
//! rails' factor 2) and TR-BDF2 reports the first-order distance
//! `|x_{n+1} - (x_n + (x_gamma - x_n) / gamma)|`.

use std::cell::RefCell;

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{Assessment, ErrorSource, EstimatorTerm};
use spyres_next_engine::burn::{BurnCoupling, BurnRegime};
use spyres_next_engine::dial::SpeedPreset;
use spyres_next_engine::error::{EngineError, MicroError, SolveError};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::newton::ModularNewton;
use spyres_next_engine::noop::{AlwaysRefresh, NoEvents, NoLimits};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::split::{SplitOp, SplitStage, Splitting};
use spyres_next_engine::state::{Derived, Layout, State, StructVar, VarClass};
use spyres_next_engine::time::{
    Controller, Integrator, PastStep, Rails, StageCoefficients, StepDecision,
};
use spyres_next_engine::{
    Component, Components, Engine, EngineSettings, Recipe, StepOutcome,
};
use spyres_next_num::{CostCounters, MathPolicy, WorkEvent};

use crate::atm::ZeroNeutrino;
use crate::burn::SplitBurn;
use crate::consts::{FOUR_PI, YEAR};
use crate::dense::{lu_factor, lu_solve};
use crate::eos::ToyEos;
use crate::error::ToyError;
use crate::linear::BlockThomas;
use crate::mesh::SplitMerge;
use crate::mixing::{thomas, ConvectiveMixing};
use crate::mlt::Convection;
use crate::network::{burn_zone, molar, rhs_and_jacobian, T_MAX};
use crate::opacity::ToyOpacity;
use crate::physics::ToyStructure;
use crate::profile::FaceProfile;
use crate::recipe::{ToyConfig, ToyNewton};
use crate::run::{HistoryRow, XC_TAMS};
use crate::species::{nuclides, A, H1, HE4, N_SPECIES};
use crate::time::{
    BeVarcontrol, LieSplitting, MesaController, RemainingError, TrustRegion,
};

/// `gamma = 2 - sqrt 2` of TR-BDF2.
pub const GAMMA_TRBDF2: f64 = 2.0 - std::f64::consts::SQRT_2;
/// `gamma = 1 - 1 / sqrt 2` of the two-stage L-stable SDIRK2.
pub const GAMMA_SDIRK2: f64 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
/// Floor of the luminosity weight, as a fraction of the largest `|L|`.
const L_FLOOR: f64 = 1e-3;

/// The structure integrator of an arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Backward Euler.
    Be,
    /// TR-BDF2.
    TrBdf2,
}

/// What the estimate needs from the try's prediction.
#[derive(Debug, Clone)]
struct Stash {
    dt: f64,
    h1: f64,
    d: Vec<f64>,
}

/// Error-controlled integrator (see the module documentation).
#[derive(Debug, Clone)]
pub struct Stepper {
    /// Structure integrator.
    pub method: Method,
    /// Whether Newton starts from predicted values.
    pub newton_predict: bool,
    stash: RefCell<Option<Stash>>,
}

impl Stepper {
    /// A stepper of `method`, with predicted Newton starts when
    /// `newton_predict`.
    #[must_use]
    pub const fn new(method: Method, newton_predict: bool) -> Self {
        Self {
            method,
            newton_predict,
            stash: RefCell::new(None),
        }
    }
}

impl Component for Stepper {
    fn name(&self) -> &'static str {
        match (self.method, self.newton_predict) {
            (Method::Be, false) => "be-error-controlled",
            (Method::Be, true) => "be-error-controlled-predicted",
            (Method::TrBdf2, false) => "trbdf2-error-controlled",
            (Method::TrBdf2, true) => "trbdf2-error-controlled-predicted",
        }
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Time]
    }
}

/// Mean weighted absolute value over the unknowns with nonzero weight.
fn l1(v: impl Iterator<Item = f64>, w: &[f64]) -> f64 {
    let n = w.iter().filter(|x| **x != 0.0).count().max(1);
    let s: f64 = v.zip(w).map(|(a, b)| (a * b).abs()).sum();
    #[allow(clippy::cast_precision_loss)]
    let n = n as f64;
    s / n
}

impl Integrator for Stepper {
    fn n_stages(&self) -> usize {
        match self.method {
            Method::Be => 1,
            Method::TrBdf2 => 2,
        }
    }

    fn stage(&self, i: usize) -> StageCoefficients {
        let g = GAMMA_TRBDF2;
        match (self.method, i) {
            (Method::Be, _) => StageCoefficients::backward_euler(),
            (Method::TrBdf2, 0) => StageCoefficients {
                end: g,
                alpha: g,
                beta: [1.0, 0.0, 0.0, 0.0],
                n_history: 1,
                theta: 0.5,
            },
            (Method::TrBdf2, _) => {
                let den = g * (2.0 - g);
                StageCoefficients {
                    end: 1.0,
                    alpha: (1.0 - g) / (2.0 - g),
                    beta: [-(1.0 - g) * (1.0 - g) / den, 1.0 / den, 0.0, 0.0],
                    n_history: 2,
                    theta: 0.0,
                }
            }
        }
    }

    fn order(&self) -> u32 {
        match self.method {
            Method::Be => 1,
            Method::TrBdf2 => 2,
        }
    }

    fn weights(&self, layout: &Layout, x: &[f64], w: &mut [f64]) {
        let nb = layout.block_size();
        let lum = layout.offset(VarClass::Structure(StructVar::Lum));
        let nv = layout.n_vars();
        let l_max = lum.map_or(0.0, |o| {
            x.iter()
                .skip(o)
                .step_by(nb)
                .fold(0.0_f64, |a, v| a.max(v.abs()))
        });
        for (r, wi) in w.iter_mut().enumerate() {
            let i = r % nb;
            *wi = if i >= nv {
                0.0
            } else if Some(i) == lum {
                1.0 / x[r].abs().max(L_FLOOR * l_max).max(f64::MIN_POSITIVE)
            } else {
                1.0
            };
        }
    }

    fn estimate(
        &self,
        history: &[Vec<f64>],
        weights: &[f64],
        dt: f64,
    ) -> EstimatorTerm {
        let stash = self.stash.borrow_mut().take();
        let stash = stash.filter(|s| {
            s.dt.to_bits() == dt.to_bits() && s.d.len() == history[0].len()
        });
        let x0 = &history[0];
        let x1 = &history[history.len() - 1];
        let value = match (self.method, stash) {
            (Method::Be, None) => 0.0,
            (Method::Be, Some(s)) => {
                let r = dt / s.h1;
                let f = dt / (dt + s.h1);
                f * l1(
                    x1.iter()
                        .zip(x0)
                        .zip(&s.d)
                        .map(|((b, a), d)| b - (a + r * d)),
                    weights,
                )
            }
            (Method::TrBdf2, None) => {
                let xg = &history[1];
                l1(
                    x1.iter()
                        .zip(x0)
                        .zip(xg)
                        .map(|((b, a), g)| b - (a + (g - a) / GAMMA_TRBDF2)),
                    weights,
                )
            }
            (Method::TrBdf2, Some(s)) => {
                let (g, h) = (GAMMA_TRBDF2, s.h1);
                let l0 = dt * dt * (1.0 - g) / (h * (h + g * dt));
                let lc = -(dt + h) * (1.0 - g) / (h * g);
                let l2 = (dt + h) / (g * (g * dt + h));
                let xg = &history[1];
                let c = (-3.0 * g * g + 4.0 * g - 2.0) / (12.0 * (2.0 - g));
                let f = 6.0 * c.abs() * dt / ((dt + h) * (1.0 - g));
                f * l1(
                    (0..x1.len()).map(|i| {
                        let q = l0 * (x0[i] - s.d[i]) + lc * x0[i] + l2 * xg[i];
                        x1[i] - q
                    }),
                    weights,
                )
            }
        };
        EstimatorTerm {
            source: ErrorSource::Time,
            value,
        }
    }

    fn predictor_depth(&self) -> usize {
        2
    }

    fn predict(&self, past: &[PastStep], dt: f64, x: &mut [f64]) {
        if past.len() < 2 || past[0].x.len() != x.len() {
            *self.stash.borrow_mut() = None;
            return;
        }
        let d: Vec<f64> = past[0]
            .x
            .iter()
            .zip(&past[1].x)
            .map(|(a, b)| a - b)
            .collect();
        let h1 = past[0].dt;
        let r = dt / h1;
        for (xi, di) in x.iter_mut().zip(&d) {
            *xi += r * di;
        }
        *self.stash.borrow_mut() = Some(Stash { dt, h1, d });
    }

    fn newton_guess(&self) -> bool {
        false
    }

    fn stage_guess(
        &self,
        stage: usize,
        history: &[Vec<f64>],
        predicted: Option<&[f64]>,
        _dt: f64,
        x: &mut [f64],
    ) {
        if !self.newton_predict {
            return;
        }
        let x0 = &history[0];
        match (self.method, stage) {
            (_, 0) => {
                if let Some(p) = predicted {
                    let c = self.stage(0).end;
                    for i in 0..x.len() {
                        x[i] = x0[i] + c * (p[i] - x0[i]);
                    }
                }
            }
            (Method::TrBdf2, _) => {
                let xg = &history[1];
                for i in 0..x.len() {
                    x[i] = x0[i] + (xg[i] - x0[i]) / GAMMA_TRBDF2;
                }
            }
            (Method::Be, _) => {}
        }
    }

    fn stage_composition(&self) -> bool {
        self.method == Method::TrBdf2
    }
}

/// Error-per-step controller: accepts a try whose ratio is at most
/// `reject_above` and proposes `dt * clamp(safety * ratio^(-1/(q+1)))`
/// with `q` the integrator's order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorControl {
    /// Largest accepted ratio.
    pub reject_above: f64,
    /// Safety factor.
    pub safety: f64,
    /// Largest step multiplier.
    pub max_factor: f64,
    /// Smallest step multiplier.
    pub min_factor: f64,
    /// Diagnostic: a fixed step (s) that every try proposes and accepts
    /// (order measurements), instead of error control.
    pub fixed_dt: Option<f64>,
}

impl Default for ErrorControl {
    fn default() -> Self {
        Self {
            reject_above: 1.0,
            safety: 0.9,
            max_factor: 2.0,
            min_factor: 0.2,
            fixed_dt: std::env::var("PTIME_FIXED_DT_YR")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .map(|y| y * YEAR),
        }
    }
}

impl Component for ErrorControl {
    fn name(&self) -> &'static str {
        "error-per-step-controller"
    }
}

impl Controller for ErrorControl {
    fn decide(
        &mut self,
        dt: f64,
        a: &Assessment,
        order: u32,
        _rails: &Rails,
    ) -> StepDecision {
        if let Some(h) = self.fixed_dt {
            // Probe: PTIME_FIXED_RAMP grows the step by 2x per step from
            // the start model's step up to h (start-up transient test).
            if std::env::var_os("PTIME_FIXED_RAMP").is_some() {
                return StepDecision::Accept {
                    next_dt: h.min(2.0 * dt),
                };
            }
            return StepDecision::Accept { next_dt: h };
        }
        let e = 1.0 / f64::from(order + 1);
        let factor = if a.ratio > 0.0 {
            self.safety * a.ratio.powf(-e)
        } else {
            self.max_factor
        };
        if a.ratio.is_nan() || a.ratio > self.reject_above {
            let f = if a.ratio.is_finite() {
                factor.clamp(self.min_factor, 0.9)
            } else {
                self.min_factor
            };
            StepDecision::Reject { retry_dt: dt * f }
        } else {
            StepDecision::Accept {
                next_dt: dt
                    * factor.min(self.max_factor)
                    * crate::time::dt_jitter(),
            }
        }
    }

    fn on_failure(
        &mut self,
        dt: f64,
        _failure: &SolveError,
        _rails: &Rails,
    ) -> f64 {
        dt * 0.5
    }
}

/// Counters of the second-order composition step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompositionStats {
    /// Zone burns that fell back to backward Euler (negative SDIRK2
    /// result or no convergence).
    pub burn_fallbacks: u64,
    /// Mixing steps that fell back to backward Euler.
    pub mix_fallbacks: u64,
    /// Tiny negative mass fractions set to zero.
    pub clips: u64,
}

/// Second-order composition step (`#2226`): Strang splitting
/// `burn(dt/2) mix(dt) burn(dt/2)`, all before the structure solve. Each
/// burn is SDIRK2 per zone along the path linear in `ln rho`, `ln T` from
/// the start state to the predicted end state (the start state when there
/// is no prediction); mixing is SDIRK2 diffusion with the coefficients of
/// the state at the middle of that path after the first half-burn.
#[derive(Debug, Clone)]
pub struct Strang2 {
    /// Convection settings (for the mixing coefficients).
    pub conv: Convection,
    /// Counters.
    pub stats: CompositionStats,
    /// Mix by backward Euler (monotone) instead of SDIRK2.
    pub mix_be: bool,
    /// Probe (#2226): the sub-cell core edge carried between steps.
    pub edge: crate::edge::EdgeTracker,
    /// Probe (#2226): counters of the coupled burn-and-mix solve.
    pub couple: crate::couple::CoupleStats,
    /// Coupled mode set by the arm (overrides `PTIME_COUPLE`).
    pub couple_mode: Option<crate::couple::CoupleMode>,
    /// What the composition step reports as its `Burn` estimate.
    pub report: CompReport,
    /// Recompute the mixing coefficients from the mid-step composition
    /// (two passes per step; also `PTIME_COUPLE_COEF=iter`).
    pub two_pass: bool,
    /// Accepted composition states for the local-error estimate.
    snaps: Vec<CompSnap>,
    last_estimate: f64,
    regimes: Vec<BurnRegime>,
}

thread_local! {
    /// Probe (`#2226`): seconds in the first and second coupled pass and
    /// in the error estimate, Newton iterations of each pass, and calls.
    pub static PROF: std::cell::RefCell<[f64; 6]> = const { std::cell::RefCell::new([0.0; 6]) };
}

impl Strang2 {
    /// A second-order composition step.
    #[must_use]
    pub const fn new(conv: Convection) -> Self {
        Self {
            conv,
            stats: CompositionStats {
                burn_fallbacks: 0,
                mix_fallbacks: 0,
                clips: 0,
            },
            mix_be: false,
            edge: crate::edge::EdgeTracker::new(),
            couple: crate::couple::CoupleStats {
                fallbacks: 0,
                iterations: 0,
                clips: 0,
            },
            couple_mode: None,
            report: CompReport::None,
            two_pass: false,
            snaps: Vec::new(),
            last_estimate: 0.0,
            regimes: Vec::new(),
        }
    }
}

impl Component for Strang2 {
    fn name(&self) -> &'static str {
        "toy-strang2-composition"
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        &[ErrorSource::Burn]
    }
}

impl<P: MathPolicy> RowContributor<P> for Strang2 {
    type Scratch = ();
}

/// Solves `Y = b + h f(Y)` at fixed `ln rho`, `ln T` by Newton from
/// `guess`, without positivity safeguards; `None` when it does not
/// converge in 30 iterations.
fn implicit_zone<P: MathPolicy>(
    lr: f64,
    lt: f64,
    b: &[f64; N_SPECIES],
    h: f64,
    guess: &[f64; N_SPECIES],
) -> Option<([f64; N_SPECIES], u32)> {
    const N: usize = N_SPECIES;
    let mut y = *guess;
    let mut piv = [0usize; N];
    for it in 1..=30 {
        let (f, jac) = rhs_and_jacobian::<P>(lr, lt, &y);
        let mut m = [0.0; N * N];
        let mut g = [0.0; N];
        for i in 0..N {
            g[i] = -(y[i] - b[i] - h * f[i]);
            for j in 0..N {
                m[j * N + i] = -h * jac[j * N + i];
            }
            m[i * N + i] += 1.0;
        }
        lu_factor(&mut m, N, &mut piv).ok()?;
        lu_solve(&m, N, &piv, &mut g);
        let mut change: f64 = 0.0;
        for i in 0..N {
            y[i] += g[i];
            change = change.max((A[i] * g[i]).abs());
        }
        if !change.is_finite() {
            return None;
        }
        if change <= 1e-13 {
            return Some((y, it));
        }
    }
    None
}

/// SDIRK2 burn of one zone over `h` (s) along the path from
/// (`lr0`, `lt0`) to (`lr1`, `lt1`); falls back to backward Euler at the
/// path end when SDIRK2 fails or leaves a mass fraction below `-1e-12`.
/// Returns the molar abundances, whether it fell back, and the clips.
#[allow(clippy::too_many_arguments)]
fn sdirk2_zone<P: MathPolicy>(
    lr0: f64,
    lt0: f64,
    lr1: f64,
    lt1: f64,
    y0: &[f64; N_SPECIES],
    h: f64,
    zone: usize,
) -> Result<([f64; N_SPECIES], bool, u64), MicroError> {
    let g = GAMMA_SDIRK2;
    let attempt = || -> Option<[f64; N_SPECIES]> {
        let (lra, lta) = (lr0 + g * (lr1 - lr0), lt0 + g * (lt1 - lt0));
        let (y1, _) = implicit_zone::<P>(lra, lta, y0, g * h, y0)?;
        let c = (1.0 - g) / g;
        let mut b = [0.0; N_SPECIES];
        for i in 0..N_SPECIES {
            b[i] = y0[i] + c * (y1[i] - y0[i]);
        }
        let (y2, _) = implicit_zone::<P>(lr1, lt1, &b, g * h, &y1)?;
        Some(y2)
    };
    if let Some(mut y) = attempt() {
        if y.iter().zip(A).all(|(v, a)| v * a >= -1e-12) {
            let mut clips = 0;
            for v in &mut y {
                if *v < 0.0 {
                    *v = 0.0;
                    clips += 1;
                }
            }
            return Ok((y, false, clips));
        }
    }
    let r = burn_zone::<P>(lr1, lt1, y0, h, zone)?;
    Ok((r.y, true, 0))
}

impl Strang2 {
    /// Burns every zone of `state` over `h` (s), along the path segment
    /// from fraction `f0` to `f1` of the step of the path `(lr, lt)`
    /// (start, end).
    #[allow(clippy::too_many_arguments)]
    fn burn_half<P: MathPolicy>(
        &mut self,
        state: &mut State,
        start: (&[f64], &[f64]),
        end: (&[f64], &[f64]),
        f0: f64,
        f1: f64,
        h: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        for k in 0..nz {
            let at = |f: f64| {
                (
                    start.0[k] + f * (end.0[k] - start.0[k]),
                    start.1[k] + f * (end.1[k] - start.1[k]),
                )
            };
            let (lr0, lt0) = at(f0);
            let (lr1, lt1) = at(f1);
            if P::exp(lt0).max(P::exp(lt1)) > T_MAX {
                return Err(EngineError::Micro(MicroError::OutOfDomain {
                    provider: "toy-burn",
                    zone: k,
                }));
            }
            let y0 = molar(&state.x, k);
            let (y, fb, clips) =
                sdirk2_zone::<P>(lr0, lt0, lr1, lt1, &y0, h, k)?;
            self.stats.burn_fallbacks += u64::from(fb);
            self.stats.clips += clips;
            for i in 0..N_SPECIES {
                state.x.set(i, k, A[i] * y[i]);
            }
        }
        work.record(WorkEvent::BurnSubsteps, 2 * nz as u64);
        Ok(())
    }

    /// SDIRK2 mixing of `state` over `h` (s) with the coefficients of
    /// `coef_state`.
    fn mix<P: MathPolicy>(
        &mut self,
        state: &mut State,
        coef_state: &State,
        inner_state: &State,
        h: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        let prof = FaceProfile::<P>::of(coef_state, self.conv)?;
        let edge_mode = crate::edge::mode();
        let inner = if edge_mode == crate::edge::EdgeMode::Conv {
            work.record(WorkEvent::ProviderZones, 2 * nz as u64);
            Some(FaceProfile::<P>::of(inner_state, self.conv)?)
        } else {
            None
        };
        work.record(WorkEvent::ProviderZones, 2 * nz as u64);
        let mut a = vec![0.0; nz + 1];
        for k in 1..nz {
            let r = P::exp(coef_state.ln_r[k]);
            let s = FOUR_PI * r * r * prof.rho_face[k];
            let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
            a[k] = s * s * prof.d_mix[k] / dm_bar;
        }
        self.edge.apply(
            state,
            &prof,
            inner.as_ref().unwrap_or(&prof),
            &mut a,
            edge_mode,
        );
        if a.iter().all(|v| *v == 0.0) {
            return Ok(());
        }
        let coeffs = |hh: f64| {
            let (mut lo, mut up) = (vec![0.0; nz], vec![0.0; nz]);
            for k in 0..nz {
                let f = hh / state.dm[k];
                lo[k] = a[k] * f;
                up[k] = a[k + 1] * f;
            }
            (lo, up)
        };
        if self.mix_be {
            let (lo, up) = coeffs(h);
            let mut cols: Vec<Vec<f64>> = (0..N_SPECIES)
                .map(|s| state.x.species(s).to_vec())
                .collect();
            let mut v: Vec<&mut [f64]> =
                cols.iter_mut().map(Vec::as_mut_slice).collect();
            thomas(&lo, &up, &mut v);
            for (s, col) in cols.iter().enumerate() {
                state.x.species_mut(s).copy_from_slice(col);
            }
            return Ok(());
        }
        let g = GAMMA_SDIRK2;
        let (lo, up) = coeffs(g * h);
        let x0: Vec<Vec<f64>> = (0..N_SPECIES)
            .map(|s| state.x.species(s).to_vec())
            .collect();
        let mut y1 = x0.clone();
        {
            let mut v: Vec<&mut [f64]> =
                y1.iter_mut().map(Vec::as_mut_slice).collect();
            thomas(&lo, &up, &mut v);
        }
        let c = (1.0 - g) / g;
        let mut y2: Vec<Vec<f64>> = x0
            .iter()
            .zip(&y1)
            .map(|(a0, a1)| {
                a0.iter().zip(a1).map(|(p, q)| p + c * (q - p)).collect()
            })
            .collect();
        {
            let mut v: Vec<&mut [f64]> =
                y2.iter_mut().map(Vec::as_mut_slice).collect();
            thomas(&lo, &up, &mut v);
        }
        let worst = y2
            .iter()
            .flat_map(|c| c.iter())
            .fold(f64::INFINITY, |m, v| m.min(*v));
        if !worst.is_finite() || worst < -1e-12 {
            // Backward Euler over the whole step.
            self.stats.mix_fallbacks += 1;
            let (lo, up) = coeffs(h);
            y2 = x0;
            let mut v: Vec<&mut [f64]> =
                y2.iter_mut().map(Vec::as_mut_slice).collect();
            thomas(&lo, &up, &mut v);
        }
        for (s, col) in y2.iter_mut().enumerate() {
            for v in col.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                    self.stats.clips += 1;
                }
            }
            state.x.species_mut(s).copy_from_slice(col);
        }
        Ok(())
    }
}

impl<P: MathPolicy> BurnCoupling<P> for Strang2 {
    fn prepare(
        &mut self,
        state: &State,
        _: &Derived,
    ) -> Result<(), EngineError> {
        self.regimes = vec![BurnRegime::Split; state.n_zones()];
        Ok(())
    }

    fn regimes(&self) -> &[BurnRegime] {
        &self.regimes
    }

    fn split_step(
        &mut self,
        state: &mut State,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let (lr0, lt0) = (state.ln_rho.clone(), state.ln_t.clone());
        let pred = products
            .predicted
            .as_ref()
            .filter(|p| p.ln_rho.len() == state.n_zones());
        let (lr1, lt1) = pred.map_or_else(
            || (lr0.clone(), lt0.clone()),
            |p| (p.ln_rho.clone(), p.ln_t.clone()),
        );
        // Mixing coefficients from the start-of-step composition (mixed
        // where convective) at the middle of the structure path: a burned
        // but unmixed composition would put a Ledoux gradient inside the
        // core and switch its convection off.
        let couple = self.couple_mode.unwrap_or_else(crate::couple::mode);
        self.note_start(state);
        let start_state = state.clone();
        if couple != crate::couple::CoupleMode::Off {
            // Probe (#2226): burn and mix as one implicit system; mixing
            // coefficients from the start composition at mid-path.
            let mut mid = state.clone();
            let w = match std::env::var("PTIME_COUPLE_COEF").as_deref() {
                Ok("start") => 0.0,
                Ok("end") => 1.0,
                _ => 0.5,
            };
            if let Some(p) = pred {
                for k in 0..mid.n_zones() {
                    let lerp = |a: f64, b: f64| a + w * (b - a);
                    mid.ln_rho[k] = lerp(lr0[k], p.ln_rho[k]);
                    mid.ln_t[k] = lerp(lt0[k], p.ln_t[k]);
                    mid.ln_r[k] = lerp(state.ln_r[k], p.ln_r[k]);
                    mid.lum[k] = lerp(state.lum[k], p.lum[k]);
                }
            }
            let before = self.couple;
            let x0 = state.x.clone();
            let sd = couple == crate::couple::CoupleMode::Sdirk2;
            let t_a = std::time::Instant::now();
            crate::couple::coupled_step::<P>(
                state,
                &mid,
                self.conv,
                &lr0,
                &lt0,
                &lr1,
                &lt1,
                dt,
                sd,
                &mut self.couple,
                work,
            )?;
            let it_a = self.couple.iterations - before.iterations;
            let t_b = std::time::Instant::now();
            let mut it_b = 0;
            if self.two_pass
                || std::env::var("PTIME_COUPLE_COEF").as_deref() == Ok("iter")
            {
                // Second pass: coefficients from the mid-step composition
                // (mean of start and first-pass end) at mid-path structure.
                for s in 0..N_SPECIES {
                    let m: Vec<f64> = x0
                        .species(s)
                        .iter()
                        .zip(state.x.species(s))
                        .map(|(p, q)| 0.5 * (p + q))
                        .collect();
                    mid.x.species_mut(s).copy_from_slice(&m);
                }
                state.x = x0;
                let warm = std::env::var("PTIME_WARM2").is_ok();
                crate::couple::WARM_ON.with(|w| w.set(warm));
                let r2 = crate::couple::coupled_step::<P>(
                    state,
                    &mid,
                    self.conv,
                    &lr0,
                    &lt0,
                    &lr1,
                    &lt1,
                    dt,
                    sd,
                    &mut self.couple,
                    work,
                );
                crate::couple::WARM_ON.with(|w| w.set(false));
                r2?;
                it_b = self.couple.iterations - before.iterations - it_a;
            }
            let t_c = std::time::Instant::now();
            self.stats.burn_fallbacks +=
                self.couple.fallbacks - before.fallbacks;
            self.stats.clips += self.couple.clips - before.clips;
            work.record(
                WorkEvent::ZoneIterations,
                (self.couple.iterations - before.iterations)
                    * state.n_zones() as u64,
            );
            self.last_estimate = self.report_estimate(&start_state, state);
            PROF.with(|p| {
                let mut p = p.borrow_mut();
                p[0] += (t_b - t_a).as_secs_f64();
                p[1] += (t_c - t_b).as_secs_f64();
                p[2] += t_c.elapsed().as_secs_f64();
                p[3] += it_a as f64;
                p[4] += it_b as f64;
                p[5] += 1.0;
            });
            return Ok(());
        }
        if std::env::var("PTIME_STRANG").as_deref() == Ok("mbm") {
            // Probe (#2226): mix(dt/2) burn(dt) mix(dt/2), so the state at
            // the end of the step is mixed where convective. Coefficients
            // from the start state, then from the burned composition at the
            // predicted end structure.
            let start = state.clone();
            if std::env::var_os("PTIME_NO_MIX").is_none() {
                self.mix::<P>(state, &start, &start, 0.5 * dt, work)?;
            }
            let mixed = state.clone();
            self.burn_half::<P>(
                state,
                (&lr0, &lt0),
                (&lr1, &lt1),
                0.0,
                1.0,
                dt,
                work,
            )?;
            if std::env::var_os("PTIME_NO_MIX").is_none() {
                // Ledoux coefficients from the mixed (pre-burn) composition,
                // so burning inside the core adds no composition gradient
                // there; the Conv edge reads the burned composition.
                let (mut coef, mut inner) = (mixed, state.clone());
                if let Some(p) = pred {
                    for s in [&mut coef, &mut inner] {
                        s.ln_rho.clone_from(&p.ln_rho);
                        s.ln_t.clone_from(&p.ln_t);
                        s.ln_r.clone_from(&p.ln_r);
                        s.lum.clone_from(&p.lum);
                    }
                }
                self.mix::<P>(state, &coef, &inner, 0.5 * dt, work)?;
            }
            return Ok(());
        }
        let d_mode = std::env::var("PTIME_D_MODE").unwrap_or_default();
        let mut mid = state.clone();
        self.burn_half::<P>(
            state,
            (&lr0, &lt0),
            (&lr1, &lt1),
            0.0,
            0.5,
            0.5 * dt,
            work,
        )?;
        if d_mode == "burned" {
            // Lie-like: burned (half-step) composition, start structure.
            mid = state.clone();
        }
        if let (Some(p), false) =
            (pred, d_mode == "burned" || d_mode == "start")
        {
            for k in 0..mid.n_zones() {
                mid.ln_rho[k] = 0.5 * (lr0[k] + p.ln_rho[k]);
                mid.ln_t[k] = 0.5 * (lt0[k] + p.ln_t[k]);
                mid.ln_r[k] = 0.5 * (state.ln_r[k] + p.ln_r[k]);
                mid.lum[k] = 0.5 * (state.lum[k] + p.lum[k]);
            }
        }
        if std::env::var_os("PTIME_NO_MIX").is_none() {
            // The Conv edge reads grad_rad - grad_ad from the burned
            // composition at the mid-path structure.
            let mut inner = state.clone();
            inner.ln_rho.clone_from(&mid.ln_rho);
            inner.ln_t.clone_from(&mid.ln_t);
            inner.ln_r.clone_from(&mid.ln_r);
            inner.lum.clone_from(&mid.lum);
            self.mix::<P>(state, &mid, &inner, dt, work)?;
        }
        self.burn_half::<P>(
            state,
            (&lr0, &lt0),
            (&lr1, &lt1),
            0.5,
            1.0,
            0.5 * dt,
            work,
        )?;
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm {
            source: ErrorSource::Burn,
            value: self.last_estimate,
        }
    }
}

/// What the composition step reports as its `Burn` estimate (probe
/// `#2226`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompReport {
    /// Zero.
    None,
    /// MESA-like change limit: the largest `|dX| / max(X, floor)` of h1 and
    /// he4 over the cells (`floor` at the centre, 1 elsewhere), as
    /// [`SplitBurn`] reports it.
    Change {
        /// Mass-fraction floor at the centre.
        x_floor: f64,
    },
    /// Local error of a method of order `order` (1 or 2), from divided
    /// differences in time of the h1 and he4 mass fractions at fixed mass
    /// coordinate over the last accepted states and the new one; largest
    /// absolute value over cells and the two species.
    LocalError {
        /// Order of the composition integrator.
        order: u32,
    },
}

/// An accepted composition state: age (s), cell-centre masses (g), and the
/// h1 and he4 mass fractions per cell.
#[derive(Debug, Clone)]
struct CompSnap {
    age: f64,
    m: Vec<f64>,
    x: [Vec<f64>; 2],
}

impl CompSnap {
    fn of(state: &State) -> Self {
        let mf = crate::physics::face_masses(&state.dm);
        let m = (0..state.n_zones())
            .map(|k| mf[k] - 0.5 * state.dm[k])
            .collect();
        Self {
            age: state.age,
            m,
            x: [state.x.species(H1).to_vec(), state.x.species(HE4).to_vec()],
        }
    }

    /// Species `s` (0: h1, 1: he4) at mass `m`, linear between centres
    /// (masses decrease with the index), clamped at the ends.
    fn at(&self, s: usize, m: f64) -> f64 {
        let (ms, xs) = (&self.m, &self.x[s]);
        let n = ms.len();
        if m >= ms[0] {
            return xs[0];
        }
        if m <= ms[n - 1] {
            return xs[n - 1];
        }
        let (mut lo, mut hi) = (0, n - 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if ms[mid] >= m {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let f = (ms[lo] - m) / (ms[lo] - ms[hi]);
        xs[lo] + f * (xs[hi] - xs[lo])
    }
}

/// Newton divided difference of `(t_i, y_i)` over all points.
fn divided(t: &[f64], y: &[f64]) -> f64 {
    let mut d = y.to_vec();
    let n = t.len();
    for lvl in 1..n {
        for i in 0..(n - lvl) {
            d[i] = (d[i + 1] - d[i]) / (t[i + lvl] - t[i]);
        }
    }
    d[0]
}

impl Strang2 {
    /// Records `start` (the accepted start of this try) when it is newer
    /// than the last snapshot, keeping the last three.
    fn note_start(&mut self, start: &State) {
        if self.snaps.last().map_or(true, |s| s.age < start.age) {
            self.snaps.push(CompSnap::of(start));
            if self.snaps.len() > 3 {
                self.snaps.remove(0);
            }
        }
    }

    /// The `Burn` estimate of the step from `start` to `end`.
    fn report_estimate(&self, start: &State, end: &State) -> f64 {
        match self.report {
            CompReport::None => 0.0,
            CompReport::Change { x_floor } => {
                let centre = end.n_zones() - 1;
                let mut change: f64 = 0.0;
                for k in 0..=centre {
                    let floor = if k == centre { x_floor } else { 1.0 };
                    for s in [H1, HE4] {
                        let (old, new) = (start.x.get(s, k), end.x.get(s, k));
                        change = change.max((new - old).abs() / old.max(floor));
                    }
                }
                change
            }
            CompReport::LocalError { order } => {
                // Past states needed, the start included: order + 1.
                let need = order as usize + 1;
                if self.snaps.len() < need {
                    return 0.0;
                }
                let past = &self.snaps[self.snaps.len() - need..];
                let h = end.age - start.age;
                let now = CompSnap::of(end);
                let mut t: Vec<f64> = past.iter().map(|s| s.age).collect();
                t.push(end.age);
                let mut worst: f64 = 0.0;
                let mut y = vec![0.0; t.len()];
                for k in 0..end.n_zones() {
                    let m = now.m[k];
                    for s in 0..2 {
                        for (j, p) in past.iter().enumerate() {
                            y[j] = p.at(s, m);
                        }
                        y[need] = now.x[s][k];
                        let d = divided(&t, &y);
                        // BE: (h^2 / 2) X'' with X'' = 2 d (three points).
                        // SDIRK2: |C| h^3 X''' with |C| about 0.04 and
                        // X''' = 6 d (four points).
                        let e = if order == 1 {
                            h * h * d
                        } else {
                            0.25 * h * h * h * d
                        };
                        worst = worst.max(e.abs());
                    }
                }
                worst
            }
        }
    }
}

/// Splitting of the second-order arms: the composition step, then the
/// structure solve.
#[derive(Debug, Clone)]
pub struct CompositionThenStructure([SplitStage; 2]);

impl Default for CompositionThenStructure {
    fn default() -> Self {
        let st = |op| SplitStage { op, fraction: 1.0 };
        Self([st(SplitOp::Burn), st(SplitOp::Structure)])
    }
}

impl Component for CompositionThenStructure {
    fn name(&self) -> &'static str {
        "strang2-composition-then-structure"
    }
}

impl Splitting for CompositionThenStructure {
    fn stages(&self) -> &[SplitStage] {
        &self.0
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Split)
    }
}

macro_rules! tstep_recipe {
    ($name:ident, $tag:expr, $burn:ty, $split:ty) => {
        /// A `P-TIME` recipe (see the module documentation).
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $name;

        impl<P: MathPolicy> Recipe<P> for $name {
            const NAME: &'static str = $tag;
            type Eos = ToyEos;
            type Opacity = ToyOpacity;
            type Neutrino = ZeroNeutrino;
            type Physics = ToyStructure;
            type Mesh = SplitMerge;
            type Integrator = Stepper;
            type Controller = ErrorControl;
            type Limits = NoLimits;
            type Events = NoEvents;
            type Linear = BlockThomas;
            type Newton = ToyNewton;
            type Splitting = $split;
            type Burn = $burn;
            type Transport = ConvectiveMixing;
        }
    };
}

/// Splitting of the backward-Euler arms: the toy's Lie sequence, or burn
/// and structure only (`PTIME_NO_MIX`, diagnostic).
#[derive(Debug, Clone)]
pub struct FlexSplitting(Vec<SplitStage>);

impl FlexSplitting {
    fn new() -> Self {
        let lie = LieSplitting::default();
        let no_mix = std::env::var_os("PTIME_NO_MIX").is_some();
        Self(
            lie.stages()
                .iter()
                .copied()
                .filter(|s| !(no_mix && s.op == SplitOp::Transport))
                .collect(),
        )
    }
}

impl Component for FlexSplitting {
    fn name(&self) -> &'static str {
        "lie-burn-mix-structure"
    }
}

impl Splitting for FlexSplitting {
    fn stages(&self) -> &[SplitStage] {
        &self.0
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Split)
    }
}

tstep_recipe!(BeEcRecipe, "toy-be-ec", SplitBurn, FlexSplitting);
/// Arm a2: the toy's MESA-like limits and backward-Euler varcontrol
/// integrator, with burning and mixing solved together by backward Euler.
#[derive(Debug, Clone, Copy, Default)]
pub struct A2Recipe;

impl<P: MathPolicy> Recipe<P> for A2Recipe {
    const NAME: &'static str = "toy-a2-coupled-be-limits";
    type Eos = ToyEos;
    type Opacity = ToyOpacity;
    type Neutrino = ZeroNeutrino;
    type Physics = ToyStructure;
    type Mesh = SplitMerge;
    type Integrator = BeVarcontrol;
    type Controller = MesaController;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = BlockThomas;
    type Newton = ToyNewton;
    type Splitting = CompositionThenStructure;
    type Burn = Strang2;
    type Transport = ConvectiveMixing;
}

tstep_recipe!(
    So2Recipe,
    "toy-trbdf2-strang2",
    Strang2,
    CompositionThenStructure
);

/// The arms of the prototype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm {
    /// (a) the toy baseline: backward Euler with MESA-style change limits.
    MesaLimits,
    /// (b) backward Euler with error control.
    BeEc,
    /// (b') (b) with predicted Newton starts.
    BeEcPred,
    /// (c) TR-BDF2 with error control and second-order splitting.
    TrBdf2,
    /// (d) (c) with predicted Newton starts.
    TrBdf2Pred,
    /// Diagnostic: backward Euler structure with the second-order
    /// composition step.
    DiagBeStrang2,
    /// Diagnostic: TR-BDF2 structure with the toy's Lie splitting.
    DiagTrBdf2Lie,
    /// (a2) burning and mixing coupled by backward Euler, with the toy's
    /// MESA-like change limits (abundance change measured on the coupled
    /// step).
    A2CoupledLimits,
    /// (e1) coupled backward Euler with error control on structure and
    /// composition.
    E1CoupledBeEc,
    /// (e2) coupled SDIRK2 with error control on structure and
    /// composition.
    E2CoupledSdirk2Ec,
    /// (a3) a2 with the mixing coefficients from the mid-step composition.
    A3CoupledMidLimits,
    /// (e2i) e2 with the mixing coefficients from the mid-step
    /// composition.
    E2iCoupledSdirk2MidEc,
}

impl Arm {
    /// Ledger name of the arm.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::MesaLimits => "a-be-mesa-limits",
            Self::BeEc => "b-be-ec",
            Self::BeEcPred => "b2-be-ec-pred",
            Self::TrBdf2 => "c-trbdf2-ec",
            Self::TrBdf2Pred => "d-trbdf2-ec-pred",
            Self::DiagBeStrang2 => "x1-be-strang2",
            Self::DiagTrBdf2Lie => "x2-trbdf2-lie",
            Self::A2CoupledLimits => "a2-cbe-mesa-limits",
            Self::E1CoupledBeEc => "e1-cbe-ec",
            Self::E2CoupledSdirk2Ec => "e2-csd-ec",
            Self::A3CoupledMidLimits => "a3-cbe-mid-limits",
            Self::E2iCoupledSdirk2MidEc => "e2i-csd-iter-ec",
        }
    }

    /// Parses a ledger name or its letter.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        [
            Self::MesaLimits,
            Self::BeEc,
            Self::BeEcPred,
            Self::TrBdf2,
            Self::TrBdf2Pred,
            Self::DiagBeStrang2,
            Self::DiagTrBdf2Lie,
            Self::A2CoupledLimits,
            Self::E1CoupledBeEc,
            Self::E2CoupledSdirk2Ec,
            Self::A3CoupledMidLimits,
            Self::E2iCoupledSdirk2MidEc,
        ]
        .into_iter()
        .find(|a| a.name() == s || a.name().split('-').next() == Some(s))
    }
}

/// Settings of one `P-TIME` run.
#[derive(Debug, Clone)]
pub struct TstepConfig {
    /// Toy settings (mass, mesh, convection, and for arm (a) its
    /// `dt_coeff`).
    pub toy: ToyConfig,
    /// The arm.
    pub arm: Arm,
    /// Local-error tolerance per step of the error-controlled arms (the
    /// time share; the Newton tolerance equals it and iteration stops at a
    /// tenth of it).
    pub tol: f64,
    /// Freeze the mesh (order diagnostics).
    pub frozen_mesh: bool,
}

impl TstepConfig {
    fn settings(&self) -> Result<EngineSettings, ToyError> {
        if matches!(
            self.arm,
            Arm::MesaLimits | Arm::A2CoupledLimits | Arm::A3CoupledMidLimits
        ) {
            return Ok(self.toy.engine_settings()?);
        }
        // The coupled error-controlled arms put the composition local error
        // under the same tolerance as the structure.
        let burn_target = if matches!(
            self.arm,
            Arm::E1CoupledBeEc
                | Arm::E2CoupledSdirk2Ec
                | Arm::E2iCoupledSdirk2MidEc
        ) {
            self.tol
        } else {
            1e6
        };
        let remap = self.toy.remap_target;
        let sum = self.tol + burn_target + self.tol + remap;
        Ok(EngineSettings {
            dials: SpeedPreset::Full.dials(),
            base_tolerance: sum,
            shares: vec![
                (ErrorSource::Time, self.tol / sum),
                (ErrorSource::Burn, burn_target / sum),
                (ErrorSource::Newton, self.tol / sum),
                (ErrorSource::Remap, remap / sum),
            ],
            rails: Rails {
                min_dt: 1.0,
                max_dt: self.toy.max_dt_yr * YEAR,
                max_growth: 2.0,
                limits: Vec::new(),
            },
            max_tries: self.toy.max_tries,
            species: nuclides(),
        })
    }
}

/// What one `P-TIME` run produced.
#[derive(Debug, Clone)]
pub struct TstepOutput {
    /// One row per accepted step, starting with the starting model.
    pub history: Vec<HistoryRow>,
    /// Work of the evolution.
    pub work: CostCounters,
    /// Work in rejected tries.
    pub wasted: CostCounters,
    /// Helium-4 profile at the TAMS clock on [`PROFILE_POINTS`] equally
    /// spaced values of `m / M` (cell centres), linear in `log10 X_c`
    /// between the two accepted states that bracket `X_c = 1e-4`.
    pub he4_tams: Vec<f64>,
    /// Composition-step counters (second-order arms).
    pub stats: CompositionStats,
    /// Steps recorded as model approximations (stalled sources).
    pub approximations: usize,
}

/// Points of the helium profile.
pub const PROFILE_POINTS: usize = 400;

/// Helium-4 mass fraction of `state` at `PROFILE_POINTS` values of
/// `m / M`, linear in mass between cell centres.
fn he4_profile(state: &State) -> Vec<f64> {
    let nz = state.n_zones();
    let total: f64 = state.dm.iter().sum();
    // Cell-centre masses from the centre outward.
    let mut mc = Vec::with_capacity(nz);
    let mut y = Vec::with_capacity(nz);
    let mut below = 0.0;
    for k in (0..nz).rev() {
        mc.push((below + 0.5 * state.dm[k]) / total);
        y.push(state.x.get(HE4, k));
        below += state.dm[k];
    }
    (0..PROFILE_POINTS)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let q = (i as f64 + 0.5) / PROFILE_POINTS as f64;
            match mc.iter().position(|m| *m >= q) {
                Some(0) => y[0],
                Some(j) => {
                    let f = (q - mc[j - 1]) / (mc[j] - mc[j - 1]);
                    y[j - 1] + f * (y[j] - y[j - 1])
                }
                None => y[nz - 1],
            }
        })
        .collect()
}

fn drive<P: MathPolicy, R: Recipe<P>>(
    cfg: &TstepConfig,
    mut engine: Engine<P, R, NoExtras>,
    stats: impl Fn(&Engine<P, R, NoExtras>) -> CompositionStats,
) -> Result<TstepOutput, ToyError> {
    let conv = cfg.toy.conv;
    let first = engine.state().clone();
    crate::edge::LAST_MB.with(|c| c.set(None));
    let mut history = vec![HistoryRow::of::<P>(&first, first.dt, conv)?];
    let mut prev = first;
    loop {
        let dt = match engine.step()? {
            StepOutcome::Accepted { dt, .. } => dt,
            StepOutcome::Terminated { reason } => {
                return Err(ToyError::Model(format!(
                    "unexpected termination: {reason}"
                )));
            }
        };
        let s = engine.state();
        let row = HistoryRow::of::<P>(s, dt, conv)?;
        history.push(row);
        if row.center_h1 <= XC_TAMS {
            let x0 = prev.x.get(H1, prev.n_zones() - 1);
            let x1 = row.center_h1;
            let (l0, l1, lt) =
                (P::log10(x0), P::log10(x1.max(1e-300)), P::log10(XC_TAMS));
            let f = if (l0 - l1).abs() > 0.0 {
                (l0 - lt) / (l0 - l1)
            } else {
                1.0
            };
            let (p0, p1) = (he4_profile(&prev), he4_profile(s));
            let he4_tams =
                p0.iter().zip(&p1).map(|(a, b)| a + f * (b - a)).collect();
            return Ok(TstepOutput {
                history,
                work: *engine.work(),
                wasted: *engine.wasted_work(),
                he4_tams,
                stats: stats(&engine),
                approximations: engine.confidence().approximations.len(),
            });
        }
        if s.model_number >= cfg.toy.max_steps {
            return Err(ToyError::MaxSteps {
                limit: cfg.toy.max_steps,
                age_yr: row.star_age,
            });
        }
        prev = s.clone();
    }
}

/// Evolves `start` (a relaxed starting model of `cfg.toy`) to the TAMS
/// with the arm of `cfg`.
///
/// # Errors
///
/// Returns [`ToyError`] when the engine fails or the step limit is reached.
pub fn evolve_tstep<P: MathPolicy>(
    cfg: &TstepConfig,
    start: State,
) -> Result<TstepOutput, ToyError> {
    let settings = cfg.settings()?;
    let toy = &cfg.toy;
    let mut mesh = SplitMerge::new(toy.mesh, toy.conv);
    mesh.frozen = cfg.frozen_mesh;
    let newton = || {
        ModularNewton::new(
            RemainingError::default(),
            AlwaysRefresh,
            TrustRegion::default(),
            toy.max_newton_iterations,
        )
    };
    match cfg.arm {
        Arm::MesaLimits => {
            let mut c = toy.components::<P>(false);
            c.mesh = mesh;
            let engine = Engine::new(c, NoExtras, start, settings)?;
            drive(cfg, engine, |_| CompositionStats::default())
        }
        Arm::BeEc | Arm::BeEcPred | Arm::DiagTrBdf2Lie => {
            let tr = cfg.arm == Arm::DiagTrBdf2Lie;
            let mut physics = ToyStructure::new(toy.conv);
            physics.general_stages = tr;
            let method = if tr { Method::TrBdf2 } else { Method::Be };
            let c: Components<P, BeEcRecipe> = Components {
                eos: ToyEos,
                opacity: ToyOpacity,
                neutrino: ZeroNeutrino,
                physics,
                mesh,
                integrator: Stepper::new(method, cfg.arm == Arm::BeEcPred),
                controller: ErrorControl::default(),
                limits: NoLimits,
                events: NoEvents,
                linear: BlockThomas,
                newton: newton(),
                splitting: FlexSplitting::new(),
                burn: SplitBurn::new(false, toy.x_floor),
                transport: ConvectiveMixing::new(toy.conv),
            };
            let engine = Engine::new(c, NoExtras, start, settings)?;
            drive(cfg, engine, |_| CompositionStats::default())
        }
        Arm::TrBdf2 | Arm::TrBdf2Pred | Arm::DiagBeStrang2 => {
            let mut physics = ToyStructure::new(toy.conv);
            physics.general_stages = true;
            let method = if cfg.arm == Arm::DiagBeStrang2 {
                Method::Be
            } else {
                Method::TrBdf2
            };
            let c: Components<P, So2Recipe> = Components {
                eos: ToyEos,
                opacity: ToyOpacity,
                neutrino: ZeroNeutrino,
                physics,
                mesh,
                integrator: Stepper::new(method, cfg.arm == Arm::TrBdf2Pred),
                controller: ErrorControl::default(),
                limits: NoLimits,
                events: NoEvents,
                linear: BlockThomas,
                newton: newton(),
                splitting: CompositionThenStructure::default(),
                burn: {
                    let mut b = Strang2::new(toy.conv);
                    b.mix_be = std::env::var_os("PTIME_MIX_BE").is_some();
                    b
                },
                transport: ConvectiveMixing::new(toy.conv),
            };
            let engine = Engine::new(c, NoExtras, start, settings)?;
            drive(cfg, engine, |e| e.components().burn.stats)
        }
        Arm::A2CoupledLimits | Arm::A3CoupledMidLimits => {
            let mut burn = Strang2::new(toy.conv);
            burn.two_pass = cfg.arm == Arm::A3CoupledMidLimits;
            burn.couple_mode = Some(crate::couple::CoupleMode::Be);
            burn.report = CompReport::Change {
                x_floor: toy.x_floor,
            };
            let c: Components<P, A2Recipe> = Components {
                eos: ToyEos,
                opacity: ToyOpacity,
                neutrino: ZeroNeutrino,
                physics: ToyStructure::new(toy.conv),
                mesh,
                integrator: BeVarcontrol,
                controller: MesaController::default(),
                limits: NoLimits,
                events: NoEvents,
                linear: BlockThomas,
                newton: newton(),
                splitting: CompositionThenStructure::default(),
                burn,
                transport: ConvectiveMixing::new(toy.conv),
            };
            let engine = Engine::new(c, NoExtras, start, settings)?;
            drive(cfg, engine, |e| e.components().burn.stats)
        }
        Arm::E1CoupledBeEc
        | Arm::E2CoupledSdirk2Ec
        | Arm::E2iCoupledSdirk2MidEc => {
            let sd = cfg.arm != Arm::E1CoupledBeEc;
            let mut physics = ToyStructure::new(toy.conv);
            physics.general_stages = true;
            let mut burn = Strang2::new(toy.conv);
            burn.couple_mode = Some(if sd {
                crate::couple::CoupleMode::Sdirk2
            } else {
                crate::couple::CoupleMode::Be
            });
            burn.report = CompReport::LocalError {
                order: if sd { 2 } else { 1 },
            };
            burn.two_pass = cfg.arm == Arm::E2iCoupledSdirk2MidEc;
            let c: Components<P, So2Recipe> = Components {
                eos: ToyEos,
                opacity: ToyOpacity,
                neutrino: ZeroNeutrino,
                physics,
                mesh,
                integrator: Stepper::new(Method::Be, false),
                controller: ErrorControl::default(),
                limits: NoLimits,
                events: NoEvents,
                linear: BlockThomas,
                newton: newton(),
                splitting: CompositionThenStructure::default(),
                burn,
                transport: ConvectiveMixing::new(toy.conv),
            };
            let engine = Engine::new(c, NoExtras, start, settings)?;
            drive(cfg, engine, |e| e.components().burn.stats)
        }
    }
}
