// SPDX-License-Identifier: GPL-3.0-or-later
//! The trial coefficients of MESA's predictive mixing with this crate's
//! microphysics (`#2225`, P3b; `eval_mixing_coeffs`,
//! `star/private/predictive_mix.f90:670-859`), and the inputs the search
//! reads from a state: the network rates of the start state and the
//! settings it runs under ([`PredictiveMixing`]).
//!
//! A trial mixes cells `k_top..=k_bot` to one composition at their own gas
//! pressure and temperature, evaluating only the cells of the faces the
//! search reads ([`TrialMix`]): the density is found by Newton's method on
//! `ln P_gas(ln rho)` to round-off (MESA's `solve_eos_given_PgasT` stops
//! at `1e-8` in `log rho`), then the opacity of the mixed cell and the
//! mixing-length coefficients of the faces inside the zone with the
//! composition term zero, as [`crate::physics::face_mixing`] makes them.
//!
//! Which inputs are stale is MESA's (`#277`): the opacity takes the
//! trial's density, free-electron number and composition with the start
//! state's `eta`; the mixing length takes the mixed cell's `Cp`,
//! `chi_T / chi_rho`, `grad_ad` and opacity with the start state's
//! density, temperature, radius and luminosity.

use std::sync::Arc;

use rayon::prelude::*;

use spyres_next_engine::error::EngineError;
use spyres_next_engine::state::{Derived, SpeciesMajor, State};
use spyres_next_eos::FastEos;
use spyres_next_micro::{finish_zone, OracleKap};
use spyres_next_net::provider::{NetWorkspace, ZoneNet};
use spyres_next_num::{MathPolicy, Plain, Real};

use crate::ledoux_term::I_LN_PGAS;
use crate::mixinfo::{ConvBoundaries, MixTable};
use crate::mixstages::mix_error;
use crate::mlt::Convection;
use crate::physics::{abar_zbar, face_mixing, Cell, CellData};
use crate::predictive::{
    add_predictive_mixing_outside_core_with_receipts,
    add_predictive_mixing_with_receipts, LazyRates, Outcome, Predictive,
    PredictiveCells, Rates, TrialFaces, TrialMix,
};
use crate::species::StarNetwork;
use std::ops::RangeInclusive;

/// A mixed cell of a trial and the residual its density leaves.
type TrialCell<P> = Result<(Cell<Plain<P>>, f64), String>;

/// Fewest cells a parallel task of a trial takes.
const MIN_CELLS_PER_TASK: usize = 8;

/// Newton iterations allowed for the density of a mixed cell.
const MAX_NEWTON: usize = 30;

/// What the last search did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LastSearch {
    /// Age (s) and step (s) of the try it ran in.
    pub age_dt: (f64, f64),
    /// Its outcome at each boundary it searched.
    pub outcomes: Vec<Outcome>,
    /// Trials evaluated.
    pub trials: u64,
    /// Mixed cells evaluated, over all its trials.
    pub cells: u64,
    /// Largest residual left in `ln P_gas` by the density of an evaluated
    /// cell (cells the search did not read are not evaluated).
    pub max_residual: f64,
}

/// MESA's predictive mixing in [`crate::mixing::ConvectiveMixing`]: the
/// settings and the microphysics its trials evaluate.
#[derive(Debug, Clone)]
pub struct PredictiveMixing {
    /// The parameter sets.
    pub settings: Predictive,
    /// The EOS of the trials (`None`: it could not be built, and the step
    /// is refused).
    pub eos: Option<Arc<FastEos>>,
    /// The opacity of the trials (the run's own).
    pub kap: OracleKap,
    /// The network whose rates at the start state give the burning of a
    /// trial (MESA's `dxdt_nuc`).
    pub net: Arc<StarNetwork>,
    /// Why predictive mixing cannot run in this configuration, if it
    /// cannot; the mixing refuses the step with it.
    pub refused: Option<String>,
    /// The last search (lab record).
    pub last: Arc<std::sync::Mutex<LastSearch>>,
    /// Optional receipt handle for `predictive_superad_thresh`.
    pub receipts: Option<crate::receipts::ReceiptHandle>,
}

impl PredictiveMixing {
    /// Runs MESA's search on the table `t` with boundaries `b` of `state`
    /// (the start state of the try) over the step `dt`, with the face
    /// microphysics of `derived`, convection `conv` with the per-face
    /// alpha `alpha` (MESA's `alpha_mlt(k)`, `predictive_mix.f90:801`;
    /// empty: `conv.alpha` at every face), the per-face factor `gradr` on
    /// the radiative gradient (empty: `1`, [`LabTrial::with_gradr_factor`])
    /// and species `(A, Z)`; with `outside_core` the top of the central zone
    /// is left out ([`crate::edge`] sets it).
    ///
    /// # Errors
    ///
    /// When it is refused, the network or the microphysics fails, or the
    /// search reports an inconsistency.
    #[allow(clippy::too_many_arguments)]
    pub fn run<P: MathPolicy>(
        &self,
        t: &mut MixTable,
        b: &ConvBoundaries,
        state: &State,
        derived: &Derived,
        conv: Convection,
        (alpha, gradr): (&[f64], &[f64]),
        species: &[(f64, f64)],
        dt: f64,
        outside_core: bool,
    ) -> Result<Vec<Outcome>, EngineError> {
        let eos = match (&self.refused, &self.eos) {
            (Some(r), _) => {
                return Err(mix_error(format!("predictive mixing: {r}")))
            }
            (None, None) => {
                return Err(mix_error(
                    "predictive mixing: its EOS could not be built".into(),
                ))
            }
            (None, Some(e)) => Arc::clone(e),
        };
        let _timer = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::Predictive,
        );
        let nz = state.n_zones();
        let sp = state.x.n_species();
        let xa: Vec<f64> = (0..nz)
            .flat_map(|k| (0..sp).map(move |s| (s, k)))
            .map(|(s, k)| state.x.get(s, k))
            .collect();
        // The search reads the rates of the cells it reaches, so they are
        // computed when first read (each cell on its own, as in MESA's
        // whole-model `dxdt_nuc`).
        let mut rates = StartRates::new(&self.net, state, species)?;
        let dxdt =
            LazyRates::new(nz, sp, move |k, out| rates.zone::<P>(k, out));
        let temp: Vec<f64> = state.ln_t.iter().map(|v| P::exp(*v)).collect();
        let cells = PredictiveCells {
            dm: &state.dm,
            xa: &xa,
            dxdt_nuc: Rates::Lazy(&dxdt),
            species: sp,
            dt,
            t: &temp,
            lum: &state.lum,
            ledoux: matches!(conv.criterion, crate::mlt::Criterion::Ledoux(_)),
        };
        let mut trial =
            LabTrial::<P>::new(state, derived, conv, eos, self.kap.clone())
                .with_alpha(alpha.to_vec())
                .with_gradr_factor(gradr.to_vec());
        let search = if outside_core {
            add_predictive_mixing_outside_core_with_receipts
        } else {
            add_predictive_mixing_with_receipts
        };
        let out = search(
            t,
            b,
            &self.settings,
            &cells,
            &mut trial,
            self.receipts.as_ref(),
        )
        .map_err(mix_error)?;
        spyres_next_micro::timers::add(
            spyres_next_micro::timers::Slot::PredictiveTrials,
            trial.trials,
        );
        spyres_next_micro::timers::add(
            spyres_next_micro::timers::Slot::PredictiveCellsN,
            trial.cells_evaluated,
        );
        if crate::diag::enabled() {
            let mut r = format!(
                "trials {} cells {}",
                trial.trials, trial.cells_evaluated
            );
            for o in &out {
                let _ = std::fmt::Write::write_fmt(
                    &mut r,
                    format_args!(
                        "; bdy {} {:?} cells {}-{} faces {}",
                        o.boundary, o.exit, o.zone.0, o.zone.1, o.faces
                    ),
                );
            }
            crate::diag::set("predictive", r);
        }
        if let Ok(mut l) = self.last.lock() {
            *l = LastSearch {
                age_dt: (state.age, dt),
                outcomes: out.clone(),
                trials: trial.trials,
                cells: trial.cells_evaluated,
                max_residual: trial.max_residual,
            };
        }
        Ok(out)
    }
}

/// The network rates `dX/dt` (s^-1) of one cell of the start state
/// (MESA's `dxdt_nuc`), each cell on its own, so a cell's rates do not
/// depend on which other cells were evaluated.
struct StartRates<'a> {
    net: &'a StarNetwork,
    state: &'a State,
    species: &'a [(f64, f64)],
    ws: NetWorkspace,
    zn: ZoneNet,
    xs: SpeciesMajor,
    x: Vec<f64>,
    /// The EOS degeneracy of each cell (#2205).
    eta: Vec<[f64; 3]>,
}

impl<'a> StartRates<'a> {
    fn new(
        net: &'a StarNetwork,
        state: &'a State,
        species: &'a [(f64, f64)],
    ) -> Result<Self, EngineError> {
        let sp = state.x.n_species();
        if species.len() != sp {
            return Err(mix_error(format!(
                "predictive mixing needs (A, Z) of each of the {sp} species ({} given)",
                species.len()
            )));
        }
        Ok(Self {
            net,
            state,
            species,
            ws: net.workspace(),
            zn: ZoneNet::default(),
            xs: SpeciesMajor::zeros(sp, 1),
            x: vec![0.0; sp],
            eta: net.eta_of(state).map_err(mix_error)?,
        })
    }

    /// Writes the rates of cell `k` into `out` (one entry per species).
    fn zone<P: MathPolicy>(
        &mut self,
        k: usize,
        out: &mut [f64],
    ) -> Result<(), String> {
        let _t = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::PredictiveRates,
        );
        for (s, v) in self.x.iter_mut().enumerate() {
            *v = self.state.x.get(s, k);
            self.xs.set(s, 0, *v);
        }
        let (abar, zbar) = abar_zbar(&self.net.species, &self.xs, 0);
        self.net
            .eval_zone::<P>(
                &mut self.ws,
                &self.x,
                self.state.ln_rho[k],
                self.state.ln_t[k],
                abar,
                zbar,
                self.eta[k],
                &mut self.zn,
            )
            .map_err(|e| {
                format!("predictive mixing: network at zone {k}: {}", e.0)
            })?;
        for (s, o) in out.iter_mut().enumerate() {
            *o = self.zn.dydt[s] * self.species[s].0;
        }
        Ok(())
    }
}

/// Trial coefficients with this crate's EOS, opacity and mixing length.
pub struct LabTrial<P: MathPolicy> {
    cells: Vec<Cell<Plain<P>>>,
    /// `ln P_gas` and `eta` of each cell at the start state (computed on
    /// first use).
    start: Vec<Option<(f64, f64)>>,
    ln_rho: Vec<f64>,
    ln_t: Vec<f64>,
    x: Vec<f64>,
    species: usize,
    dm: Vec<f64>,
    m: Vec<f64>,
    conv: Convection,
    /// Alpha per face (empty: `conv.alpha` at every face).
    alpha: Vec<f64>,
    /// Factor on the radiative gradient per face (empty: `1`).
    gradr: Vec<f64>,
    eos: Arc<FastEos>,
    kap: OracleKap,
    /// The trial begun last: its cells, composition, and the mixed cells
    /// evaluated so far (by `k - k_top`).
    k_top: usize,
    k_bot: usize,
    xa: Vec<f64>,
    done: Vec<Option<Cell<Plain<P>>>>,
    /// Number of trials begun.
    pub trials: u64,
    /// Number of mixed cells evaluated, over all trials.
    pub cells_evaluated: u64,
    /// Largest `|ln P_gas - target|` left by the density of an evaluated
    /// cell.
    pub max_residual: f64,
}

impl<P: MathPolicy> LabTrial<P> {
    /// Trials on `state` with its microphysics `derived`.
    #[must_use]
    pub fn new(
        state: &State,
        derived: &Derived,
        conv: Convection,
        eos: Arc<FastEos>,
        kap: OracleKap,
    ) -> Self {
        let nz = state.n_zones();
        let sp = state.x.n_species();
        let data = CellData {
            trial: state,
            derived,
            net: None,
            eps_neu_start: None,
        };
        Self {
            cells: (0..nz).map(|k| data.plain::<P>(k)).collect(),
            start: vec![None; nz],
            ln_rho: state.ln_rho.clone(),
            ln_t: state.ln_t.clone(),
            x: (0..nz)
                .flat_map(|k| (0..sp).map(move |s| (s, k)))
                .map(|(s, k)| state.x.get(s, k))
                .collect(),
            species: sp,
            dm: state.dm.clone(),
            // MESA's `m`, `M_center` included (`#2225` G18).
            m: crate::rotation::enclosed_masses(state),
            conv,
            alpha: Vec::new(),
            gradr: Vec::new(),
            eos,
            kap,
            k_top: 0,
            k_bot: 0,
            xa: Vec::new(),
            done: Vec::new(),
            trials: 0,
            cells_evaluated: 0,
            max_residual: 0.0,
        }
    }

    /// The trials with alpha `alpha[k]` at face `k` (MESA's `alpha_mlt`,
    /// `predictive_mix.f90:801`; empty: `conv.alpha` at every face).
    #[must_use]
    pub fn with_alpha(mut self, alpha: Vec<f64>) -> Self {
        self.alpha = alpha;
        self
    }

    /// The trials with the factor `gradr[k]` on the radiative gradient at
    /// face `k` (MESA's `ft_rot / fp_rot` in `do1_mlt_2`, which predictive
    /// mixing calls, `turb_info.f90:125-134`; empty: `1` at every face).
    #[must_use]
    pub fn with_gradr_factor(mut self, gradr: Vec<f64>) -> Self {
        self.gradr = gradr;
        self
    }

    /// `ln P_gas` and `eta` of cell `k` at the start state.
    fn target(&self, k: usize) -> Result<(f64, f64), String> {
        if let Some(v) = self.start[k] {
            return Ok(v);
        }
        let sp = self.species;
        let r = self
            .eos
            .eval_zone(
                self.ln_rho[k],
                self.ln_t[k],
                &self.x[k * sp..(k + 1) * sp],
                k,
            )
            .map_err(|e| e.to_string())?;
        let eta = finish_zone(
            &r,
            self.ln_rho[k],
            self.ln_t[k],
            &self.x[k * sp..(k + 1) * sp],
        )
        .1
        .eta[0];
        Ok((r.res[I_LN_PGAS], eta))
    }

    /// Cell `k` mixed to composition `xa` at the start state's `ln T` and
    /// `ln P_gas`, and the residual its density leaves.
    fn trial_cell(&self, k: usize, xa: &[f64]) -> TrialCell<P> {
        let c = |v: f64| Plain::<P>::new(v);
        let (target, eta_start) = self.target(k)?;
        let (ln_rho, r, res) = solve_pgas_t(
            &self.eos,
            target,
            self.ln_t[k],
            xa,
            self.ln_rho[k],
            k,
        )?;
        let (f, side) = finish_zone(&r, ln_rho, self.ln_t[k], xa);
        // The opacity as MESA's `do_kap_for_cell` takes it
        // (`star/private/micro.f90:578-587`): the trial's density,
        // free-electron number and composition, but `eta` of the start
        // state, since the trial's `eval_eos` does not write `s% eta`
        // (`predictive_mix.f90:744-760`; `#277`).
        let eta = [eta_start, side.eta[1], side.eta[2]];
        let kap = self
            .kap
            .zone(xa, ln_rho, self.ln_t[k], side.lnfree_e, eta, k)
            .map_err(|e| e.to_string())?;
        let base = &self.cells[k];
        // MESA writes the trial's `lnd` but not `rho`, and the mixing
        // length reads the face density from `rho`
        // (`predictive_mix.f90:744-760`, `turb_support.f90:166`,
        // `star_utils.f90:3785-3796`; the `rho_face` it sets at
        // `predictive_mix.f90:794-798` is not read there): the trial's
        // coefficients use the start state's density with the mixed
        // cell's `Cp`, `chi_rho`, `chi_T`, `grad_ad` and opacity (`#277`;
        // the consistent density is a listed departure).
        let cell = Cell {
            ln_rho: base.ln_rho,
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
        Ok((cell, res))
    }
}

/// The density of a cell at `ln T = ln_t` and composition `xa` with
/// `ln P_gas = target`, from `ln rho = guess`: Newton's method until the
/// residual stops falling. Returns the EOS there and the residual.
///
/// # Errors
///
/// When the EOS fails or the iteration does not settle.
pub fn solve_pgas_t(
    eos: &FastEos,
    target: f64,
    ln_t: f64,
    xa: &[f64],
    guess: f64,
    zone: usize,
) -> Result<(f64, spyres_next_eos::ZoneEos, f64), String> {
    let mut x = guess;
    let mut r = eos
        .eval_zone(x, ln_t, xa, zone)
        .map_err(|e| e.to_string())?;
    let mut f = r.res[I_LN_PGAS] - target;
    for _ in 0..MAX_NEWTON {
        if f == 0.0 {
            break;
        }
        let d = r.d_dlnd[I_LN_PGAS];
        if !(d.is_finite() && d != 0.0) {
            return Err(format!(
                "zone {zone}: d ln Pgas / d ln rho = {d} at ln rho {x}"
            ));
        }
        let xn = x - f / d;
        #[allow(clippy::float_cmp)]
        if xn == x {
            break;
        }
        let rn = eos
            .eval_zone(xn, ln_t, xa, zone)
            .map_err(|e| e.to_string())?;
        let fnew = rn.res[I_LN_PGAS] - target;
        if fnew.abs() >= f.abs() {
            break;
        }
        (x, r, f) = (xn, rn, fnew);
    }
    if !f.is_finite() || f.abs() > 1e-10 {
        return Err(format!(
            "zone {zone}: density at fixed Pgas and T did not converge (residual {f:e})"
        ));
    }
    Ok((x, r, f.abs()))
}

impl<P: MathPolicy> TrialMix for LabTrial<P> {
    fn begin(
        &mut self,
        k_top: usize,
        k_bot: usize,
        xa: &[f64],
    ) -> Result<(), String> {
        self.trials += 1;
        self.k_top = k_top;
        self.k_bot = k_bot;
        self.xa.clear();
        self.xa.extend_from_slice(xa);
        self.done.clear();
        self.done.resize(k_bot - k_top + 1, None);
        Ok(())
    }

    fn need(
        &mut self,
        faces: RangeInclusive<usize>,
        out: &mut TrialFaces,
    ) -> Result<(), String> {
        let (lo, hi) = (*faces.start(), *faces.end());
        if lo > hi {
            return Ok(());
        }
        assert!(
            lo > self.k_top && hi <= self.k_bot,
            "faces {lo}..={hi} outside the trial's {}..={}",
            self.k_top + 1,
            self.k_bot
        );
        let t_eos = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::PredictiveCells,
        );
        // The cells of these faces not yet evaluated in this trial: first
        // their start state's `ln P_gas` and `eta` where not yet known,
        // then each mixed cell on its own (in parallel; a cell's result
        // does not depend on the others or on the thread count).
        let todo: Vec<usize> = (lo - 1..=hi)
            .filter(|&k| self.done[k - self.k_top].is_none())
            .collect();
        let missing: Vec<usize> = todo
            .iter()
            .copied()
            .filter(|&k| self.start[k].is_none())
            .collect();
        let found: Vec<Result<(f64, f64), String>> = missing
            .par_iter()
            .with_min_len(MIN_CELLS_PER_TASK)
            .map(|&k| self.target(k))
            .collect();
        for (&k, v) in missing.iter().zip(found) {
            self.start[k] = Some(v?);
        }
        let this = &*self;
        let made: Vec<TrialCell<P>> = todo
            .par_iter()
            .with_min_len(MIN_CELLS_PER_TASK)
            .map(|&k| this.trial_cell(k, &this.xa))
            .collect();
        drop(t_eos);
        self.cells_evaluated += todo.len() as u64;
        for (&k, d) in todo.iter().zip(made) {
            let (cell, res) = d?;
            if res > self.max_residual {
                self.max_residual = res;
            }
            self.done[k - self.k_top] = Some(cell);
        }
        let _t_mlt = spyres_next_micro::timers::guard(
            spyres_next_micro::timers::Slot::PredictiveFaces,
        );
        for k in lo..=hi {
            let cell = |j: usize| {
                self.done[j - self.k_top]
                    .as_ref()
                    .expect("cell evaluated above")
            };
            let (o, i) = (cell(k - 1), cell(k));
            let (_, fo, _) = face_mixing(
                o,
                i,
                self.dm[k - 1],
                self.dm[k],
                self.m[k],
                match self.alpha.get(k) {
                    Some(&alpha) => Convection { alpha, ..self.conv },
                    None => self.conv,
                },
                0.0,
                self.gradr.get(k).copied().unwrap_or(1.0),
            );
            let (dmo, dmi) = (self.dm[k - 1], self.dm[k]);
            out.d[k] = fo.d_mix.val();
            out.vc[k] = fo.v_c.val();
            out.gradr[k] = fo.grad_rad.val();
            out.grada[k] = dmi / (dmo + dmi) * o.grad_ad.val()
                + dmo / (dmo + dmi) * i.grad_ad.val();
        }
        Ok(())
    }
}
