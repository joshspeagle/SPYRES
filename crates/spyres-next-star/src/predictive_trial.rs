// SPDX-License-Identifier: GPL-3.0-or-later
//! The trial coefficients of MESA's predictive mixing with this crate's
//! microphysics (`#2225`, P3b; `eval_mixing_coeffs`,
//! `star/private/predictive_mix.f90:670-859`), and the inputs the search
//! reads from a state: the network rates of the start state and the
//! settings it runs under ([`PredictiveMixing`]).
//!
//! A trial mixes cells `k_top..=k_bot` to one composition at their own gas
//! pressure and temperature: the density is found by Newton's method on
//! `ln P_gas(ln rho)` to round-off (MESA's `solve_eos_given_PgasT` stops
//! at `1e-8` in `log rho`), then the opacity of the mixed cell and the
//! mixing-length coefficients of the faces inside the zone with the
//! composition term zero, as [`crate::physics::face_mixing`] makes them.

use std::sync::Arc;

use spyres_next_engine::error::EngineError;
use spyres_next_engine::state::{Derived, SpeciesMajor, State};
use spyres_next_eos::FastEos;
use spyres_next_micro::{finish_zone, OracleKap};
use spyres_next_net::provider::ZoneNet;
use spyres_next_num::{MathPolicy, Plain, Real};

use crate::ledoux_term::I_LN_PGAS;
use crate::mixinfo::{ConvBoundaries, MixTable};
use crate::mixstages::mix_error;
use crate::mlt::Convection;
use crate::physics::{abar_zbar, face_masses, face_mixing, Cell, CellData};
use crate::predictive::{
    add_predictive_mixing, Outcome, Predictive, PredictiveCells, TrialFaces,
    TrialMix,
};
use crate::species::StarNetwork;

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
    /// Largest residual left in `ln P_gas` by a trial's density.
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
}

impl PredictiveMixing {
    /// Runs MESA's search on the table `t` with boundaries `b` of `state`
    /// (the start state of the try) over the step `dt`, with the face
    /// microphysics of `derived`, convection `conv` and species `(A, Z)`.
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
        species: &[(f64, f64)],
        dt: f64,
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
        let dxdt = start_rates::<P>(&self.net, state, species)?;
        let temp: Vec<f64> = state.ln_t.iter().map(|v| P::exp(*v)).collect();
        let cells = PredictiveCells {
            dm: &state.dm,
            xa: &xa,
            dxdt_nuc: &dxdt,
            species: sp,
            dt,
            t: &temp,
            lum: &state.lum,
            ledoux: matches!(conv.criterion, crate::mlt::Criterion::Ledoux(_)),
        };
        let mut trial =
            LabTrial::<P>::new(state, derived, conv, eos, self.kap.clone());
        let out =
            add_predictive_mixing(t, b, &self.settings, &cells, &mut trial)
                .map_err(mix_error)?;
        spyres_next_micro::timers::add(
            spyres_next_micro::timers::Slot::PredictiveTrials,
            trial.trials,
        );
        if crate::diag::enabled() {
            let mut r = format!("trials {}", trial.trials);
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
                max_residual: trial.max_residual,
            };
        }
        Ok(out)
    }
}

/// `dX/dt` of each species from the network at the cells of `state`
/// (cell-major), with mass numbers from `species`.
///
/// # Errors
///
/// When the network fails at a cell.
pub fn start_rates<P: MathPolicy>(
    net: &StarNetwork,
    state: &State,
    species: &[(f64, f64)],
) -> Result<Vec<f64>, EngineError> {
    let nz = state.n_zones();
    let sp = state.x.n_species();
    if species.len() != sp {
        return Err(mix_error(format!(
            "predictive mixing needs (A, Z) of each of the {sp} species ({} given)",
            species.len()
        )));
    }
    let mut ws = net.workspace();
    let mut zn = ZoneNet::default();
    let mut xs = SpeciesMajor::zeros(sp, 1);
    let mut x = vec![0.0; sp];
    let mut out = vec![0.0; nz * sp];
    for k in 0..nz {
        for (s, v) in x.iter_mut().enumerate() {
            *v = state.x.get(s, k);
            xs.set(s, 0, *v);
        }
        let (abar, zbar) = abar_zbar(&net.species, &xs, 0);
        net.eval_zone::<P>(
            &mut ws,
            &x,
            state.ln_rho[k],
            state.ln_t[k],
            abar,
            zbar,
            &mut zn,
        )
        .map_err(|e| {
            mix_error(format!(
                "predictive mixing: network at zone {k}: {}",
                e.0
            ))
        })?;
        for s in 0..sp {
            out[k * sp + s] = zn.dydt[s] * species[s].0;
        }
    }
    Ok(out)
}

/// Trial coefficients with this crate's EOS, opacity and mixing length.
pub struct LabTrial<P: MathPolicy> {
    cells: Vec<Cell<Plain<P>>>,
    /// `ln P_gas` of each cell at the start state (computed on first use).
    ln_pgas: Vec<Option<f64>>,
    ln_rho: Vec<f64>,
    ln_t: Vec<f64>,
    x: Vec<f64>,
    species: usize,
    dm: Vec<f64>,
    m: Vec<f64>,
    conv: Convection,
    eos: Arc<FastEos>,
    kap: OracleKap,
    /// Number of trials evaluated.
    pub trials: u64,
    /// Largest `|ln P_gas - target|` left by a trial's density.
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
        };
        Self {
            cells: (0..nz).map(|k| data.plain::<P>(k)).collect(),
            ln_pgas: vec![None; nz],
            ln_rho: state.ln_rho.clone(),
            ln_t: state.ln_t.clone(),
            x: (0..nz)
                .flat_map(|k| (0..sp).map(move |s| (s, k)))
                .map(|(s, k)| state.x.get(s, k))
                .collect(),
            species: sp,
            dm: state.dm.clone(),
            m: face_masses(&state.dm),
            conv,
            eos,
            kap,
            trials: 0,
            max_residual: 0.0,
        }
    }

    /// `ln P_gas` of cell `k` at the start state.
    fn target(&mut self, k: usize) -> Result<f64, String> {
        if let Some(v) = self.ln_pgas[k] {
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
        let v = r.res[I_LN_PGAS];
        self.ln_pgas[k] = Some(v);
        Ok(v)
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
    fn coeffs(
        &mut self,
        k_top: usize,
        k_bot: usize,
        xa: &[f64],
        out: &mut TrialFaces,
    ) -> Result<(), String> {
        self.trials += 1;
        let c = |v: f64| Plain::<P>::new(v);
        let mut cells: Vec<Cell<Plain<P>>> =
            Vec::with_capacity(k_bot - k_top + 1);
        for k in k_top..=k_bot {
            let target = self.target(k)?;
            let (ln_rho, r, res) = solve_pgas_t(
                &self.eos,
                target,
                self.ln_t[k],
                xa,
                self.ln_rho[k],
                k,
            )?;
            if res > self.max_residual {
                self.max_residual = res;
            }
            let (f, side) = finish_zone(&r, ln_rho, self.ln_t[k], xa);
            let kap = self
                .kap
                .zone(xa, ln_rho, self.ln_t[k], side.lnfree_e, side.eta, k)
                .map_err(|e| e.to_string())?;
            let base = &self.cells[k];
            // MESA writes the trial's `lnd` but not `rho`, and the
            // mixing length reads the face density from `rho`
            // (`predictive_mix.f90:744-760`, `turb_support.f90:166`,
            // `star_utils.f90:3785-3796`; the `rho_face` it sets at
            // `predictive_mix.f90:794-798` is not read there): the trial's
            // coefficients use the start state's density with the mixed
            // cell's `Cp`, `chi_T / chi_rho`, `grad_ad` and opacity.
            cells.push(Cell {
                ln_rho: base.ln_rho,
                ln_t: base.ln_t,
                ln_p: c(f[0][0]),
                e: c(f[1][0]),
                grad_ad: c(f[3][0]),
                cp: c(f[4][0]),
                delta: c(f[8][0]),
                kap: c(kap[0]),
                eps: base.eps,
                ln_r: base.ln_r,
                lum: base.lum,
            });
        }
        for k in k_top + 1..=k_bot {
            let (o, i) = (&cells[k - 1 - k_top], &cells[k - k_top]);
            let (_, fo, _) = face_mixing(
                o,
                i,
                self.dm[k - 1],
                self.dm[k],
                self.m[k],
                self.conv,
                0.0,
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
