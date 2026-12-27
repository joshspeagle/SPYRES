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

use std::sync::Arc;

use rayon::prelude::*;

use spyres_next_engine::state::{Derived, State};
use spyres_next_eos::FastEos;
use spyres_next_micro::{finish_zone, OracleKap};
use spyres_next_num::{MathPolicy, Plain, Real};

use crate::consts::G;
use crate::ledoux_term::I_LN_PGAS;
use crate::mlt::{Convection, MixClass, MltOption};
use crate::physics::{face_mixing, Cell, CellData};
use crate::predictive_trial::solve_pgas_t;
use crate::premix::PremixCells;

/// Index of the mean molecular weight in the EOS results (`i_mu`).
const I_MU: usize = 3;

/// Fewest cells a parallel task of an update takes.
const MIN_CELLS_PER_TASK: usize = 8;

/// One cell's microphysics after an update.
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
    /// `ln P_gas` of each cell at the start state.
    target: Vec<f64>,
    /// Current density and mass fractions (cell-major).
    ln_rho: Vec<f64>,
    xa: Vec<f64>,
    cells: Vec<CellState<P>>,
    /// Face class (convective), convective velocity (cm s^-1) and mixing
    /// length (cm).
    conv_f: Vec<bool>,
    vc: Vec<f64>,
    ml: Vec<f64>,
    conv: Convection,
    /// Alpha per face (empty: `conv.alpha` at every face).
    alpha: Vec<f64>,
    eos: Arc<FastEos>,
    kap: OracleKap,
    /// Largest `|ln P_gas - target|` left by an updated cell.
    pub max_residual: f64,
}

/// A cell's mixed state, its `ln rho` and its `ln Pgas` residual, or why
/// it could not be made.
type Made<P> = Result<(CellState<P>, f64, f64), String>;

/// What [`LabPremix`] keeps for a restore.
pub struct LabSaved<P: MathPolicy> {
    kc_t: usize,
    ln_rho: Vec<f64>,
    xa: Vec<f64>,
    cells: Vec<CellState<P>>,
    conv_f: Vec<bool>,
    vc: Vec<f64>,
    ml: Vec<f64>,
}

impl<P: MathPolicy> LabPremix<P> {
    /// The cells of `state` with its microphysics `derived`, the faces
    /// classed with the composition term `glc[k]` (empty: zero) and alpha
    /// `alpha[k]` (empty: `conv.alpha`).
    ///
    /// # Errors
    ///
    /// Under time-dependent convection, or on a failure of the EOS at the
    /// start state.
    pub fn new(
        state: &State,
        derived: &Derived,
        conv: Convection,
        alpha: Vec<f64>,
        glc: &[f64],
        eos: Arc<FastEos>,
        kap: OracleKap,
    ) -> Result<Self, String> {
        if matches!(conv.option, MltOption::Tdc(_)) {
            return Err(
                "conv_premix with time-dependent convection is not supported"
                    .to_owned(),
            );
        }
        let nz = state.n_zones();
        let sp = state.x.n_species();
        let data = CellData {
            trial: state,
            derived,
            net: None,
        };
        let xa: Vec<f64> = (0..nz)
            .flat_map(|k| (0..sp).map(move |s| (s, k)))
            .map(|(s, k)| state.x.get(s, k))
            .collect();
        let start: Vec<Result<(f64, f64), String>> = (0..nz)
            .into_par_iter()
            .with_min_len(MIN_CELLS_PER_TASK)
            .map(|k| {
                let r = eos
                    .eval_zone(
                        state.ln_rho[k],
                        state.ln_t[k],
                        &xa[k * sp..(k + 1) * sp],
                        k,
                    )
                    .map_err(|e| format!("premix start EOS, cell {k}: {e}"))?;
                Ok((r.res[I_LN_PGAS], r.res[I_MU]))
            })
            .collect();
        let mut target = Vec::with_capacity(nz);
        let mut cells = Vec::with_capacity(nz);
        for (k, s) in start.into_iter().enumerate() {
            let (lnp, mu) = s?;
            target.push(lnp);
            cells.push(CellState {
                cell: data.plain::<P>(k),
                mu,
            });
        }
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
            target,
            ln_rho: state.ln_rho.clone(),
            xa,
            cells,
            conv_f: vec![false; nz],
            vc: vec![0.0; nz],
            ml: vec![0.0; nz],
            conv,
            alpha,
            eos,
            kap,
            max_residual: 0.0,
        };
        for k in 1..nz {
            p.face(k, glc.get(k).copied().unwrap_or(0.0));
        }
        Ok(p)
    }

    /// Classes face `k` from its two cells with the composition term
    /// `glc`.
    fn face(&mut self, k: usize, glc: f64) {
        let conv = match self.alpha.get(k) {
            Some(&alpha) => Convection { alpha, ..self.conv },
            None => self.conv,
        };
        let (_, fo, class) = face_mixing(
            &self.cells[k - 1].cell,
            &self.cells[k].cell,
            self.dm[k - 1],
            self.dm[k],
            self.m[k],
            conv,
            glc,
            1.0,
        );
        let c = class == MixClass::Convective;
        self.conv_f[k] = c;
        self.vc[k] = fo.v_c.val();
        self.ml[k] = if c { conv.alpha * fo.h_p.val() } else { 0.0 };
    }

    /// Cell `k` at mass fractions `xa`: its density at the start gas
    /// pressure, then its EOS and opacity there.
    fn mixed_cell(
        &self,
        k: usize,
        xa: &[f64],
    ) -> Result<(CellState<P>, f64, f64), String> {
        let c = |v: f64| Plain::<P>::new(v);
        let (ln_rho, r, res) = solve_pgas_t(
            &self.eos,
            self.target[k],
            self.ln_t[k],
            xa,
            self.ln_rho[k],
            k,
        )?;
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
    fn mu(&self, k: usize) -> f64 {
        self.cells[k].mu
    }
    fn convective(&self, k: usize) -> bool {
        self.conv_f[k]
    }
    fn vc(&self, k: usize) -> f64 {
        self.vc[k]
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

    // rayon's inclusive ranges take no `with_min_len`.
    #[allow(clippy::range_plus_one)]
    fn update(&mut self, kc_t: usize, kc_b: usize) -> Result<(), String> {
        let sp = self.species;
        let this = &*self;
        let made: Vec<Made<P>> = (kc_t..kc_b + 1)
            .into_par_iter()
            .with_min_len(MIN_CELLS_PER_TASK)
            .map(|k| this.mixed_cell(k, &this.xa[k * sp..(k + 1) * sp]))
            .collect();
        for (k, d) in (kc_t..kc_b + 1).zip(made) {
            let (cell, ln_rho, res) = d?;
            if res > self.max_residual {
                self.max_residual = res;
            }
            self.cells[k] = cell;
            self.ln_rho[k] = ln_rho;
        }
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
            cells: self.cells[kc_t..=kc_b].to_vec(),
            conv_f: self.conv_f[kc_t + 1..=kc_b].to_vec(),
            vc: self.vc[kc_t + 1..=kc_b].to_vec(),
            ml: self.ml[kc_t + 1..=kc_b].to_vec(),
        }
    }

    fn restore(&mut self, s: &LabSaved<P>) {
        let sp = self.species;
        let (lo, n) = (s.kc_t, s.ln_rho.len());
        self.ln_rho[lo..lo + n].copy_from_slice(&s.ln_rho);
        self.xa[lo * sp..(lo + n) * sp].copy_from_slice(&s.xa);
        self.cells[lo..lo + n].clone_from_slice(&s.cells);
        self.conv_f[lo + 1..lo + n].copy_from_slice(&s.conv_f);
        self.vc[lo + 1..lo + n].copy_from_slice(&s.vc);
        self.ml[lo + 1..lo + n].copy_from_slice(&s.ml);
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

/// What one premixing stage did, and its wall time (s).
pub type PremixOutcome = (crate::premix::PremixReport, f64);

impl PremixStage {
    /// Premixes the trial `state` (microphysics `derived`) over the step
    /// `dt` (s) with convection `conv`, per-face alpha `alpha` (empty:
    /// `conv.alpha`) and the faces first classed with the composition term
    /// `glc` (empty: zero): writes the mixed cells' mass fractions and
    /// density into `state` and returns MESA's `eps_pre_mix` per cell
    /// (erg g^-1 s^-1; empty when no cell was absorbed).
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
        dt: f64,
    ) -> Result<(Vec<f64>, PremixOutcome), String> {
        if let Some(why) = &self.refused {
            return Err(format!("conv_premix refused: {why}"));
        }
        let eos = self.eos.clone().ok_or_else(|| {
            "conv_premix: its EOS could not be built".to_owned()
        })?;
        let t0 = std::time::Instant::now();
        let mut cells = LabPremix::<P>::new(
            state,
            derived,
            conv,
            alpha,
            glc,
            eos,
            self.kap.clone(),
        )?;
        let e0 = cells.energy();
        let rep = crate::premix::conv_premix(&mut cells)?;
        let mut eps = Vec::new();
        if rep.absorbed > 0 {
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
        Ok((eps, (rep, t0.elapsed().as_secs_f64())))
    }
}
