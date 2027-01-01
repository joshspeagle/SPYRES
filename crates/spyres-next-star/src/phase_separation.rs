// SPDX-License-Identifier: GPL-3.0-or-later
//! Phase separation on crystallisation in a white dwarf (`#2225`): MESA's
//! `do_phase_separation` (`star/private/phase_separation.f90:38-267`), run
//! after the step's premixing and before its mixing and diffusion
//! (`evolve.f90:622-630`).
//!
//! Each cell that froze since the last step, from the old boundary of the
//! crystal core outward, takes the heavier species' enrichment of the
//! Blouin et al. (2021a, b) phase diagrams (`'CO'` or `'ONe'`), the cell
//! above takes the light species that releases, and the liquid above is
//! mixed outward until it is stable again (Ledoux with the unsmoothed
//! `B`, or the mean molecular weight). Cells keep their temperature and
//! gas pressure, their density found at fixed `P_gas` and `T` with
//! `Skye`'s ion offsets off, as MESA does for the whole operator.
//!
//! The phase is the run's own equation of state's (`Skye`'s smooth phase
//! form when that is the run's), read from the same EOS with the ion
//! offsets off, which change neither the pressure nor the phase.
//!
//! MESA re-solves every cell from the moved one to the centre after each
//! move (`update_model_`, `:333-398`); here a cell is solved when its
//! value is read and its mass fractions changed since its last solve, and
//! a cell whose mass fractions never changed keeps the start state's
//! microphysics. The values read are those MESA reads. [`Report`] counts
//! the cell solves MESA's order makes beside the ones made here.
//!
//! Energy: MESA forms `eps_phase_separation`, the energy with ion offsets
//! off before less that after, over the step (`:110-137`), adds it to the
//! energy equation's sources (`hydro_energy.f90:261-262`) and starts the
//! equation from the state after the operator (`energy_start`,
//! `lnd_start` and `xa_start`, `struct_burn_mix.f90:302`). The engine's
//! energy equation keeps the start state's energy and density, so the
//! source it takes adds back what those hold of the operator's change:
//! `eps_phase_separation + (e_after - e_before) / dt` with the run's
//! energies (which leaves the change of the ion-offset energy), plus, in
//! the local-work form, `P (1/rho_after - 1/rho_before) / dt` with the
//! start pressure, which the operator keeps (the form's work takes the
//! end-of-step or time-centred pressure, so `(P_work - P) (1/rho_after -
//! 1/rho_before) / dt` remains: second order in the step). With heating
//! off, the same without `eps_phase_separation`.
//!
//! No-mixing rules ([`PhaseSeparation::mask`]): MESA's mixing-length step
//! makes a face `no_mixing` with `gradT = gradr` where the cell below is
//! solid (`phase > 0.5` with `mu > 1.7`) or inside the crystal core's
//! boundary plus its pad, and where it lies inside the mass phase
//! separation mixed this step (`turb_info.f90:143-159`). Departure from
//! MESA (#2415): the mask is formed once per try, on the state the operator
//! leaves, and held through the structure solve and the mixing, where MESA
//! re-reads `phase` and `mu` at each solver iteration's state; a cell
//! that crosses `phase = 0.5` inside a step changes its face at the next
//! try instead.

use std::sync::Arc;

use rayon::prelude::*;

use spyres_eos::{I_CHI_T, I_LN_PGAS, I_MU, I_PHASE};
use spyres_next_engine::state::{Derived, State};
use spyres_next_eos::{FastEos, ZoneEos};
use spyres_next_micro::{finish_zone, FinishedZone, OracleKap};
use spyres_next_num::{MathPolicy, Plain, Real};

use crate::ledoux::{brunt_b_face, BruntIn};
use crate::mlt::Convection;
use crate::physics::{face_mixing_with, Cell, CellData};

/// MESA's `eos_phase_boundary` (`phase_separation.f90:34`): a cell is
/// solid above it.
pub const EOS_PHASE_BOUNDARY: f64 = 0.9;

/// Most Newton iterations of the density search at fixed `P_gas`.
const MAX_NEWTON: usize = 50;

/// Fewest cells a parallel task of the first phase scan takes.
const MIN_CELLS_PER_TASK: usize = 16;

/// The phase diagram (`phase_separation_option`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Diagram {
    /// Carbon and oxygen (Blouin, Daligault & Saumon 2021a).
    Co,
    /// Oxygen and neon (Blouin & Daligault 2021b).
    ONe,
}

/// The case's phase separation controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseSeparationSettings {
    /// `phase_separation_option`.
    pub diagram: Diagram,
    /// `do_phase_separation_heating`.
    pub heating: bool,
    /// `phase_separation_mixing_use_brunt`.
    pub use_brunt: bool,
    /// `min_dq`, for the boundary's pad (`phase_separation.f90:100`).
    pub min_dq: f64,
    /// MESA's no-mixing rules of the crystal core and the mixed region
    /// ([`PhaseSeparation::mask`]), which MESA always applies; off here
    /// unless set.
    pub mask_faces: bool,
}

/// The phase above which a cell counts as solid for the no-mixing rule
/// (`turb_info.f90:144`).
const SOLID_PHASE: f64 = 0.5;

/// The mean molecular weight above which that rule reads the phase, so
/// that only carbon and oxygen or heavier material is held
/// (`turb_info.f90:144-148`).
const SOLID_MIN_MU: f64 = 1.7;

/// What one call did.
#[derive(Debug, Clone, Copy, Default)]
pub struct Report {
    /// Cells moved (frozen and enriched).
    pub moved: usize,
    /// Cells of the largest outward mixing.
    pub mixed: usize,
    /// Cell solves at fixed `P_gas` made here.
    pub solves: usize,
    /// Cell solves at fixed `P_gas` MESA's order makes
    /// (`update_model_` over its ranges).
    pub mesa_solves: usize,
    /// EOS calls, of the solves, the start state's cells read and `B`.
    pub eos_calls: usize,
    /// Opacity calls.
    pub kap_calls: usize,
    /// The crystal core's boundary mass after the call (g).
    pub boundary_mass: f64,
    /// MESA's `eps_phase_separation` summed over the cells times the
    /// step (erg).
    pub energy: f64,
}

/// Blouin et al. (2021a) oxygen enrichment of the solid in a carbon and
/// oxygen mixture of oxygen mass fraction `x_in`
/// (`phase_separation.f90:269-299`).
#[must_use]
pub fn blouin_delta_xo(x_in: f64) -> f64 {
    let mut xo = (x_in / 16.0) / (x_in / 16.0 + (1.0 - x_in) / 12.0);
    let (a0, a1, a2, a3, a4, a5) = (
        0.0, -0.311_540, 2.114_743, -1.661_095, -1.406_005, 1.263_897,
    );
    let dxo = a0
        + a1 * xo
        + a2 * xo * xo
        + a3 * xo * xo * xo
        + a4 * xo * xo * xo * xo
        + a5 * xo * xo * xo * xo * xo;
    xo += dxo;
    let x_new = 16.0 * xo / (16.0 * xo + 12.0 * (1.0 - xo));
    x_new - x_in
}

/// Blouin et al. (2021b) neon enrichment of the solid in an oxygen and
/// neon mixture of neon mass fraction `x_in`
/// (`phase_separation.f90:301-331`).
#[must_use]
pub fn blouin_delta_xne(x_in: f64) -> f64 {
    let mut xne = (x_in / 20.0) / (x_in / 20.0 + (1.0 - x_in) / 16.0);
    let (a0, a1, a2, a3, a4, a5) =
        (0.0, -0.120_299, 1.304_399, -1.722_625, 0.393_996, 0.144_529);
    let dxne = a0
        + a1 * xne
        + a2 * xne * xne
        + a3 * xne * xne * xne
        + a4 * xne * xne * xne * xne
        + a5 * xne * xne * xne * xne * xne;
    xne += dxne;
    let x_new = 20.0 * xne / (20.0 * xne + 16.0 * (1.0 - xne));
    x_new - x_in
}

/// The operator, with the crystal core's boundary it carries between
/// steps.
#[derive(Debug, Clone)]
pub struct PhaseSeparation {
    /// The controls.
    pub settings: PhaseSeparationSettings,
    /// State indices of the light and heavy species of the diagram.
    pub pair: (usize, usize),
    /// The run's EOS with `Skye`'s ion offsets off.
    eos: Arc<FastEos>,
    /// The run's EOS.
    eos_run: Arc<FastEos>,
    kap: Arc<OracleKap>,
    /// MESA's `crystal_core_boundary_mass` of the accepted state (g;
    /// `-1`: none yet).
    pub boundary_accepted: f64,
    /// The same after this try's call.
    boundary_try: f64,
    /// MESA's `phase_sep_mixing_mass` of this try (g; `-1`: none).
    pub mixing_mass: f64,
    /// The try's no-mixing mask per face (empty: off;
    /// [`PhaseSeparation::mask`]).
    mask: Vec<i8>,
    /// The energy equation's source of this try per cell
    /// (erg g^-1 s^-1; empty: none).
    eps: Vec<f64>,
    /// MESA's `eps_phase_separation` of this try per cell
    /// (erg g^-1 s^-1; empty: none).
    pub eps_mesa: Vec<f64>,
    /// The last call's report.
    pub last: Option<Report>,
    /// Whether the energy equation is in the local-work form
    /// (`-(e - e_start)/dt - P (1/rho - 1/rho_start)/dt`): the source then
    /// gives back the operator's work at the start pressure.
    pub local_work: bool,
}

impl PhaseSeparation {
    /// The operator with the run's EOS `eos_run` and opacity `kap`, the
    /// species `pair` (light, heavy), and the boundary mass of the start
    /// model (`-1`: none).
    ///
    /// # Errors
    ///
    /// When the EOS with the ion offsets off cannot be built.
    pub fn new(
        settings: PhaseSeparationSettings,
        pair: (usize, usize),
        eos_run: Arc<FastEos>,
        kap: OracleKap,
        boundary: f64,
    ) -> Result<Self, String> {
        let eos = Arc::new(
            eos_run.with_ion_offsets(false).map_err(|e| e.to_string())?,
        );
        Ok(Self {
            settings,
            pair,
            eos,
            eos_run,
            kap: Arc::new(kap),
            boundary_accepted: boundary,
            boundary_try: boundary,
            mixing_mass: -1.0,
            mask: Vec::new(),
            eps: Vec::new(),
            eps_mesa: Vec::new(),
            last: None,
            local_work: false,
        })
    }

    /// The source of this try for the energy equation (empty: none).
    #[must_use]
    pub fn eps(&self) -> &[f64] {
        &self.eps
    }

    /// The try's no-mixing mask per face, entry `k` for face `k` (0 the
    /// surface), as MESA's mixing type codes: `-1` (`crystallized`) where
    /// the cell below the face is solid (`phase > 0.5` with `mu > 1.7`) or
    /// the face lies inside the crystal core's boundary plus its pad, `10`
    /// (`phase_separation_mixing`) where it lies inside the mass this
    /// try's outward mixing reached, else `0` (`turb_info.f90:143-159`).
    /// Formed on the state the call leaves and held for the try, where
    /// MESA applies the rules at each solver iteration's state; empty when
    /// [`PhaseSeparationSettings::mask_faces`] is off.
    #[must_use]
    pub fn mask(&self) -> &[i8] {
        &self.mask
    }

    /// Takes the try's boundary as the accepted state's.
    pub fn accept(&mut self) {
        self.boundary_accepted = self.boundary_try;
        self.eps.clear();
    }

    /// Drops the try's results.
    pub fn reject(&mut self) {
        self.boundary_try = self.boundary_accepted;
        self.eps.clear();
    }

    /// Restores the accepted boundary from a snapshot.
    pub fn restore(&mut self, boundary: f64) {
        self.boundary_accepted = boundary;
        self.boundary_try = boundary;
        self.eps.clear();
    }

    /// One call on the trial `state` with `derived` fresh for it, over a
    /// step of `dt` (s), with the run's convection `conv` (for `gradr`).
    ///
    /// # Errors
    ///
    /// When the microphysics fails, or at the states where MESA reads
    /// outside its arrays (no liquid above the solid, or the operator
    /// reaching the surface; `#271`).
    pub fn run<P: MathPolicy>(
        &mut self,
        state: &mut State,
        derived: &Derived,
        conv: Convection,
        dt: f64,
    ) -> Result<Report, String> {
        self.boundary_try = self.boundary_accepted;
        self.mixing_mass = -1.0;
        self.mask.clear();
        self.eps.clear();
        self.eps_mesa.clear();
        let (eos, kap) = (Arc::clone(&self.eos), Arc::clone(&self.kap));
        let mut w = Work::<P>::new(state, derived, &eos, &kap, conv);
        let mut r = self.separate(&mut w, state, derived, dt)?;
        if self.settings.mask_faces {
            let core = self.boundary_try + self.settings.min_dq * w.m[0] * 0.5;
            let outside = (0..w.m.len()).filter(|&k| core <= w.m[k]).collect();
            w.prefill(&eos, outside)?;
            self.mask = w.mask(core, self.mixing_mass)?;
            r.eos_calls = w.eos_calls;
        }
        self.last = Some(r);
        Ok(r)
    }

    /// The operator's moves and mixing on `w`, written to `state`.
    #[allow(clippy::too_many_lines)]
    fn separate<P: MathPolicy>(
        &mut self,
        w: &mut Work<'_, P>,
        state: &mut State,
        derived: &Derived,
        dt: f64,
    ) -> Result<Report, String> {
        let nz = state.n_zones();
        let mut report = Report::default();
        let done = |w: &Work<'_, P>, mut r: Report, b: f64| {
            r.solves = w.solves;
            r.eos_calls = w.eos_calls;
            r.kap_calls = w.kap_calls;
            r.mesa_solves = w.mesa_solves;
            r.boundary_mass = b;
            r
        };
        // MESA reads the centre's phase from the step's EOS
        // (`phase_separation.f90:69-72`).
        if w.phase(nz - 1)? < EOS_PHASE_BOUNDARY {
            self.boundary_try = 0.0;
            return Ok(done(w, report, 0.0));
        }
        // The liquid-solid boundary from the centre (`:78-85`).
        let mut k_bound = None;
        for k in (1..nz).rev() {
            if w.phase(k - 1)? <= EOS_PHASE_BOUNDARY
                && w.phase(k)? > EOS_PHASE_BOUNDARY
            {
                k_bound = Some(k);
                break;
            }
        }
        let k_bound = k_bound.ok_or_else(|| {
            "phase separation: no liquid above the solid; MESA reads outside its arrays here (#271)".to_owned()
        })?;
        let (il, ih) = self.pair;
        let sp = w.sp;
        let x_light = w.x[k_bound * sp + il];
        let x_heavy = w.x[k_bound * sp + ih];
        let floor = match self.settings.diagram {
            Diagram::Co => 0.9,
            Diagram::ONe => 0.8,
        };
        // `:90-93`: no change and the boundary kept.
        if x_heavy + x_light < floor {
            return Ok(done(w, report, self.boundary_try));
        }
        // The first cell outside the old boundary (`:100-106`).
        let pad = self.settings.min_dq * w.m[0] * 0.5;
        let kstart = (0..nz)
            .rev()
            .find(|&k| w.m[k] > self.boundary_try + pad)
            .ok_or_else(|| {
                "phase separation: no cell outside the crystal core's boundary (#271)"
                    .to_owned()
            })?;
        // `update_model_(1, nz)` before (`:112`).
        w.mesa_solves += nz;
        for k in (0..=kstart).rev() {
            if w.phase(k)? <= EOS_PHASE_BOUNDARY {
                if k + 1 >= nz {
                    return Err("phase separation: the centre's phase is at the boundary; MESA reads m(nz+1) here (#271)".to_owned());
                }
                self.boundary_try = w.m[k + 1];
                break;
            }
            if k == 0 {
                return Err("phase separation: the whole star is solid; MESA reads outside its arrays here (#271)".to_owned());
            }
            w.move_one_zone(k, self.pair, self.settings.diagram)?;
            report.moved += 1;
            let mixed = w.mix_outward(
                k - 1,
                self.settings.use_brunt,
                &mut self.mixing_mass,
            )?;
            report.mixed = report.mixed.max(mixed);
        }
        // `update_model_(1, nz)` after (`:132`).
        w.mesa_solves += nz;
        let (eps, eps_mesa, energy) = w.finish(
            state,
            derived,
            &self.eos_run,
            dt,
            self.settings.heating,
            self.local_work,
        )?;
        report.energy = energy;
        self.eps = eps;
        self.eps_mesa = eps_mesa;
        Ok(done(w, report, self.boundary_try))
    }
}

/// The start state's values of one cell, from the EOS with the ion
/// offsets off at its density.
#[derive(Debug, Clone, Copy)]
struct Pre {
    /// `ln P_gas`, the target of every later solve.
    target: f64,
    phase: f64,
    mu: f64,
    /// Specific energy (erg g^-1).
    e: f64,
}

/// A changed cell solved at its current mass fractions.
#[derive(Clone)]
struct Now<P: MathPolicy> {
    ln_rho: f64,
    zone: ZoneEos,
    fin: FinishedZone,
    /// With its opacity, once read.
    cell: Option<Cell<Plain<P>>>,
}

/// One call's cells.
struct Work<'a, P: MathPolicy> {
    sp: usize,
    dm: Vec<f64>,
    dm_bar: Vec<f64>,
    m: Vec<f64>,
    r: Vec<f64>,
    ln_t: Vec<f64>,
    ln_rho0: Vec<f64>,
    /// Mass fractions, cell-major: start and current.
    x0: Vec<f64>,
    x: Vec<f64>,
    /// The start state's cells (the run's microphysics).
    base: Vec<Cell<Plain<P>>>,
    pre: Vec<Option<Pre>>,
    now: Vec<Option<Now<P>>>,
    /// Whether the mass fractions differ from the start, and from the
    /// last solve.
    changed: Vec<bool>,
    stale: Vec<bool>,
    /// Cell values `B` reads: `T`, `rho`, `chi_T`, `P` and `ln P`.
    t: Vec<f64>,
    rho: Vec<f64>,
    chi_t: Vec<f64>,
    peos: Vec<f64>,
    ln_peos: Vec<f64>,
    eos: &'a FastEos,
    kap: &'a OracleKap,
    conv: Convection,
    solves: usize,
    mesa_solves: usize,
    eos_calls: usize,
    kap_calls: usize,
}

impl<'a, P: MathPolicy> Work<'a, P> {
    fn new(
        state: &State,
        derived: &Derived,
        eos: &'a FastEos,
        kap: &'a OracleKap,
        conv: Convection,
    ) -> Self {
        let nz = state.n_zones();
        let sp = state.x.n_species();
        let data = CellData {
            trial: state,
            derived,
            net: None,
            eps_neu_start: None,
        };
        let base: Vec<Cell<Plain<P>>> =
            (0..nz).map(|k| data.plain::<P>(k)).collect();
        let x: Vec<f64> = (0..nz)
            .flat_map(|k| (0..sp).map(move |s| (s, k)))
            .map(|(s, k)| state.x.get(s, k))
            .collect();
        let m = crate::rotation::enclosed_masses(state);
        let r = state.ln_r.iter().map(|&l| P::exp(l)).collect();
        let mut dm_bar = vec![0.0; nz];
        for k in 1..nz {
            dm_bar[k] = 0.5 * (state.dm[k - 1] + state.dm[k]);
        }
        Self {
            sp,
            dm: state.dm.clone(),
            dm_bar,
            m,
            r,
            ln_t: state.ln_t.clone(),
            ln_rho0: state.ln_rho.clone(),
            x0: x.clone(),
            x,
            t: base.iter().map(|c| P::exp(c.ln_t.val())).collect(),
            rho: base.iter().map(|c| P::exp(c.ln_rho.val())).collect(),
            chi_t: base.iter().map(|c| c.chi_t.val()).collect(),
            peos: base.iter().map(|c| P::exp(c.ln_p.val())).collect(),
            ln_peos: base.iter().map(|c| c.ln_p.val()).collect(),
            base,
            pre: vec![None; nz],
            now: vec![None; nz],
            changed: vec![false; nz],
            stale: vec![false; nz],
            eos,
            kap,
            conv,
            solves: 0,
            mesa_solves: 0,
            eos_calls: 0,
            kap_calls: 0,
        }
    }

    fn xa(&self, k: usize) -> &[f64] {
        &self.x[k * self.sp..(k + 1) * self.sp]
    }

    /// The no-mixing mask ([`PhaseSeparation::mask`]) with `core` the
    /// crystal core's boundary plus its pad and `mixed` the mass the
    /// outward mixing reached (g). The mass rule is read first, so the
    /// phase is read only outside the core and the mean molecular weight
    /// only where the phase passes; the codes are MESA's
    /// (`turb_info.f90:143-159`).
    fn mask(&mut self, core: f64, mixed: f64) -> Result<Vec<i8>, String> {
        let nz = self.m.len();
        let mut out = vec![0_i8; nz];
        for (k, code) in out.iter_mut().enumerate() {
            let solid = core > self.m[k]
                || (self.phase(k)? > SOLID_PHASE && self.mu(k)? > SOLID_MIN_MU);
            if solid {
                *code = -1;
            } else if self.m[k] <= mixed {
                *code = 10;
            }
        }
        Ok(out)
    }

    /// The start state's values of cell `k`.
    fn pre(&mut self, k: usize) -> Result<Pre, String> {
        if let Some(p) = self.pre[k] {
            return Ok(p);
        }
        let sp = self.sp;
        let p = pre_of(
            self.eos,
            self.ln_rho0[k],
            self.ln_t[k],
            &self.x0[k * sp..(k + 1) * sp],
            k,
        )?;
        self.eos_calls += 1;
        self.pre[k] = Some(p);
        Ok(p)
    }

    /// Reads the start state's values of the unchanged cells `cells` not
    /// read yet, over the thread pool; each cell is evaluated on its own,
    /// so the values do not depend on the thread count.
    fn prefill(
        &mut self,
        eos: &Arc<FastEos>,
        cells: Vec<usize>,
    ) -> Result<(), String> {
        const CHUNK: usize = 32;
        let cells: Vec<usize> = cells
            .into_iter()
            .filter(|&k| self.pre[k].is_none() && !self.changed[k])
            .collect();
        if cells.is_empty() {
            return Ok(());
        }
        let sp = self.sp;
        let inputs: Vec<(usize, f64, f64, Vec<f64>)> = cells
            .iter()
            .map(|&k| {
                (
                    k,
                    self.ln_rho0[k],
                    self.ln_t[k],
                    self.x0[k * sp..(k + 1) * sp].to_vec(),
                )
            })
            .collect();
        let n = inputs.len();
        let inputs = Arc::new(inputs);
        let eos = Arc::clone(eos);
        let pool = spyres_next_micro::pool::global();
        let chunks = spyres_next_micro::pool::map_chunks(
            pool,
            n.div_ceil(CHUNK),
            move |c| {
                inputs[c * CHUNK..((c + 1) * CHUNK).min(n)]
                    .iter()
                    .map(|(k, ln_rho, ln_t, xa)| {
                        pre_of(&eos, *ln_rho, *ln_t, xa, *k).map(|p| (*k, p))
                    })
                    .collect::<Vec<_>>()
            },
        );
        for r in chunks.into_iter().flatten() {
            let (k, p) = r?;
            self.pre[k] = Some(p);
        }
        self.eos_calls += n;
        Ok(())
    }

    /// Solves cell `k` at its current mass fractions if they changed
    /// since its last solve.
    fn solve(&mut self, k: usize) -> Result<(), String> {
        if !self.stale[k] {
            return Ok(());
        }
        let target = self.pre(k)?.target;
        let guess = self.now[k].as_ref().map_or(self.ln_rho0[k], |n| n.ln_rho);
        let ln_t = self.ln_t[k];
        let (ln_rho, zone, calls) =
            solve_pgas_t(self.eos, target, ln_t, self.xa(k), guess, k)?;
        self.eos_calls += calls;
        self.solves += 1;
        let fin = finish_zone(&zone, ln_rho, ln_t, self.xa(k));
        self.rho[k] = P::exp(ln_rho);
        self.chi_t[k] = zone.res[I_CHI_T];
        self.ln_peos[k] = fin.0[0][0];
        self.peos[k] = P::exp(fin.0[0][0]);
        self.now[k] = Some(Now {
            ln_rho,
            zone,
            fin,
            cell: None,
        });
        self.stale[k] = false;
        Ok(())
    }

    fn phase(&mut self, k: usize) -> Result<f64, String> {
        if !self.changed[k] {
            return Ok(self.pre(k)?.phase);
        }
        self.solve(k)?;
        Ok(self.now[k]
            .as_ref()
            .map_or(f64::NAN, |n| n.zone.res[I_PHASE]))
    }

    /// The mean molecular weight of cell `k`.
    ///
    /// # Errors
    ///
    /// Where the EOS took the combined `FreeEOS` table, whose route does
    /// not fill it.
    fn mu(&mut self, k: usize) -> Result<f64, String> {
        let mu = if self.changed[k] {
            self.solve(k)?;
            self.now[k].as_ref().map_or(f64::NAN, |n| mu_of(&n.zone))
        } else {
            self.pre(k)?.mu
        };
        if mu.is_nan() {
            return Err(format!(
                "phase separation: cell {k}'s mean molecular weight is not given on the FreeEOS table route"
            ));
        }
        Ok(mu)
    }

    /// Cell `k` with its opacity: the start state's when unchanged.
    fn cell(&mut self, k: usize) -> Result<Cell<Plain<P>>, String> {
        if !self.changed[k] {
            return Ok(self.base[k]);
        }
        self.solve(k)?;
        let ln_t = self.ln_t[k];
        let sp = self.sp;
        let base = &self.base[k];
        let Some(n) = self.now[k].as_mut() else {
            return Err(format!("phase separation: cell {k} not solved"));
        };
        if let Some(c) = &n.cell {
            return Ok(*c);
        }
        let xa = &self.x[k * sp..(k + 1) * sp];
        let (f, side) = &n.fin;
        let kap = self
            .kap
            .zone(xa, n.ln_rho, ln_t, side.lnfree_e, side.eta, k)
            .map_err(|e| format!("phase separation opacity, cell {k}: {e}"))?;
        self.kap_calls += 1;
        let c = |v: f64| Plain::<P>::new(v);
        let cell = Cell {
            ln_rho: c(n.ln_rho),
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
        n.cell = Some(cell);
        Ok(cell)
    }

    /// Marks cell `k`'s mass fractions as changed, reading its start
    /// values first.
    fn touch(&mut self, k: usize) -> Result<(), String> {
        self.pre(k)?;
        self.changed[k] = true;
        self.stale[k] = true;
        Ok(())
    }

    /// `move_one_zone` (`phase_separation.f90:145-208`): cell `k` takes the
    /// diagram's enrichment of the heavy species, cell `k - 1` the light
    /// species released, by mass.
    fn move_one_zone(
        &mut self,
        k: usize,
        (il, ih): (usize, usize),
        diagram: Diagram,
    ) -> Result<(), String> {
        let sp = self.sp;
        self.touch(k)?;
        self.touch(k - 1)?;
        let xfac = self.x[k * sp + ih] + self.x[k * sp + il];
        let x_heavy = self.x[k * sp + ih] / xfac;
        let x_light = self.x[k * sp + il] / xfac;
        let dx_heavy = match diagram {
            Diagram::Co => blouin_delta_xo(x_heavy),
            Diagram::ONe => blouin_delta_xne(x_heavy),
        };
        self.x[k * sp + ih] = xfac * (x_heavy + dx_heavy);
        self.x[k * sp + il] = xfac * (x_light - dx_heavy);
        let dx_above = xfac * dx_heavy * self.dm[k] / self.dm[k - 1];
        let a = (k - 1) * sp;
        self.x[a + il] += dx_above;
        self.x[a + ih] -= dx_above;
        // `update_model_(k-1, nz, .true.)` (`:206`).
        self.mesa_solves += self.dm.len() - (k - 1);
        Ok(())
    }

    /// `mix_outward` (`phase_separation.f90:211-267`) from cell `kbot`
    /// with no fewest zones: cells `ktop..=kbot` are mixed to their mean
    /// for `ktop = kbot, kbot - 1, ...` until face `ktop` is stable.
    /// Returns the cells mixed.
    fn mix_outward(
        &mut self,
        kbot: usize,
        use_brunt: bool,
        mixing_mass: &mut f64,
    ) -> Result<usize, String> {
        let sp = self.sp;
        let mut avg = vec![0.0; sp];
        let mut last_ktop = kbot;
        for ktop in (0..=kbot).rev() {
            last_ktop = ktop;
            if self.m[ktop] > *mixing_mass {
                *mixing_mass = self.m[ktop];
            }
            let mut mass = 0.0;
            for &dm in &self.dm[ktop..=kbot] {
                mass += dm;
            }
            for (l, a) in avg.iter_mut().enumerate() {
                let mut acc = 0.0;
                for kk in ktop..=kbot {
                    acc += self.dm[kk] * self.x[kk * sp + l];
                }
                *a = acc / mass;
            }
            for kk in ktop..=kbot {
                let same = self.x[kk * sp..(kk + 1) * sp]
                    .iter()
                    .zip(&avg)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                if !same {
                    self.touch(kk)?;
                    self.x[kk * sp..(kk + 1) * sp].copy_from_slice(&avg);
                }
            }
            if ktop == 0 {
                return Err("phase separation: the outward mixing reached the surface; MESA reads outside its arrays here (#271)".to_owned());
            }
            // `update_model_(ktop-1, ktop+1, use_brunt)` (`:245`).
            self.mesa_solves += 3;
            let stable = if use_brunt {
                let up = self.cell(ktop - 1)?;
                let own = self.cell(ktop)?;
                self.brunt_stable(ktop, &up, &own)?
            } else {
                self.mu(ktop)? >= self.mu(ktop - 1)?
            };
            if stable {
                break;
            }
        }
        // `update_model_(ktop, kbot+1, .true.)` (`:265`).
        self.mesa_solves += kbot + 2 - last_ktop;
        Ok(kbot + 1 - last_ktop)
    }

    /// Whether face `k` between cells `up` (`k - 1`) and `own` (`k`) is
    /// stable by Ledoux with the unsmoothed `B`: `B + grad_ad - grad_rad
    /// > 0` (`phase_separation.f90:247-254`).
    fn brunt_stable(
        &mut self,
        k: usize,
        up: &Cell<Plain<P>>,
        own: &Cell<Plain<P>>,
    ) -> Result<bool, String> {
        let (_, fo, _) = face_mixing_with(
            up,
            own,
            self.dm[k - 1],
            self.dm[k],
            self.m[k],
            self.conv,
            0.0,
            None,
            1.0,
            crate::consts::G,
        )
        .map_err(|e| format!("phase separation: face {k}: {e:?}"))?;
        let gradr = fo.grad_rad.val();
        // MESA's `grada_face`, `get_face_values` (`star_utils.f90:2046-2060`).
        let (dq0, dq1) = (self.dm[k - 1], self.dm[k]);
        let grada =
            (own.grad_ad.val() * dq0 + up.grad_ad.val() * dq1) / (dq0 + dq1);
        let inp = BruntIn {
            dq: &self.dm,
            t: &self.t,
            rho: &self.rho,
            chi_t: &self.chi_t,
            peos: &self.peos,
            ln_peos: &self.ln_peos,
            m: &self.m,
            r: &self.r,
            dm_bar: &self.dm_bar,
            cgrav: &[],
            xa: &self.x,
            ns: self.sp,
        };
        let eos = self.eos;
        let mut calls = 0;
        let mut ln_pgas = |rho: f64, t: f64, xa: &[f64]| {
            calls += 1;
            eos.eval_zone(P::ln(rho), P::ln(t), xa, k)
                .map(|z| z.res[I_LN_PGAS])
                .map_err(|e| e.to_string())
        };
        let b = brunt_b_face::<P, _>(&inp, k, &mut ln_pgas)?;
        self.eos_calls += calls;
        Ok(b + grada - gradr > 0.0)
    }

    /// Writes the changed cells' density and mass fractions to `state`
    /// and returns the energy equation's source and MESA's
    /// `eps_phase_separation` per cell, and the latter times the step
    /// summed over the cells (erg).
    fn finish(
        &mut self,
        state: &mut State,
        derived: &Derived,
        eos_run: &FastEos,
        dt: f64,
        heating: bool,
        local_work: bool,
    ) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
        let nz = state.n_zones();
        let sp = self.sp;
        let ks: Vec<usize> = (0..nz).filter(|&k| self.changed[k]).collect();
        for &k in &ks {
            self.solve(k)?;
        }
        let this = &*self;
        let e_run: Vec<Result<f64, String>> = ks
            .par_iter()
            .with_min_len(MIN_CELLS_PER_TASK)
            .map(|&k| {
                let n = this.now[k].as_ref().ok_or("unsolved cell")?;
                let xa = this.xa(k);
                let z =
                    eos_run.eval_zone(n.ln_rho, this.ln_t[k], xa, k).map_err(
                        |e| format!("phase separation EOS, cell {k}: {e}"),
                    )?;
                Ok(finish_zone(&z, n.ln_rho, this.ln_t[k], xa).0[1][0])
            })
            .collect();
        self.eos_calls += ks.len();
        let mut eps = vec![0.0; nz];
        let mut eps_mesa = vec![0.0; nz];
        let mut energy = 0.0;
        for (&k, e_after) in ks.iter().zip(e_run) {
            let e_after = e_after?;
            let n = self.now[k].as_ref().ok_or("unsolved cell")?;
            let pre = self.pre[k].ok_or("cell without start values")?;
            let e_before = derived.eos.e.val[k];
            let mesa = (pre.e - n.fin.0[1][0]) / dt;
            energy += mesa * self.dm[k] * dt;
            eps_mesa[k] = mesa;
            let mut src = (e_after - e_before) / dt;
            if local_work {
                let p = P::exp(self.base[k].ln_p.val());
                let rho_before = P::exp(self.ln_rho0[k]);
                src += p * (1.0 / P::exp(n.ln_rho) - 1.0 / rho_before) / dt;
            }
            eps[k] = if heating { mesa + src } else { src };
            state.ln_rho[k] = n.ln_rho;
            for s in 0..sp {
                state.x.set(s, k, self.x[k * sp + s]);
            }
        }
        Ok((eps, eps_mesa, energy))
    }
}

/// The values of a cell at `ln_rho`, `ln_t` and mass fractions `xa` from
/// the EOS with the ion offsets off ([`Work::pre`]).
fn pre_of(
    eos: &FastEos,
    ln_rho: f64,
    ln_t: f64,
    xa: &[f64],
    k: usize,
) -> Result<Pre, String> {
    let z = eos
        .eval_zone(ln_rho, ln_t, xa, k)
        .map_err(|e| format!("phase separation EOS, cell {k}: {e}"))?;
    let (f, _) = finish_zone(&z, ln_rho, ln_t, xa);
    Ok(Pre {
        target: z.res[I_LN_PGAS],
        phase: z.res[I_PHASE],
        mu: mu_of(&z),
        e: f[1][0],
    })
}

/// The mean molecular weight of an EOS result (`NaN` on the combined
/// `FreeEOS` table route, which does not fill it).
fn mu_of(z: &ZoneEos) -> f64 {
    if z.route == spyres_next_eos::Route::Table {
        f64::NAN
    } else {
        z.res[I_MU]
    }
}

/// The density of a cell at `ln T = ln_t` and composition `xa` with
/// `ln P_gas = target`, from `ln rho = guess`: Newton's method until the
/// residual stops falling (as [`crate::predictive_trial::solve_pgas_t`]).
/// Returns the density, the EOS there and the EOS calls made.
fn solve_pgas_t(
    eos: &FastEos,
    target: f64,
    ln_t: f64,
    xa: &[f64],
    guess: f64,
    zone: usize,
) -> Result<(f64, ZoneEos, usize), String> {
    let fail = |e: spyres_next_engine::error::MicroError| {
        format!("phase separation EOS, cell {zone}: {e}")
    };
    let mut x = guess;
    let mut r = eos.eval_zone(x, ln_t, xa, zone).map_err(fail)?;
    let mut calls = 1;
    let mut f = r.res[I_LN_PGAS] - target;
    for _ in 0..MAX_NEWTON {
        if f == 0.0 {
            break;
        }
        let d = r.d_dlnd[I_LN_PGAS];
        if !(d.is_finite() && d != 0.0) {
            return Err(format!(
                "phase separation: cell {zone}: d ln Pgas / d ln rho = {d} at ln rho {x}"
            ));
        }
        let xn = x - f / d;
        #[allow(clippy::float_cmp)]
        if xn == x {
            break;
        }
        let rn = eos.eval_zone(xn, ln_t, xa, zone).map_err(fail)?;
        calls += 1;
        let fnew = rn.res[I_LN_PGAS] - target;
        if fnew.abs() >= f.abs() {
            break;
        }
        (x, r, f) = (xn, rn, fnew);
    }
    if !f.is_finite() || f.abs() > 1e-10 {
        return Err(format!(
            "phase separation: cell {zone}: density at fixed Pgas and T did not converge (residual {f:e})"
        ));
    }
    Ok((x, r, calls))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_blouin_fits_vanish_at_the_pure_ends_and_enrich_the_heavy_species() {
        assert_eq!(blouin_delta_xo(0.0), 0.0);
        assert!(blouin_delta_xo(1.0).abs() < 1e-5);
        assert_eq!(blouin_delta_xne(0.0), 0.0);
        assert!(blouin_delta_xne(1.0).abs() < 1e-5);
        // Below about 0.2 in oxygen the solid is the poorer in it.
        for i in 6..20 {
            let x = f64::from(i) / 20.0;
            assert!(blouin_delta_xo(x) > 0.0, "{x}");
        }
    }
}
