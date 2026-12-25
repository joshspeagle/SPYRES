// SPDX-License-Identifier: GPL-3.0-or-later
//! Running the star: the start state from a frozen-engine capture, the
//! evolution loop with its stopping condition, per-step records and the
//! MESA-layout history the comparison scripts read.

use spyres_next_micro::timers;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use spyres_next_capture::Capture;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::mesh::{MassMap, MassRate};
use spyres_next_engine::micro::{
    BatchKey, EosOut, NetOut, Provider, ThermoBatch,
};
use spyres_next_engine::state::{Derived, SpeciesMajor, State};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{
    nuclides, species_of_net, OracleEos, OracleKap, OracleNeu,
};
use spyres_next_net::provider::{CompiledNetwork, NetHints};
use spyres_next_num::{CostCounters, Exact, MathPolicy, Real};

use crate::consts::{FOUR_PI, L_SUN, M_SUN, R_SUN, SIGMA_SB, YEAR};
use crate::error::ToyError as StarError;
use crate::mixing::face_profile;
use crate::mlt::Convection;
use crate::physics::{abar_zbar, thermo_batch};
use crate::recipe::StarConfig;
use crate::species::{H1, HE4, NAMES};

/// The microphysics of the recipe, for outputs and replay checks.
#[derive(Debug, Clone)]
pub struct Micro {
    /// Oracle EOS.
    pub eos: OracleEos,
    /// Oracle opacity.
    pub kap: OracleKap,
    /// Compiled network.
    pub net: Arc<CompiledNetwork>,
}

impl Micro {
    /// Builds the microphysics for `cfg`, checking that the network's
    /// species are the ones this crate's species constants describe.
    ///
    /// # Errors
    /// On a network that cannot be loaded or has other species.
    pub fn new(cfg: &StarConfig) -> Result<Self, StarError> {
        let sp = species_of_net(&cfg.net_name).map_err(StarError::Model)?;
        let names: Vec<&str> = sp.iter().map(|s| s.name.as_str()).collect();
        if names != NAMES {
            return Err(StarError::Model(format!(
                "network {} has species {names:?}; this recipe supports {NAMES:?}",
                cfg.net_name
            )));
        }
        let eos = OracleEos::new(sp.iter().map(|s| s.chem_id).collect());
        let kap = OracleKap::new(&eos, cfg.zbase);
        let net = CompiledNetwork::from_name(&cfg.net_name)
            .map_err(|e| StarError::Model(e.0))?;
        Ok(Self {
            eos,
            kap,
            net: Arc::new(net),
        })
    }

    /// Energy balance of the structure equations over an accepted step
    /// from `prev` to `cur` (`#2225`): returns `(error, conservative,
    /// L_surf)` in erg s^-1, where `error = L_0 - sum_k dm_k (eps_nuc -
    /// eps_nu + eps_grav)` is the sum of the luminosity rows
    /// ([`crate::physics`]) at `cur` with fresh microphysics, `eps_grav =
    /// -(e - e^n) / dt - P (1/rho - 1/rho^n) / dt` and `e^n` the energy at
    /// `prev`'s density and temperature with `cur`'s composition; and
    /// `conservative` the same with `e^n` the energy of `prev` itself (its
    /// own composition), the balance of total energy that MESA's `dedt`
    /// form conserves. `error` is zero for an exact solve with exact
    /// microphysics of the recipe's default form; `conservative` is zero
    /// for one of the held-start-energy form. For cells a mass change
    /// rescaled (`map`, the accepted try's), `e^n` and `rho^n` come from the
    /// material each holds, as the structure equations take them.
    ///
    /// # Errors
    /// On a provider failure.
    pub fn energy_balance(
        &self,
        prev: &State,
        cur: &State,
        map: Option<&MassMap>,
        dt: f64,
    ) -> Result<(f64, f64, f64), StarError> {
        // Not measured (NaN) when a remesh changed the zone count: `prev`
        // is then on another mesh. A remesh that keeps the count is not
        // detected (`#2222`).
        if prev.n_zones() != cur.n_zones() {
            return Ok((f64::NAN, f64::NAN, cur.lum[0]));
        }
        let (d, net) = self.evaluate(cur)?;
        let (d_prev, _) = self.evaluate(prev)?;
        let mut b = thermo_batch(cur);
        b.ln_rho.clone_from(&prev.ln_rho);
        b.ln_t.clone_from(&prev.ln_t);
        let mut e0 = EosOut::default();
        Provider::<Exact>::eval_batch(
            &self.eos,
            BatchKey::new(cur.model_number, 8),
            &b,
            &mut e0,
            &mut (),
            &mut CostCounters::default(),
        )?;
        let mut e_a = e0.e.val.clone();
        let mut e_c = d_prev.eos.e.val.clone();
        let mut rho0: Vec<f64> =
            prev.ln_rho.iter().map(|v| Exact::exp(*v)).collect();
        if let Some(map) = map {
            self.mapped_start(
                prev, cur, map, &d_prev, &mut e_a, &mut e_c, &mut rho0,
            )?;
        }
        let (mut sources, mut sources_c) = (0.0, 0.0);
        for k in 0..cur.n_zones() {
            let rho = Exact::exp(cur.ln_rho[k]);
            let p = Exact::exp(d.eos.ln_p.val[k]);
            let work = p * (1.0 / rho - 1.0 / rho0[k]) / dt;
            let eps = net.eps_nuc.val[k] - d.neu.eps_neu.val[k];
            let eps_grav = (e_a[k] - d.eos.e.val[k]) / dt - work;
            let eps_grav_c = (e_c[k] - d.eos.e.val[k]) / dt - work;
            sources += cur.dm[k] * (eps + eps_grav);
            sources_c += cur.dm[k] * (eps + eps_grav_c);
        }
        Ok((cur.lum[0] - sources, cur.lum[0] - sources_c, cur.lum[0]))
    }

    /// Start-of-step energies and density of the cells a mass change
    /// rescaled, from the material each holds (`map`), as the structure
    /// equations take them: `e_a` the mass-weighted mean of the energy at
    /// each piece's start density and temperature with the cell's `cur`
    /// composition, `e_c` the mass-weighted mean of the pieces' own start
    /// energy (`d_prev`), `rho0` the mass harmonic mean of the pieces'
    /// start density. Accreted material takes the outer cell's values.
    #[allow(clippy::too_many_arguments)]
    fn mapped_start(
        &self,
        prev: &State,
        cur: &State,
        map: &MassMap,
        d_prev: &Derived,
        e_a: &mut [f64],
        e_c: &mut [f64],
        rho0: &mut [f64],
    ) -> Result<(), StarError> {
        let np = map.starts.get(map.region).copied().unwrap_or(0);
        if np == 0 {
            return Ok(());
        }
        let ns = cur.x.n_species();
        let mut b = ThermoBatch {
            first_zone: 0,
            ln_rho: vec![0.0; np],
            ln_t: vec![0.0; np],
            abar: vec![0.0; np],
            zbar: vec![0.0; np],
            x: SpeciesMajor::zeros(ns, np),
        };
        for k in 0..map.region {
            let (abar, zbar) = abar_zbar(&cur.x, k);
            for p in map.starts[k]..map.starts[k + 1] {
                let j = map.pieces[p].0.unwrap_or(0);
                b.ln_rho[p] = prev.ln_rho[j];
                b.ln_t[p] = prev.ln_t[j];
                (b.abar[p], b.zbar[p]) = (abar, zbar);
                for s in 0..ns {
                    b.x.set(s, p, cur.x.get(s, k));
                }
            }
        }
        let mut out = EosOut::default();
        Provider::<Exact>::eval_batch(
            &self.eos,
            BatchKey::new(cur.model_number, 9),
            &b,
            &mut out,
            &mut (),
            &mut CostCounters::default(),
        )?;
        for k in 0..map.region {
            let (mut m, mut ea, mut ec, mut v) = (0.0, 0.0, 0.0, 0.0);
            for p in map.starts[k]..map.starts[k + 1] {
                let (cell, mass) = map.pieces[p];
                let j = cell.unwrap_or(0);
                m += mass;
                ea += mass * out.e.val[p];
                ec += mass * d_prev.eos.e.val[j];
                v += mass / Exact::exp(b.ln_rho[p]);
            }
            e_a[k] = ea / m;
            e_c[k] = ec / m;
            rho0[k] = m / v;
        }
        Ok(())
    }

    /// EOS, opacity, neutrinos and network of `state`.
    ///
    /// # Errors
    /// On a provider failure.
    pub fn evaluate(
        &self,
        state: &State,
    ) -> Result<(Derived, NetOut), StarError> {
        let b = thermo_batch(state);
        let key = BatchKey::new(state.model_number, 7);
        let mut w = CostCounters::default();
        let mut d = Derived::default();
        Provider::<Exact>::eval_batch(
            &self.eos,
            key,
            &b,
            &mut d.eos,
            &mut (),
            &mut w,
        )?;
        Provider::<Exact>::eval_batch(
            &self.kap,
            key,
            &b,
            &mut d.kap,
            &mut (),
            &mut w,
        )?;
        Provider::<Exact>::eval_batch(
            &OracleNeu,
            key,
            &b,
            &mut d.neu,
            &mut (),
            &mut w,
        )?;
        let mut net = NetOut::default();
        Provider::<Exact>::eval_batch(
            self.net.as_ref(),
            key,
            &b,
            &mut net,
            &mut NetHints::default(),
            &mut w,
        )?;
        Ok((d, net))
    }
}

/// The start state of captured model `model` (the solver state at its
/// first call: the end of model `model - 1`) from the snapshot `dir`.
///
/// # Errors
/// When the capture cannot be read or lacks the model.
pub fn load_start(dir: &Path, model: u64) -> Result<State, StarError> {
    let cap =
        Capture::open(dir).map_err(|e| StarError::Model(e.to_string()))?;
    let snap = cap
        .snapshot(1, model, 1)
        .map_err(|e| StarError::Model(e.to_string()))?;
    // The first model of a run has no history row before it; its start
    // age is the run's initial age, which the capture does not record.
    snap.state()
        .or_else(|_| snap.state_with_age(0.0))
        .map_err(|e| StarError::Model(e.to_string()))
}

/// History column names, in file order.
pub const COLUMNS: [&str; 17] = [
    "model_number",
    "star_age",
    "log_dt",
    "num_zones",
    "star_mass",
    "log_L",
    "log_Teff",
    "log_R",
    "log_Lnuc",
    "center_h1",
    "center_he4",
    "log_center_T",
    "log_center_Rho",
    "mass_conv_core",
    "mass_conv_env",
    "num_iters",
    "num_retries",
];

/// One history row (years, solar units, base-10 logarithms).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistoryRow {
    /// Model number (as the frozen engine counts).
    pub model_number: u64,
    /// Age (yr).
    pub star_age: f64,
    /// log10 of the step just taken (yr).
    pub log_dt: f64,
    /// Number of cells.
    pub num_zones: usize,
    /// Total mass (Msun).
    pub star_mass: f64,
    /// log10 surface luminosity (Lsun).
    pub log_l: f64,
    /// log10 effective temperature (K).
    pub log_teff: f64,
    /// log10 radius of the outer face (Rsun).
    pub log_r: f64,
    /// log10 nuclear luminosity (Lsun), `sum dm eps_nuc`.
    pub log_lnuc: f64,
    /// Central H mass fraction.
    pub center_h1: f64,
    /// Central He-4 mass fraction.
    pub center_he4: f64,
    /// log10 central-cell temperature.
    pub log_center_t: f64,
    /// log10 central-cell density.
    pub log_center_rho: f64,
    /// Mass of the central convective region (Msun).
    pub mass_conv_core: f64,
    /// Mass of the outer convective region (Msun): the cells above the
    /// bottom face of the outermost run of convecting faces.
    pub mass_conv_env: f64,
    /// Newton iterations in the accepted try.
    pub num_iters: u64,
    /// Rejected or failed tries of the step.
    pub num_retries: u64,
}

impl HistoryRow {
    /// The row of `state` after a step of `dt` (s).
    ///
    /// # Errors
    /// When the microphysics fails.
    pub fn of(
        state: &State,
        dt: f64,
        micro: &Micro,
        conv: Convection,
        iters: u64,
        retries: u64,
    ) -> Result<Self, StarError> {
        let (d, net) = micro.evaluate(state)?;
        let nz = state.n_zones();
        let c = nz - 1;
        let lum = state.lum[0];
        let r = Exact::exp(state.ln_r[0]);
        let teff4 = lum / (FOUR_PI * r * r * SIGMA_SB);
        let mass: f64 = state.dm.iter().sum();
        let lnuc: f64 = (0..nz).map(|k| state.dm[k] * net.eps_nuc.val[k]).sum();
        let prof = face_profile::<Exact>(state, &d, conv);
        // Convective core: from the centre outwards while faces convect.
        let mut mcc = 0.0;
        let mut m = 0.0;
        for k in (1..nz).rev() {
            m += state.dm[k];
            if prof[k].1.d_mix.val() > 0.0 {
                mcc = m;
            } else {
                break;
            }
        }
        // Convective envelope: the mass above the bottom face of the
        // outermost run of convecting faces (radiative faces at the very
        // surface skipped).
        let mut menv = 0.0;
        let mut m = 0.0;
        let mut inside = false;
        for k in 1..nz {
            m += state.dm[k - 1];
            if prof[k].1.d_mix.val() > 0.0 {
                inside = true;
                menv = m;
            } else if inside {
                break;
            }
        }
        let l10 = Exact::log10;
        Ok(Self {
            model_number: state.model_number,
            star_age: state.age / YEAR,
            log_dt: l10(dt / YEAR),
            num_zones: nz,
            star_mass: mass / M_SUN,
            log_l: l10(lum / L_SUN),
            log_teff: 0.25 * l10(teff4),
            log_r: l10(r / R_SUN),
            log_lnuc: l10(lnuc / L_SUN),
            center_h1: state.x.get(H1, c),
            center_he4: state.x.get(HE4, c),
            log_center_t: state.ln_t[c] / core::f64::consts::LN_10,
            log_center_rho: state.ln_rho[c] / core::f64::consts::LN_10,
            mass_conv_core: mcc / M_SUN,
            mass_conv_env: menv / M_SUN,
            num_iters: iters,
            num_retries: retries,
        })
    }

    fn values(&self) -> Vec<String> {
        let f = |v: f64| format!("{v:.16E}");
        vec![
            self.model_number.to_string(),
            f(self.star_age),
            f(self.log_dt),
            self.num_zones.to_string(),
            f(self.star_mass),
            f(self.log_l),
            f(self.log_teff),
            f(self.log_r),
            f(self.log_lnuc),
            f(self.center_h1),
            f(self.center_he4),
            f(self.log_center_t),
            f(self.log_center_rho),
            f(self.mass_conv_core),
            f(self.mass_conv_env),
            self.num_iters.to_string(),
            self.num_retries.to_string(),
        ]
    }
}

/// Renders rows in the six-line MESA history layout.
#[must_use]
pub fn render_history(
    header: &[(&str, String)],
    rows: &[HistoryRow],
) -> String {
    let w = 28;
    let mut s = String::new();
    let line = |s: &mut String, cells: &mut dyn Iterator<Item = String>| {
        for c in cells {
            let _ = write!(s, "{c:>w$}");
        }
        s.push('\n');
    };
    line(&mut s, &mut (1..=header.len()).map(|i| i.to_string()));
    line(&mut s, &mut header.iter().map(|(k, _)| (*k).to_owned()));
    line(&mut s, &mut header.iter().map(|(_, v)| format!("\"{v}\"")));
    s.push('\n');
    line(&mut s, &mut (1..=COLUMNS.len()).map(|i| i.to_string()));
    line(&mut s, &mut COLUMNS.iter().map(|c| (*c).to_owned()));
    for r in rows {
        line(&mut s, &mut r.values().into_iter());
    }
    s
}

/// Per-step record of the run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepRecord {
    /// Model number after the step.
    pub model: u64,
    /// Step (s).
    pub dt: f64,
    /// Wall time of the step (s).
    pub wall_s: f64,
    /// Work of the step.
    pub work: CostCounters,
    /// Limiting source and its ratio.
    pub limiting: (Option<spyres_next_engine::budget::ErrorSource>, f64),
    /// Wall time by component over the step (ns, [`timers::NAMES`] order).
    pub timers: [u64; timers::N_SLOTS],
    /// Zones evaluated by counter over the step ([`timers::COUNT_NAMES`]
    /// order; history output excluded).
    pub counts: [u64; timers::N_COUNTS],
    /// Energy balance of the step, `(error, conservative, L_surf)` (erg
    /// s^-1, [`Micro::energy_balance`]).
    pub energy: (f64, f64, f64),
}

/// What a run produced.
#[derive(Debug, Clone)]
pub struct RunOutput {
    /// One history row per accepted step, starting with the start state.
    pub history: Vec<HistoryRow>,
    /// One record per accepted step.
    pub steps: Vec<StepRecord>,
    /// Work of the whole run.
    pub work: CostCounters,
    /// Work in rejected tries.
    pub wasted: CostCounters,
    /// Why the run stopped.
    pub stop: String,
    /// Final state.
    pub final_state: State,
    /// Wall time of the evolution (s).
    pub wall_s: f64,
}

fn diff(a: &CostCounters, b: &CostCounters) -> CostCounters {
    let mut d = *a;
    d.steps -= b.steps;
    d.tries -= b.tries;
    d.iterations -= b.iterations;
    d.zone_iterations -= b.zone_iterations;
    d.residuals -= b.residuals;
    d.jacobians -= b.jacobians;
    d.factorizations -= b.factorizations;
    d.solves -= b.solves;
    d.provider_zones -= b.provider_zones;
    d.burn_substeps -= b.burn_substeps;
    d
}

/// Evolves `start` with `cfg` until the central H mass fraction falls to
/// `xc_stop` (MESA's `xa_central_lower_limit`), `max_steps` accepted
/// steps, or an engine error (reported in [`RunOutput::stop`], with what
/// was done so far).
///
/// # Errors
/// The Reimers (1975) wind rate at the state's surface, or `None` when the
/// photosphere is hotter than the cool-wind threshold. Lost material takes
/// the outer cell's composition.
fn reimers(cfg: &StarConfig, s: &State) -> Option<MassRate> {
    let m: f64 = s.dm.iter().sum::<f64>() + s.inner.m;
    let r = Exact::exp(s.ln_r[0]);
    let l = s.lum[0];
    let teff = Exact::pow(l / (FOUR_PI * r * r * SIGMA_SB), 0.25);
    (teff < cfg.cool_wind_full_on_t).then(|| {
        let msun_per_yr =
            4e-13 * cfg.reimers_eta * (l / L_SUN) * (r / R_SUN) / (m / M_SUN);
        let n = s.x.n_species();
        let x: Vec<f64> = (0..n).map(|i| s.x.get(i, 0)).collect();
        let sum: f64 = x.iter().sum();
        MassRate {
            mdot: -msun_per_yr * M_SUN / YEAR,
            accreted_x: x.iter().map(|v| v / sum).collect(),
            accreted_j: 0.0,
        }
    })
}

/// When the engine cannot be built or the outputs fail.
pub fn evolve<P: MathPolicy>(
    cfg: &StarConfig,
    start: State,
    xc_stop: f64,
    max_steps: u64,
    mut on_step: impl FnMut(&HistoryRow, &StepRecord, &State),
) -> Result<RunOutput, StarError> {
    let micro = Micro::new(cfg)?;
    let species =
        nuclides(&species_of_net(&cfg.net_name).map_err(StarError::Model)?);
    let mut history =
        vec![HistoryRow::of(&start, start.dt, &micro, cfg.conv, 0, 0)?];
    let comps = cfg.components(micro.eos.clone(), Arc::clone(&micro.net));
    let mut engine =
        Engine::new(comps, NoExtras, start, cfg.engine_settings(species)?)?;
    let mut steps = Vec::new();
    let t_run = Instant::now();
    let stop;
    loop {
        if cfg.reimers_eta > 0.0 {
            engine.set_mass_rate(reimers(cfg, engine.state()))?;
        }
        let before = *engine.work();
        let prev = engine.state().clone();
        let t0 = Instant::now();
        let tm0 = timers::snapshot();
        let ct0 = timers::counts();
        let outcome = engine.step();
        let tm1 = timers::snapshot();
        let ct1 = timers::counts();
        let wall = t0.elapsed().as_secs_f64();
        let (dt, assessment) = match outcome {
            Ok(StepOutcome::Accepted { dt, assessment, .. }) => {
                (dt, assessment)
            }
            Ok(StepOutcome::Terminated { reason }) => {
                stop = format!("terminated: {reason}");
                break;
            }
            Err(e) => {
                stop = format!("engine error: {e}");
                break;
            }
        };
        let w = diff(engine.work(), &before);
        let rec = StepRecord {
            model: engine.state().model_number,
            dt,
            wall_s: wall,
            work: w,
            limiting: (assessment.limiting, assessment.ratio),
            timers: std::array::from_fn(|i| tm1[i] - tm0[i]),
            counts: std::array::from_fn(|i| ct1[i] - ct0[i]),
            energy: micro.energy_balance(
                &prev,
                engine.state(),
                engine.products().mass_map.as_ref(),
                dt,
            )?,
        };
        let row = HistoryRow::of(
            engine.state(),
            dt,
            &micro,
            cfg.conv,
            w.iterations,
            w.tries.saturating_sub(1),
        )?;
        on_step(&row, &rec, engine.state());
        history.push(row);
        steps.push(rec);
        if row.center_h1 <= xc_stop {
            stop = format!(
                "xa_central_lower_limit: center h1 {} <= {xc_stop}",
                row.center_h1
            );
            break;
        }
        if row.log_l >= cfg.log_l_upper_limit {
            stop = format!(
                "log_L_upper_limit: log L {} >= {}",
                row.log_l, cfg.log_l_upper_limit
            );
            break;
        }
        if steps.len() as u64 >= max_steps {
            stop = format!("max_steps {max_steps}");
            break;
        }
    }
    Ok(RunOutput {
        history,
        steps,
        work: *engine.work(),
        wasted: *engine.wasted_work(),
        stop,
        final_state: engine.state().clone(),
        wall_s: t_run.elapsed().as_secs_f64(),
    })
}
