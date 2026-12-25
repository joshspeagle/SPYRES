// SPDX-License-Identifier: GPL-3.0-or-later
//! The toy-star run: starting model, evolution from the ZAMS-like start to
//! the terminal-age main sequence plus 10%, and the history the drift
//! scorer reads.
//!
//! The terminal-age main sequence (TAMS) is the first accepted step with
//! central hydrogen mass fraction at most [`XC_TAMS`]; the run stops at the
//! first accepted step whose age is at least `1.1 t_TAMS` (termination code
//! [`TERMINATION_CODE`]), or earlier, after the TAMS, at the first step with
//! central helium-4 at most [`YC_END`] (termination code
//! [`TERMINATION_CODE_HE`]). Massive toy stars burn their core helium in
//! less than 10% of the main-sequence lifetime, and the toy physics has no
//! carbon burning and no electron degeneracy to stop the contraction that
//! follows. With [`ToyConfig::stop_at_tams`] the run stops at the TAMS
//! (termination code [`TERMINATION_CODE_TAMS`]). A history row is written after
//! every accepted step, in the six-line MESA history layout
//! (`LOGS/history.data`), so the drift scorer's extractor reads it
//! unchanged.

use std::fmt::Write as _;
use std::path::Path;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_num::{CostCounters, MathPolicy};

use crate::consts::{FOUR_PI, L_SUN, M_SUN, R_SUN, SIGMA_SB, YEAR};
use crate::error::ToyError;
use crate::mlt::Convection;
use crate::model::zams_model;
use crate::profile::FaceProfile;
use crate::recipe::ToyConfig;
use crate::species::{H1, HE3, HE4};
use spyres_next_num::consts::LN_10;

/// Central hydrogen mass fraction that defines the TAMS.
pub const XC_TAMS: f64 = 1e-4;
/// Termination code written to `run.json` when the run reaches
/// `1.1 t_TAMS`.
pub const TERMINATION_CODE: &str = "tams_plus_10pct";
/// Termination code written to `run.json` when the run stops at the TAMS
/// ([`ToyConfig::stop_at_tams`]).
pub const TERMINATION_CODE_TAMS: &str = "tams";
/// Central helium-4 mass fraction that ends a run after the TAMS.
pub const YC_END: f64 = 1e-3;
/// Termination code written to `run.json` when central helium-4 falls to
/// [`YC_END`] before `1.1 t_TAMS`.
pub const TERMINATION_CODE_HE: &str = "he_core_exhausted";

/// History column names, in file order.
pub const COLUMNS: [&str; 18] = [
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
    "center_he3",
    "center_he4",
    "log_cntr_T",
    "log_cntr_Rho",
    "log_cntr_P",
    "mass_conv_core",
    "conv_core_flag",
    "he_core_mass",
];

/// One history row (units as in the column documentation of the toy-star
/// design page: years, solar units, base-10 logarithms).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistoryRow {
    /// Accepted steps since the ZAMS-like start.
    pub model_number: u64,
    /// Age (yr).
    pub star_age: f64,
    /// log10 of the step just taken (yr).
    pub log_dt: f64,
    /// Number of cells.
    pub num_zones: usize,
    /// Total mass (Msun).
    pub star_mass: f64,
    /// log10 of the surface luminosity (Lsun).
    pub log_l: f64,
    /// log10 of the effective temperature (K).
    pub log_teff: f64,
    /// log10 of the photospheric radius (Rsun).
    pub log_r: f64,
    /// log10 of the nuclear luminosity (Lsun).
    pub log_lnuc: f64,
    /// Central hydrogen mass fraction.
    pub center_h1: f64,
    /// Central helium-3 mass fraction.
    pub center_he3: f64,
    /// Central helium-4 mass fraction.
    pub center_he4: f64,
    /// log10 of the central-cell temperature (K).
    pub log_cntr_t: f64,
    /// log10 of the central-cell density (g cm^-3).
    pub log_cntr_rho: f64,
    /// log10 of the central-cell pressure (dyn cm^-2).
    pub log_cntr_p: f64,
    /// Mass of the central convective region (Msun).
    pub mass_conv_core: f64,
    /// 1 when the innermost face is convective, else 0.
    pub conv_core_flag: u8,
    /// Helium core mass (Msun): the outermost point where X(H1) falls to
    /// 0.1 with X(He4) at least 0.1 (MESA's default boundary fractions),
    /// linear in X(H1) between cell centres; 0 when no cell qualifies.
    pub he_core_mass: f64,
}

/// Helium core mass (g) of `state`, as documented on
/// [`HistoryRow::he_core_mass`]; `m_surf` is the mass inside face 0.
fn he_core_mass(state: &State, m_surf: f64) -> f64 {
    const H1_EDGE: f64 = 0.1;
    const HE4_MIN: f64 = 0.1;
    let nz = state.n_zones();
    let mut m_out = m_surf;
    let mut prev: Option<(f64, f64)> = None;
    for k in 0..nz {
        let mc = m_out - 0.5 * state.dm[k];
        let h1 = state.x.get(H1, k);
        if h1 <= H1_EDGE && state.x.get(HE4, k) >= HE4_MIN {
            return match prev {
                None => m_surf,
                Some((m_p, h_p)) => {
                    mc + (m_p - mc) * (H1_EDGE - h1) / (h_p - h1)
                }
            };
        }
        prev = Some((mc, h1));
        m_out -= state.dm[k];
    }
    0.0
}

impl HistoryRow {
    /// The row of `state` after a step of `dt` (s).
    ///
    /// # Errors
    ///
    /// Returns [`ToyError`] when the profiles cannot be computed.
    pub fn of<P: MathPolicy>(
        state: &State,
        dt: f64,
        conv: Convection,
    ) -> Result<Self, ToyError> {
        let prof = FaceProfile::<P>::of(state, conv)?;
        let nz = state.n_zones();
        let c = nz - 1;
        let lum = state.lum[0];
        let r = P::exp(state.ln_r[0]);
        let teff4 = lum / (FOUR_PI * r * r * SIGMA_SB);
        let log10 = P::log10;
        let mcc = match crate::edge::mode() {
            crate::edge::EdgeMode::Off => prof.conv_core_mass(),
            _ => crate::edge::LAST_MB
                .with(std::cell::Cell::get)
                .unwrap_or_else(|| prof.conv_core_mass()),
        };
        Ok(Self {
            model_number: state.model_number,
            star_age: state.age / YEAR,
            log_dt: log10(dt / YEAR),
            num_zones: nz,
            star_mass: prof.m_face[0] / M_SUN,
            log_l: log10(lum / L_SUN),
            log_teff: 0.25 * log10(teff4),
            log_r: log10(r / R_SUN),
            log_lnuc: log10(prof.l_nuc(&state.dm) / L_SUN),
            center_h1: state.x.get(H1, c),
            center_he3: state.x.get(HE3, c),
            center_he4: state.x.get(HE4, c),
            log_cntr_t: state.ln_t[c] / LN_10,
            log_cntr_rho: state.ln_rho[c] / LN_10,
            log_cntr_p: prof.ln_p[c] / LN_10,
            mass_conv_core: mcc / M_SUN,
            conv_core_flag: u8::from(mcc > 0.0),
            he_core_mass: he_core_mass(state, prof.m_face[0]) / M_SUN,
        })
    }

    fn values(&self) -> [String; 18] {
        let f = |v: f64| format!("{v:.16E}");
        [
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
            f(self.center_he3),
            f(self.center_he4),
            f(self.log_cntr_t),
            f(self.log_cntr_rho),
            f(self.log_cntr_p),
            f(self.mass_conv_core),
            self.conv_core_flag.to_string(),
            f(self.he_core_mass),
        ]
    }
}

/// Renders rows in the six-line MESA history layout: header column
/// numbers, header names, header values, a blank line, column numbers,
/// column names, then one line per row. `header` pairs are written as
/// quoted strings.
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

/// What one toy run produced.
#[derive(Debug, Clone)]
pub struct RunOutput {
    /// Settings of the run.
    pub config: ToyConfig,
    /// One row per accepted step, starting with the starting model.
    pub history: Vec<HistoryRow>,
    /// Work of the evolution (the relaxation is in `relax_work`).
    pub work: CostCounters,
    /// Work in rejected tries of the evolution.
    pub wasted: CostCounters,
    /// Work of relaxing the starting model.
    pub relax_work: CostCounters,
    /// Accepted relaxation steps.
    pub relax_steps: u64,
    /// Age of the TAMS (yr), the first row with central hydrogen at most
    /// [`XC_TAMS`].
    pub t_tams_yr: f64,
    /// The final state.
    pub final_state: State,
    /// Termination code ([`TERMINATION_CODE`], [`TERMINATION_CODE_HE`] or
    /// [`TERMINATION_CODE_TAMS`]).
    pub termination: &'static str,
}

impl RunOutput {
    /// Writes `LOGS/history.data` and `run.json` under `dir`. `meta` holds
    /// extra `run.json` entries as already-encoded JSON values.
    ///
    /// # Errors
    ///
    /// Returns [`ToyError::Io`] on write failure.
    pub fn write(
        &self,
        dir: &Path,
        meta: &[(&str, String)],
    ) -> Result<(), ToyError> {
        let logs = dir.join("LOGS");
        std::fs::create_dir_all(&logs)?;
        let c = &self.config;
        let header = [
            ("toy_recipe", "toy-baseline".to_owned()),
            ("mass_msun", format!("{}", c.mass_msun)),
            ("mesh_coeff", format!("{}", c.mesh.coeff)),
            ("dt_coeff", format!("{}", c.dt_coeff)),
        ];
        std::fs::write(
            logs.join("history.data"),
            render_history(&header, &self.history),
        )?;
        let mut json = String::from("{\n");
        let _ =
            writeln!(json, "  \"termination_code\": \"{}\",", self.termination);
        let _ = writeln!(json, "  \"t_tams_yr\": {:e},", self.t_tams_yr);
        let _ = writeln!(json, "  \"mass_msun\": {},", c.mass_msun);
        let _ = writeln!(json, "  \"mesh_coeff\": {},", c.mesh.coeff);
        let _ = writeln!(json, "  \"dt_coeff\": {},", c.dt_coeff);
        let _ = writeln!(json, "  \"steps\": {},", self.work.steps);
        for (k, v) in meta {
            let _ = writeln!(json, "  \"{k}\": {v},");
        }
        let _ = writeln!(json, "  \"recipe\": \"toy-baseline\"");
        json.push_str("}\n");
        std::fs::write(dir.join("run.json"), json)?;
        Ok(())
    }
}

/// Builds the starting model and evolves it to `1.1 t_TAMS`.
///
/// # Errors
///
/// Returns [`ToyError`] when the starting model cannot be built, the engine
/// fails, or the step limit is reached.
pub fn evolve<P: MathPolicy>(cfg: &ToyConfig) -> Result<RunOutput, ToyError> {
    let start = zams_model::<P>(cfg)?;
    let mut history =
        vec![HistoryRow::of::<P>(&start.state, start.state.dt, cfg.conv)?];
    let mut engine = Engine::new(
        cfg.components::<P>(false),
        NoExtras,
        start.state,
        cfg.engine_settings()?,
    )?;
    let mut t_tams: Option<f64> = None;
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
        let row = HistoryRow::of::<P>(s, dt, cfg.conv)?;
        history.push(row);
        if t_tams.is_none() && row.center_h1 <= XC_TAMS {
            t_tams = Some(row.star_age);
        }
        if let Some(t) = t_tams {
            let termination = if cfg.stop_at_tams {
                Some(TERMINATION_CODE_TAMS)
            } else if row.star_age >= 1.1 * t {
                Some(TERMINATION_CODE)
            } else if row.center_he4 <= YC_END {
                Some(TERMINATION_CODE_HE)
            } else {
                None
            };
            if let Some(termination) = termination {
                return Ok(RunOutput {
                    config: cfg.clone(),
                    history,
                    work: *engine.work(),
                    wasted: *engine.wasted_work(),
                    relax_work: start.work,
                    relax_steps: start.steps,
                    t_tams_yr: t,
                    final_state: s.clone(),
                    termination,
                });
            }
        }
        if s.model_number >= cfg.max_steps {
            return Err(ToyError::MaxSteps {
                limit: cfg.max_steps,
                age_yr: row.star_age,
            });
        }
    }
}
