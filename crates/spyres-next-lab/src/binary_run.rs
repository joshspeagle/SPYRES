// SPDX-License-Identifier: GPL-3.0-or-later
//! `binary_run`: lockstep two-star binary driver CLI (`#2205`, RLOF PR (c)).
//!
//! Defaults to `mesa_limits = true`, `remesh = true`,
//! `first_model_of_run = true`, and conservative implicit Ritter RLOF
//! (`do_rlof = true`, `external_mass_change = true`,
//! `WindMassRule::MesaThreeRegion`, `EnergyForm::TotalEnergy`,
//! `eps_mdot_factor = 1.0`). Explicitly prints the active controller line and
//! writes `binary_history.tsv` and `summary.json` under `--out`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use spyres_const::{BOLTZ_SIGMA, LSUN, MSUN, PI4, RSUN, SECYER};
use spyres_math::{exp, log10};
use spyres_next_binary::driver::{BinaryControls, BinaryDriver, BinaryOutcome};
use spyres_next_binary::rlof::RlofControls;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::Engine;
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::init_mod::StartOverrides;
use spyres_next_star::init_zams::{load_zams_file, ZamsSpec};
use spyres_next_star::mesa_limits::MesaLimitControls;
use spyres_next_star::mlt::MltOption;
use spyres_next_star::physics::EnergyForm;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::wind_mesh::WindMassRule;
use spyres_next_star::StarConfig;

const DAY_S: f64 = 86_400.0;
const TRACE_HEADER: &str = "model\tage_yr\tdt_yr\tP_days\ta_rsun\tJ_orb\tm1\tm2\tm_tot_rel\trl1\trl2\tlg_mdot\tredos\tretries\tjdot_gr\tjdot_mb\tdt_reason\ts1_logL\ts1_logTeff\ts2_logL\ts2_logTeff\n";

type StarEngine = Engine<Exact, spyres_next_star::StarRecipe, NoExtras>;

/// Parsed CLI options for [`run_with_options`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct BinaryRunOptions {
    /// Path to a MESA ZAMS model file (e.g., `zams_*.data`).
    pub zams_path: PathBuf,
    /// Output directory receiving `binary_history.tsv` and `summary.json`.
    pub out_dir: PathBuf,
    /// Initial mass of star 1 (`Msun`).
    pub m1_msun: f64,
    /// Initial mass of star 2 (`Msun`).
    pub m2_msun: f64,
    /// Initial metallicity `Z`.
    pub initial_z: f64,
    /// Initial helium mass fraction `Y`.
    pub initial_y: f64,
    /// Mixing-length parameter `alpha_MLT`.
    pub alpha_mlt: f64,
    /// Nuclear reaction network name.
    pub net_name: String,
    /// Initial orbital period (`days`).
    pub period_days: f64,
    /// Initial orbital eccentricity.
    pub eccentricity: f64,
    /// Safety cap on accepted binary models.
    pub max_models: u64,
    /// Stellar `varcontrol_target`.
    pub varcontrol_target: f64,
    /// Stellar `mesh_delta_coeff` on both stars.
    pub mesh_delta_coeff: f64,
    /// Binary `fr` soft Roche-lobe limit.
    pub fr: f64,
    /// Binary `fr_limit` hard Roche-lobe floor.
    pub fr_limit: f64,
    /// Enable MESA native step limits (`mesa_limits = true` default).
    pub mesa_limits: bool,
    /// Enable conservative implicit Ritter RLOF (`true` default).
    pub do_rlof: bool,
    /// Scale factor on `eps_mdot` when `do_rlof` is enabled (`1.0` default).
    pub eps_mdot_factor: f64,
    /// Terminate when accretor relative gap reaches this threshold.
    pub accretor_overflow_terminate: f64,
    /// Maximum synchronized retries per step.
    pub max_tries: u32,
}

impl Default for BinaryRunOptions {
    fn default() -> Self {
        Self {
            zams_path: PathBuf::new(),
            out_dir: PathBuf::new(),
            m1_msun: 1.0,
            m2_msun: 0.8,
            initial_z: 0.02,
            initial_y: 0.28,
            alpha_mlt: 2.0,
            net_name: "basic.net".to_owned(),
            period_days: 0.5,
            eccentricity: 0.0,
            max_models: 2000,
            varcontrol_target: 1.0e-3,
            mesh_delta_coeff: 1.0,
            fr: 0.01,
            fr_limit: 1.0e-3,
            mesa_limits: true,
            do_rlof: true,
            eps_mdot_factor: 1.0,
            accretor_overflow_terminate: 0.0,
            max_tries: 12,
        }
    }
}

/// Summary returned by [`run_with_options`].
#[derive(Debug, Clone)]
pub struct BinaryRunSummary {
    /// Final committed model number.
    pub models: u64,
    /// Outcome label (`"max_models"` or `"terminated"`).
    pub outcome: String,
    /// Termination reason when `outcome == "terminated"`.
    pub reason: Option<String>,
    /// Total wall-clock runtime (`s`).
    pub wall_s: f64,
    /// Sum of synchronized retries.
    pub total_retries: u64,
    /// Sum of implicit RLOF redos.
    pub total_redos: u64,
    /// Maximum `|m1 + m2 - (m1_0 + m2_0)| / (m1_0 + m2_0)`.
    pub max_m_tot_rel: f64,
    /// Final orbital period (`days`).
    pub final_period_days: f64,
    /// Final star masses `[m1, m2]` (`Msun`).
    pub final_masses_msun: [f64; 2],
    /// Final relative Roche-lobe gaps `[rl1, rl2]`.
    pub final_rl_gaps: [f64; 2],
}

fn parse_f64(flag: &str, v: &str) -> Result<f64, String> {
    v.parse::<f64>()
        .map_err(|e| format!("invalid float for {flag}: {v}: {e}"))
}

fn parse_u64(flag: &str, v: &str) -> Result<u64, String> {
    v.parse::<u64>()
        .map_err(|e| format!("invalid integer for {flag}: {v}: {e}"))
}

fn parse_u32(flag: &str, v: &str) -> Result<u32, String> {
    v.parse::<u32>()
        .map_err(|e| format!("invalid integer for {flag}: {v}: {e}"))
}

/// Parses CLI arguments for `binary_run`.
///
/// # Errors
/// Returns an error string for missing required arguments, unknown flags, or
/// unparseable numeric values.
pub fn parse_args(args: &[String]) -> Result<BinaryRunOptions, String> {
    let mut opts = BinaryRunOptions::default();
    let mut i = 0_usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match a {
            "--zams" => opts.zams_path = PathBuf::from(next(&mut i, a)?),
            "--out" => opts.out_dir = PathBuf::from(next(&mut i, a)?),
            "--m1" => opts.m1_msun = parse_f64(a, next(&mut i, a)?)?,
            "--m2" => opts.m2_msun = parse_f64(a, next(&mut i, a)?)?,
            "--z" => opts.initial_z = parse_f64(a, next(&mut i, a)?)?,
            "--y" => opts.initial_y = parse_f64(a, next(&mut i, a)?)?,
            "--alpha" => opts.alpha_mlt = parse_f64(a, next(&mut i, a)?)?,
            "--net" => {
                opts.net_name.clear();
                opts.net_name.push_str(next(&mut i, a)?);
            }
            "--period-days" => {
                opts.period_days = parse_f64(a, next(&mut i, a)?)?;
            }
            "--eccentricity" => {
                opts.eccentricity = parse_f64(a, next(&mut i, a)?)?;
            }
            "--max-models" => opts.max_models = parse_u64(a, next(&mut i, a)?)?,
            "--varcontrol" => {
                opts.varcontrol_target = parse_f64(a, next(&mut i, a)?)?;
            }
            "--mesh-delta-coeff" => {
                opts.mesh_delta_coeff = parse_f64(a, next(&mut i, a)?)?;
            }
            "--fr" => opts.fr = parse_f64(a, next(&mut i, a)?)?,
            "--fr-limit" => opts.fr_limit = parse_f64(a, next(&mut i, a)?)?,
            "--eps-mdot-factor" => {
                opts.eps_mdot_factor = parse_f64(a, next(&mut i, a)?)?;
            }
            "--accretor-overflow-terminate" => {
                opts.accretor_overflow_terminate =
                    parse_f64(a, next(&mut i, a)?)?;
            }
            "--max-tries" => opts.max_tries = parse_u32(a, next(&mut i, a)?)?,
            "--mesa-limits" => opts.mesa_limits = true,
            "--no-mesa-limits" => opts.mesa_limits = false,
            "--rlof" => opts.do_rlof = true,
            "--no-rlof" => opts.do_rlof = false,
            other => return Err(format!("unknown option `{other}`")),
        }
        i += 1;
    }
    if opts.zams_path.as_os_str().is_empty() {
        return Err("--zams is required".to_owned());
    }
    if opts.out_dir.as_os_str().is_empty() {
        return Err("--out is required".to_owned());
    }
    Ok(opts)
}

fn load_star(
    opts: &BinaryRunOptions,
    mass_msun: f64,
) -> Result<(StarEngine, StarConfig, Species), Box<dyn std::error::Error>> {
    let mut cfg =
        StarConfig::new(&opts.net_name, opts.initial_z, opts.alpha_mlt);
    cfg.first_model_of_run = true;
    cfg.remesh = true;
    cfg.mesh_delta_coeff = opts.mesh_delta_coeff;
    cfg.varcontrol_target = opts.varcontrol_target;
    cfg.mesa_limits = opts.mesa_limits;
    cfg.mesa_controls = MesaLimitControls::default();
    cfg.schedule = Vec::new();
    cfg.conv.option = MltOption::Tdc(TdcControls::mesa(cfg.conv.alpha));
    if opts.do_rlof {
        cfg.external_mass_change = true;
        cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
        cfg.energy_form = EnergyForm::TotalEnergy;
        cfg.eps_mdot_factor = opts.eps_mdot_factor;
    }

    let sp = Species::of_net_in_dir(
        &cfg.net_name,
        cfg.special_rates.dir.as_deref(),
    )?;
    let spec = ZamsSpec {
        initial_mass: mass_msun,
        initial_z: opts.initial_z,
        initial_y: opts.initial_y,
        overrides: StartOverrides::default(),
    };
    let loaded = load_zams_file(&opts.zams_path, &sp, &spec)?;
    let mut state = loaded.state;
    state.dt = loaded
        .dt_next
        .ok_or("ZAMS model missing dt_next for first step")?;
    let micro = Micro::new(&cfg)?;
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let nucls = nuclides(&species_of_net(&cfg.net_name)?);
    let mut eng =
        Engine::new(comps, NoExtras, state, cfg.engine_settings(nucls)?)?;
    eng.set_composition_sensitivity(cfg.composition_sensitivity()?)?;
    Ok((eng, cfg, sp))
}

fn hr(eng: &StarEngine) -> (f64, f64) {
    let s = eng.state();
    let l = s.lum[0];
    let r = exp(s.ln_r[0]);
    let log_l = if l > 0.0 { log10(l / LSUN) } else { f64::NAN };
    let log_teff = if l > 0.0 && r > 0.0 {
        0.25 * log10(l / (PI4 * r * r * BOLTZ_SIGMA))
    } else {
        f64::NAN
    };
    (log_l, log_teff)
}

fn write_summary_json(
    path: &Path,
    opts: &BinaryRunOptions,
    summary: &BinaryRunSummary,
) -> Result<(), Box<dyn std::error::Error>> {
    let reason_json = summary.reason.as_ref().map_or_else(
        || "null".to_owned(),
        |r| format!("\"{}\"", r.replace('\\', "\\\\").replace('"', "\\\"")),
    );
    let text = format!(
        "{{\n  \"controller\": \"mesa_limits={}\",\n  \"mesa_limits\": {},\n  \"do_rlof\": {},\n  \"varcontrol_target\": {:.17e},\n  \"mesh_delta_coeff\": {:.17e},\n  \"eps_mdot_factor\": {:.17e},\n  \"models\": {},\n  \"outcome\": \"{}\",\n  \"reason\": {reason_json},\n  \"wall_s\": {:.6},\n  \"total_retries\": {},\n  \"total_redos\": {},\n  \"max_m_tot_rel\": {:.17e},\n  \"final_period_days\": {:.17e},\n  \"final_m1_msun\": {:.17e},\n  \"final_m2_msun\": {:.17e},\n  \"final_rl1\": {:.17e},\n  \"final_rl2\": {:.17e}\n}}\n",
        opts.mesa_limits,
        opts.mesa_limits,
        opts.do_rlof,
        opts.varcontrol_target,
        opts.mesh_delta_coeff,
        opts.eps_mdot_factor,
        summary.models,
        summary.outcome,
        summary.wall_s,
        summary.total_retries,
        summary.total_redos,
        summary.max_m_tot_rel,
        summary.final_period_days,
        summary.final_masses_msun[0],
        summary.final_masses_msun[1],
        summary.final_rl_gaps[0],
        summary.final_rl_gaps[1],
    );
    fs::write(path, text)?;
    Ok(())
}

/// Runs a coupled binary evolution from parsed [`BinaryRunOptions`].
///
/// # Errors
/// Returns an error if loading models, stepping the driver, or writing outputs
/// fails.
#[allow(clippy::too_many_lines)]
pub fn run_with_options(
    opts: &BinaryRunOptions,
) -> Result<BinaryRunSummary, Box<dyn std::error::Error>> {
    fs::create_dir_all(&opts.out_dir)?;
    let (s1, cfg1, sp1) = load_star(opts, opts.m1_msun)?;
    let (s2, cfg2, sp2) = load_star(opts, opts.m2_msun)?;
    let m_tot_0 = (s1.state().dm.iter().sum::<f64>() + s1.state().inner.m)
        + (s2.state().dm.iter().sum::<f64>() + s2.state().inner.m);

    let mut ctrl = BinaryControls {
        do_jdot_gr: true,
        do_jdot_mb: true,
        do_rlof: opts.do_rlof,
        rlof: RlofControls::default(),
        accretor_overflow_terminate: opts.accretor_overflow_terminate,
        max_tries: opts.max_tries,
        ..BinaryControls::default()
    };
    ctrl.timestep.fr = opts.fr;
    ctrl.timestep.fr_limit = opts.fr_limit;

    println!(
        "controller=mesa_limits={} star1(mesa_limits={}, varcontrol_target={}, mesh_delta_coeff={}, ext_mc={}) star2(mesa_limits={}, varcontrol_target={}, mesh_delta_coeff={}, ext_mc={}) do_rlof={} eps_mdot_factor={}",
        opts.mesa_limits,
        cfg1.mesa_limits,
        cfg1.varcontrol_target,
        cfg1.mesh_delta_coeff,
        cfg1.external_mass_change,
        cfg2.mesa_limits,
        cfg2.varcontrol_target,
        cfg2.mesh_delta_coeff,
        cfg2.external_mass_change,
        opts.do_rlof,
        opts.eps_mdot_factor,
    );

    let mut drv = BinaryDriver::new(
        s1,
        s2,
        [cfg1.conv, cfg2.conv],
        [sp1, sp2],
        opts.period_days * DAY_S,
        opts.eccentricity,
        ctrl,
    )?;

    let mut tsv = String::from(TRACE_HEADER);
    let mut total_retries = 0_u64;
    let mut total_redos = 0_u64;
    let mut max_m_tot_rel = 0.0_f64;
    let mut outcome = "max_models";
    let mut reason = None;
    let t0 = Instant::now();

    for _ in 0..opts.max_models {
        let step = drv.step()?;
        let (rec, term) = match step {
            BinaryOutcome::Accepted(r) => (r, None),
            BinaryOutcome::Terminated {
                reason: why,
                record,
            } => {
                let Some(r) = record else {
                    outcome = "terminated";
                    reason = Some(why);
                    break;
                };
                (r, Some(why))
            }
        };
        total_retries += u64::from(rec.retries);
        total_redos += u64::from(rec.redos);
        let m1 = drv.state.m[0];
        let m2 = drv.state.m[1];
        let m_tot_rel = ((m1 + m2) - m_tot_0).abs() / m_tot_0;
        max_m_tot_rel = max_m_tot_rel.max(m_tot_rel);
        let lg_mdot = if rec.mtransfer_rate < 0.0 {
            log10((-rec.mtransfer_rate) * SECYER / MSUN)
        } else {
            -99.0
        };
        let s1_hr = hr(&drv.star1);
        let s2_hr = hr(&drv.star2);
        let _ = writeln!(
            tsv,
            "{}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.6e}\t{:.12e}\t{:.12e}\t{:.6}\t{}\t{}\t{:.6e}\t{:.6e}\t{:?}\t{:.9}\t{:.9}\t{:.9}\t{:.9}",
            rec.model_number,
            rec.age / SECYER,
            rec.dt / SECYER,
            rec.period / DAY_S,
            rec.separation / RSUN,
            rec.j_orb,
            m1 / MSUN,
            m2 / MSUN,
            m_tot_rel,
            rec.rl_relative_gap[0],
            rec.rl_relative_gap[1],
            lg_mdot,
            rec.redos,
            rec.retries,
            rec.jdot_gr,
            rec.jdot_mb,
            rec.dt_reason,
            s1_hr.0,
            s1_hr.1,
            s2_hr.0,
            s2_hr.1,
        );
        if let Some(why) = term {
            outcome = "terminated";
            reason = Some(why);
            break;
        }
    }

    let summary = BinaryRunSummary {
        models: drv.state.model_number,
        outcome: outcome.to_owned(),
        reason,
        wall_s: t0.elapsed().as_secs_f64(),
        total_retries,
        total_redos,
        max_m_tot_rel,
        final_period_days: drv.state.period / DAY_S,
        final_masses_msun: [drv.state.m[0] / MSUN, drv.state.m[1] / MSUN],
        final_rl_gaps: drv.state.rl_relative_gap,
    };
    fs::write(opts.out_dir.join("binary_history.tsv"), &tsv)?;
    write_summary_json(&opts.out_dir.join("summary.json"), opts, &summary)?;
    Ok(summary)
}

/// CLI entry point for `binary_run`.
///
/// # Errors
/// Returns an error if arguments are invalid or the run fails.
pub fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let opts = parse_args(args)?;
    let summary = run_with_options(&opts)?;
    println!(
        "binary_run done: models={} outcome={} wall_s={:.3} retries={} redos={} max_m_tot_rel={:.3e} P_days={:.6} m1={:.6} m2={:.6}",
        summary.models,
        summary.outcome,
        summary.wall_s,
        summary.total_retries,
        summary.total_redos,
        summary.max_m_tot_rel,
        summary.final_period_days,
        summary.final_masses_msun[0],
        summary.final_masses_msun[1],
    );
    Ok(())
}
