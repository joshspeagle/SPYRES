// SPDX-License-Identifier: GPL-3.0-or-later
//! `binary_run`: lockstep two-star binary driver CLI (`#2205`, RLOF PR (c)).
//!
//! Defaults to `mesa_limits = true`, `remesh = true`,
//! `first_model_of_run = true`, and conservative implicit Ritter RLOF
//! (`do_rlof = true`, `external_mass_change = true`,
//! `WindMassRule::MesaThreeRegion`, `EnergyForm::TotalEnergy`,
//! `eps_mdot_factor = 1.0`). Explicitly prints the active controller line and
//! writes `binary_history.tsv` and `summary.json` under `--out`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use spyres_const::{BOLTZ_SIGMA, CLIGHT, LSUN, MSUN, PI4, RSUN, SECYER};
use spyres_math::{exp, log10};
use spyres_next_binary::driver::{
    advance_orbit_step_with_rates, total_spin_j, BinaryControls, BinaryDriver,
    BinaryOutcome, BinaryState, DetachedOrbitInputs, DetachedOrbitStep,
    PointMassDriver, TidalOrbitSnapshot, WindEddingtonDiag,
};
use spyres_next_binary::jdot::{
    peters_1964_separation_cm, tauris_vanden_heuvel_2003_separation,
    SpinOrbitComponent, SpinOrbitState,
};
use spyres_next_binary::rlof::RlofControls;
use spyres_next_binary::tides::{
    compute_tidal_sync_step, initial_orbit_sync_omega, SyncMode, SyncType,
    TidalSyncParams,
};

use crate::binary_inlist::parse_binary_inlist_file;
use crate::intake::levels::{
    append_intake_lines, check_extra_groups_with_policy, declare_command_for,
    emit_intake_warnings_stderr, format_declaration_line,
    judge_replacements_for_header, load_case_replacement_declaration,
    policy_from_env, Policy,
};
use crate::intake::CaseConfig;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::Engine;
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::hooks::{
    Declaration as StarHooksDeclaration, OtherTorqueRule, OtherTorqueSlot,
    StarHooks,
};
use spyres_next_star::init_mod::StartOverrides;
use spyres_next_star::init_zams::{load_zams_file, ZamsSpec};
use spyres_next_star::mesa_limits::MesaLimitControls;
use spyres_next_star::mlt::MltOption;
use spyres_next_star::physics::EnergyForm;
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::rotation_hook::RotationHook;
use spyres_next_star::rotation_relax::uniform_j_rot;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::stops::{Phase, StateMeasure, Stops, Verdict};
use spyres_next_star::surface::Surface;
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::wind_mesh::WindMassRule;
use spyres_next_star::StarConfig;

const DAY_S: f64 = 86_400.0;
const TRACE_HEADER: &str = "model\tage_yr\tdt_yr\tP_days\ta_rsun\tJ_orb\tm1\tm2\tm_tot_rel\trl1\trl2\tlg_mdot\tredos\tretries\tjdot_gr\tjdot_mb\tdt_reason\ts1_logL\ts1_logTeff\ts2_logL\ts2_logTeff\ts1_center_h1\tdonor_index\n";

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
    /// Optional explicit cap on accepted binary models (`None` = uncapped).
    pub max_models: Option<u64>,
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
    /// Scale factor on `eps_mdot` when mass changes (`1.0` default when
    /// unset in the inlist and not explicitly overridden on the CLI).
    pub eps_mdot_factor: f64,
    /// Whether `--eps-mdot-factor` was supplied explicitly on the CLI (so it
    /// overrides the inlist value instead of deferring to it).
    pub eps_mdot_factor_explicit: bool,
    /// Terminate when accretor relative gap reaches this threshold.
    pub accretor_overflow_terminate: f64,
    /// Terminate when donor mass transfer starts or `rl_relative_gap >= 0`
    /// (`"terminate due to beginning of RLO"`).
    pub stop_on_rlo: bool,
    /// Terminate when `|a_expected - a| / a_expected` exceeds this threshold
    /// against the active analytic orbit formula.
    pub max_sep_err: Option<f64>,
    /// Maximum synchronized retries per step.
    pub max_tries: u32,
    /// Optional binary `inlist` or `inlist_project` path
    /// (`&binary_job`/`&binary_controls`).
    pub inlist_project: Option<PathBuf>,
    /// Run a full coupled evolution from `--inlist` (reading `inlist` ->
    /// `inlist_project` -> `inlist1` via `spyres-next-lab::intake`).
    pub inlist_mode: bool,
    /// Path to MESA data root (`MESA_DIR`) when using `--inlist`.
    pub mesa_dir: Option<PathBuf>,
    /// Run the orbit-alone point-mass verification mode (no stellar models).
    pub orbit_check: bool,
    /// Number of steps for `--orbit-check`.
    pub orbit_steps: u64,
    /// Fixed step size (`yr`) for `--orbit-check`.
    pub orbit_dt_yr: f64,
    /// Prescribed donor mass-transfer rate (`Msun yr^-1`, `<= 0`) for
    /// `--orbit-check`.
    pub orbit_mdot_msun_yr: f64,
    /// Prescribed per-step donor spin change (`g cm^2 s^-1`) for
    /// `--orbit-check` spin-orbit tests.
    pub orbit_ds_spin: f64,
    /// Optional MESA `binary_history.data` path for side-by-side comparison.
    pub mesa_history: Option<PathBuf>,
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
            max_models: None,
            varcontrol_target: 1.0e-3,
            mesh_delta_coeff: 1.0,
            fr: 0.01,
            fr_limit: 1.0e-3,
            mesa_limits: true,
            do_rlof: true,
            eps_mdot_factor: 1.0,
            eps_mdot_factor_explicit: false,
            accretor_overflow_terminate: 0.0,
            stop_on_rlo: false,
            max_sep_err: None,
            max_tries: 12,
            inlist_project: None,
            inlist_mode: false,
            mesa_dir: None,
            orbit_check: false,
            orbit_steps: 100,
            orbit_dt_yr: 1.0e5,
            orbit_mdot_msun_yr: 0.0,
            orbit_ds_spin: 0.0,
            mesa_history: None,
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
            "--max-models" => {
                opts.max_models = Some(parse_u64(a, next(&mut i, a)?)?);
            }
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
                opts.eps_mdot_factor_explicit = true;
            }
            "--accretor-overflow-terminate" => {
                opts.accretor_overflow_terminate =
                    parse_f64(a, next(&mut i, a)?)?;
            }
            "--stop-on-rlo" => opts.stop_on_rlo = true,
            "--max-sep-err" => {
                opts.max_sep_err = Some(parse_f64(a, next(&mut i, a)?)?);
            }
            "--max-tries" => opts.max_tries = parse_u32(a, next(&mut i, a)?)?,
            "--mesa-limits" => opts.mesa_limits = true,
            "--no-mesa-limits" => opts.mesa_limits = false,
            "--rlof" => opts.do_rlof = true,
            "--no-rlof" => opts.do_rlof = false,
            "--inlist" => {
                opts.inlist_project = Some(PathBuf::from(next(&mut i, a)?));
                opts.inlist_mode = true;
            }
            "--mesa-dir" => {
                opts.mesa_dir = Some(PathBuf::from(next(&mut i, a)?));
            }
            "--inlist-project" => {
                opts.inlist_project = Some(PathBuf::from(next(&mut i, a)?));
            }
            "--orbit-check" => opts.orbit_check = true,
            "--orbit-steps" => {
                opts.orbit_steps = parse_u64(a, next(&mut i, a)?)?;
            }
            "--orbit-dt-yr" => {
                opts.orbit_dt_yr = parse_f64(a, next(&mut i, a)?)?;
            }
            "--orbit-mdot-msun-yr" => {
                opts.orbit_mdot_msun_yr = parse_f64(a, next(&mut i, a)?)?;
            }
            "--orbit-ds-spin" => {
                opts.orbit_ds_spin = parse_f64(a, next(&mut i, a)?)?;
            }
            "--mesa-history" => {
                opts.mesa_history = Some(PathBuf::from(next(&mut i, a)?));
            }
            other => return Err(format!("unknown option `{other}`")),
        }
        i += 1;
    }
    if opts.orbit_check {
        if opts.inlist_project.is_none() {
            return Err("--orbit-check requires --inlist-project".to_owned());
        }
        return Ok(opts);
    }
    if opts.inlist_mode {
        if opts.inlist_project.is_none() {
            return Err("--inlist requires a path".to_owned());
        }
        if opts.out_dir.as_os_str().is_empty() {
            return Err("--out is required".to_owned());
        }
        return Ok(opts);
    }
    if opts.zams_path.as_os_str().is_empty() {
        return Err("--zams is required".to_owned());
    }
    if opts.out_dir.as_os_str().is_empty() {
        return Err("--out is required".to_owned());
    }
    Ok(opts)
}

/// Summary of an orbit-alone point-mass analytic verification run.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitCheckSummary {
    /// Steps executed.
    pub steps: u64,
    /// Final age (`yr`).
    pub final_age_yr: f64,
    /// Final orbital separation (`Rsun`).
    pub final_separation_rsun: f64,
    /// Final orbital period (`days`).
    pub final_period_days: f64,
    /// Final orbital angular momentum (`g cm^2 s^-1`).
    pub final_j_orb: f64,
    /// Analytic check label (`"tauris_vanden_heuvel_2003"`, `"peters_1964"`,
    /// or `"j_orb_plus_spin_conservation"`).
    pub analytic_check: &'static str,
    /// Maximum relative error against the analytic formula across all steps.
    pub max_analytic_rel_err: f64,
    /// Final relative error against the analytic formula.
    pub final_analytic_rel_err: f64,
    /// Optional final relative separation difference vs MESA
    /// `binary_history.data`.
    pub final_mesa_sep_rel_err: Option<f64>,
    /// Parsed controls that are not yet wired into coupled stellar evolution.
    pub unsupported_controls: Vec<String>,
}

fn parse_mesa_binary_history_final_sep(
    path: &Path,
) -> Result<Option<f64>, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= 6 {
        return Ok(None);
    }
    let cols: Vec<&str> = lines[5].split_whitespace().collect();
    let Some(last) = lines[6..].iter().rev().find(|l| !l.trim().is_empty())
    else {
        return Ok(None);
    };
    let map: HashMap<&str, f64> = cols
        .iter()
        .zip(last.split_whitespace())
        .filter_map(|(&k, v)| v.parse::<f64>().ok().map(|x| (k, x)))
        .collect();
    Ok(map.get("binary_separation").copied())
}

/// Runs the orbit-alone point-mass verification mode from an `inlist_project`,
/// stepping `spyres_next_binary::driver::advance_orbit_step_with_rates` and
/// reporting error against the corresponding analytic formula beside an
/// optional MESA `binary_history.data` comparison.
///
/// # Errors
/// Returns an error if parsing the inlist, stepping the orbit, or writing
/// optional outputs fails.
#[allow(clippy::too_many_lines)]
pub fn run_orbit_check(
    opts: &BinaryRunOptions,
) -> Result<OrbitCheckSummary, Box<dyn std::error::Error>> {
    let inlist_path = opts
        .inlist_project
        .as_deref()
        .ok_or("--orbit-check requires --inlist-project")?;
    let policy = policy_from_env()?;
    let warnings = match check_binary_intake(inlist_path, &policy) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("{e}");
            return Err(e.into());
        }
    };
    let cfg = parse_binary_inlist_file(inlist_path)?;
    emit_intake_warnings_stderr(&policy, &warnings);
    let m0 = cfg.masses_g();
    let r0 = [0.0_f64, 0.0_f64];
    let mut state = if let Some(sep_cm) = cfg.initial_separation_cm() {
        BinaryState::from_separation(m0, r0, sep_cm, cfg.initial_eccentricity)?
    } else {
        let p_s = cfg
            .initial_period_s()
            .ok_or("missing initial period or separation")?;
        BinaryState::from_period(m0, r0, p_s, cfg.initial_eccentricity)?
    };
    let a0_cm = state.separation;
    let a0_rsun = a0_cm / RSUN;
    let q0 = m0[0] / m0[1];
    let j0 = state.angular_momentum_j;

    let mut ctrl = cfg.to_binary_controls();
    // Analytic orbit-check runs use the requested fixed step size without
    // hard-limit rejections; soft limits remain evaluated and recorded.
    ctrl.timestep.fj_hard = -1.0;
    ctrl.timestep.fa_hard = -1.0;
    ctrl.timestep.fr_hard = -1.0;
    ctrl.timestep.fm_hard = -1.0;
    ctrl.timestep.fe_hard = -1.0;
    ctrl.timestep.fdm_hard = -1.0;
    ctrl.ignore_hard_limits_this_step = true;

    let dt_s = opts.orbit_dt_yr * SECYER;
    let mdot_g_s = opts.orbit_mdot_msun_yr * MSUN / SECYER;
    let eps = 1.0
        - cfg.mass_transfer_alpha
        - cfg.mass_transfer_beta
        - cfg.mass_transfer_delta;
    let mut s_spin = 0.0_f64;
    let mut cumulative_gr_dj = 0.0_f64;
    let mut max_rel_err = 0.0_f64;
    let mut final_rel_err = 0.0_f64;

    let analytic_check = if cfg.do_jdot_ml && !cfg.do_jdot_gr && mdot_g_s < 0.0
    {
        "tauris_vanden_heuvel_2003"
    } else if cfg.do_jdot_gr && !cfg.do_jdot_mb && mdot_g_s == 0.0 {
        if opts.orbit_ds_spin != 0.0 && cfg.do_jdot_ls {
            "j_orb_plus_spin_conservation"
        } else {
            "peters_1964"
        }
    } else {
        "j_orb_plus_spin_conservation"
    };

    for step in 0..opts.orbit_steps {
        let m_new = if mdot_g_s < 0.0 {
            [
                state.m[0] + mdot_g_s * dt_s,
                state.m[1] - mdot_g_s * eps * dt_s,
            ]
        } else {
            state.m
        };
        if !(m_new[0] > 0.0 && m_new[1] > 0.0) {
            return Err("orbit-check depleted donor mass".into());
        }
        let s_new = s_spin + opts.orbit_ds_spin;
        let spin_orbit = if cfg.do_jdot_ls && opts.orbit_ds_spin != 0.0 {
            Some(SpinOrbitState {
                doing_first_model_of_run: step == 0,
                point_mass_i: 2,
                model_twins_flag: false,
                donor: SpinOrbitComponent {
                    s_old: s_spin,
                    s_new,
                    mstar_dot: mdot_g_s,
                    am_removed: 0.0,
                    mdot_system_wind: 0.0,
                },
                accretor: SpinOrbitComponent {
                    s_old: 0.0,
                    s_new: 0.0,
                    mstar_dot: 0.0,
                    am_removed: 0.0,
                    mdot_system_wind: 0.0,
                },
                dt: dt_s,
            })
        } else {
            None
        };
        let inp = DetachedOrbitInputs {
            m_new,
            r_new: r0,
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [m_new[0] / MSUN, m_new[1] / MSUN],
            dt: dt_s,
        };
        let DetachedOrbitStep::Advanced(adv) = advance_orbit_step_with_rates(
            &state, &inp, &ctrl, mdot_g_s, None, spin_orbit, true,
        )?
        else {
            return Err("orbit-check produced non-positive J_orb".into());
        };
        state = adv.next;
        cumulative_gr_dj += state.jdot_gr * dt_s;
        if spin_orbit.is_some() && step > 0 {
            s_spin = s_new;
        }

        let rel_err = match analytic_check {
            "tauris_vanden_heuvel_2003" => {
                let q = state.m[0] / state.m[1];
                let a_exp = tauris_vanden_heuvel_2003_separation(
                    a0_rsun,
                    q0,
                    q,
                    cfg.mass_transfer_alpha,
                    cfg.mass_transfer_beta,
                    cfg.mass_transfer_delta,
                    cfg.mass_transfer_gamma,
                )?;
                ((a_exp - state.separation / RSUN) / a_exp).abs()
            }
            "peters_1964" => {
                let a_exp_cm =
                    peters_1964_separation_cm(a0_cm, m0[0], m0[1], state.age)?;
                ((a_exp_cm - state.separation) / a_exp_cm).abs()
            }
            _ => {
                let expected_j = j0 + cumulative_gr_dj;
                ((state.angular_momentum_j + s_spin) - expected_j).abs()
                    / expected_j.abs().max(1.0e-300)
            }
        };
        max_rel_err = max_rel_err.max(rel_err);
        final_rel_err = rel_err;
    }

    let final_mesa_sep_rel_err = match opts.mesa_history.as_deref() {
        Some(p) => parse_mesa_binary_history_final_sep(p)?
            .map(|a_mesa| ((a_mesa - state.separation / RSUN) / a_mesa).abs()),
        None => None,
    };

    Ok(OrbitCheckSummary {
        steps: state.model_number,
        final_age_yr: state.age / SECYER,
        final_separation_rsun: state.separation / RSUN,
        final_period_days: state.period / DAY_S,
        final_j_orb: state.angular_momentum_j,
        analytic_check,
        max_analytic_rel_err: max_rel_err,
        final_analytic_rel_err: final_rel_err,
        final_mesa_sep_rel_err,
        unsupported_controls: cfg.unsupported_controls,
    })
}

fn load_star(
    opts: &BinaryRunOptions,
    mass_msun: f64,
) -> Result<(StarEngine, StarConfig, Species), Box<dyn std::error::Error>> {
    if opts.inlist_mode
        || opts.inlist_project.is_some()
        || std::env::var_os("STAR_CASE_NAME").is_some()
    {
        return Err("binary_run::load_star is the synthetic no-inlist path; \
             suite cases must enter load_star_from_inlist"
            .into());
    }
    let mut cfg =
        StarConfig::new(&opts.net_name, opts.initial_z, opts.alpha_mlt);
    cfg.first_model_of_run = true;
    cfg.remesh = true;
    cfg.mesh_delta_coeff = opts.mesh_delta_coeff;
    cfg.varcontrol_target = opts.varcontrol_target;
    if opts.mesa_limits {
        cfg.enable_mesa_defaults();
    } else {
        cfg.mesa_limits = false;
    }
    cfg.mesa_controls = MesaLimitControls::default();
    cfg.schedule = Vec::new();
    cfg.conv.option = MltOption::Tdc(TdcControls::mesa(cfg.conv.alpha));
    if opts.do_rlof {
        cfg.external_mass_change = true;
        cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
        cfg.energy_form = EnergyForm::TotalEnergy;
    }
    let owned_pairs = crate::star_run::process_star_env_pairs()?;
    let pairs: Vec<(&str, &str)> = owned_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let eps_cli = opts
        .eps_mdot_factor_explicit
        .then_some(opts.eps_mdot_factor);
    apply_binary_star_config_with_pairs(
        None,
        &mut cfg,
        &pairs,
        opts.do_rlof,
        eps_cli,
        false,
    )?;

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
    let mut loaded = load_zams_file(&opts.zams_path, &sp, &spec)?;
    spyres_next_star::init_mod::apply_start_overrides_with_receipts(
        &mut loaded,
        &spec.overrides,
        cfg.receipts.as_ref(),
    );
    let mut state = loaded.state;
    state.dt = loaded
        .dt_next
        .ok_or("ZAMS model missing dt_next for first step")?;
    let micro = Micro::new(&cfg)?;
    let mut comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    spyres_next_star::run::seed_start_mesa_faces(&mut comps, &micro, &state)?;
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

fn center_h1(eng: &StarEngine, sp: &Species, ctl: ReportControls) -> f64 {
    Report::new(eng.state(), sp, &[], ctl).center_avg_x(sp.index("h1"))
}

fn center_he4(eng: &StarEngine, sp: &Species, ctl: ReportControls) -> f64 {
    Report::new(eng.state(), sp, &[], ctl).center_avg_x(sp.index("he4"))
}

fn spin_chi(j: f64, m: f64) -> f64 {
    if m > 0.0 {
        CLIGHT * j / (spyres_next_star::consts::G * m * m)
    } else {
        f64::NAN
    }
}

fn star_summary(
    eng: &StarEngine,
    sp: &Species,
    ctl: ReportControls,
) -> BinaryStarSummary {
    let st = eng.state();
    let rep = Report::new(st, sp, &[], ctl);
    let l_surf_erg_s = st.lum.first().copied().unwrap_or(0.0);
    let mut l_nuc_erg_s = 0.0_f64;
    let eps = &eng.physics_scratch().network().1.eps_nuc.val;
    for (k, &dm) in st.dm.iter().enumerate() {
        if let Some(&e) = eps.get(k) {
            l_nuc_erg_s += e * dm;
        }
    }
    let surface_he4 = sp.index("he4").map_or(0.0, |i| st.x.get(i, 0));
    BinaryStarSummary {
        age_yr: st.age / SECYER,
        l_surf_erg_s,
        l_nuc_erg_s,
        center_h1: rep.center_avg_x(sp.index("h1")),
        center_he4: rep.center_avg_x(sp.index("he4")),
        surface_he4,
    }
}

/// Compact per-star state visible to a [`BinaryExtrasHook`].
#[derive(Debug, Clone, Copy)]
pub struct BinaryStarSummary {
    /// Star age (`yr`).
    pub age_yr: f64,
    /// Surface luminosity (`erg s^-1`).
    pub l_surf_erg_s: f64,
    /// Total nuclear burning luminosity (`erg s^-1`).
    pub l_nuc_erg_s: f64,
    /// Central `h1` mass fraction.
    pub center_h1: f64,
    /// Central `he4` mass fraction.
    pub center_he4: f64,
    /// Surface `he4` mass fraction.
    pub surface_he4: f64,
}

/// Actions a [`BinaryExtrasHook`] can return after an accepted step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryExtrasAction {
    /// Continue evolving.
    KeepGoing,
    /// Terminate the binary run with `reason`.
    Terminate(String),
}

/// Minimal mutable binary controls exposed to a [`BinaryExtrasHook`].
pub trait BinaryFinishMut {
    /// Sets `ignore_rlof_flag`.
    fn set_ignore_rlof_flag(&mut self, flag: bool);
    /// Sets `terminate_if_l2_overflow`.
    fn set_terminate_if_l2_overflow(&mut self, flag: bool);
    /// Sets `max_implicit_abs_mdot` (`Msun yr^-1`).
    fn set_max_implicit_abs_mdot(&mut self, val_msun_yr: f64);
    /// Sets orbital period (`s`) and eccentricity (`binary_set_period_eccentricity`).
    ///
    /// # Errors
    /// Returns an error string if the orbital state is invalid.
    fn set_period_eccentricity(
        &mut self,
        period_s: f64,
        eccentricity: f64,
    ) -> Result<(), String>;
    /// Turns component `idx` (`1` or `2`) into a point-mass black hole.
    ///
    /// # Errors
    /// Returns an error string if `idx` is invalid.
    fn set_point_mass_i(&mut self, idx: usize) -> Result<(), String>;
}

impl BinaryFinishMut for BinaryDriver<NoExtras, NoExtras> {
    fn set_ignore_rlof_flag(&mut self, flag: bool) {
        BinaryDriver::set_ignore_rlof_flag(self, flag);
    }
    fn set_terminate_if_l2_overflow(&mut self, flag: bool) {
        BinaryDriver::set_terminate_if_l2_overflow(self, flag);
    }
    fn set_max_implicit_abs_mdot(&mut self, val_msun_yr: f64) {
        BinaryDriver::set_max_implicit_abs_mdot(self, val_msun_yr);
    }
    fn set_period_eccentricity(
        &mut self,
        period_s: f64,
        eccentricity: f64,
    ) -> Result<(), String> {
        BinaryDriver::set_period_eccentricity(self, period_s, eccentricity)
            .map_err(|e| e.to_string())
    }
    fn set_point_mass_i(&mut self, idx: usize) -> Result<(), String> {
        BinaryDriver::set_point_mass_i(self, idx).map_err(|e| e.to_string())
    }
}

/// Case-side callback corresponding to `extras_binary_finish_step`.
pub trait BinaryExtrasHook: Send {
    /// Called once before stepping with the initial `ignore_rlof_flag` and
    /// `initial_period_s`.
    fn on_init(&mut self, _ignore_rlof_flag: bool, _initial_period_s: f64) {}

    /// Called after each accepted step.
    ///
    /// # Errors
    /// Returns an error string on failure.
    fn finish_step(
        &mut self,
        stars: &[BinaryStarSummary; 2],
        ignore_rlof_flag: bool,
        point_mass_i: usize,
        rl_relative_gap: [f64; 2],
        initial_period_s: f64,
        drv: &mut dyn BinaryFinishMut,
    ) -> Result<BinaryExtrasAction, String>;
}

/// Factory returning an optional [`BinaryExtrasHook`] for a binary case name.
pub type BinaryExtrasFor =
    dyn Fn(&str) -> Result<Option<Box<dyn BinaryExtrasHook>>, String>;

fn write_summary_json(
    path: &Path,
    opts: &BinaryRunOptions,
    summary: &BinaryRunSummary,
    analytic_sep_rel_err: Option<f64>,
) -> Result<(), Box<dyn std::error::Error>> {
    let reason_json = summary.reason.as_ref().map_or_else(
        || "null".to_owned(),
        |r| format!("\"{}\"", r.replace('\\', "\\\\").replace('"', "\\\"")),
    );
    let analytic_json = analytic_sep_rel_err
        .map_or_else(|| "null".to_owned(), |e| format!("{e:.17e}"));
    let text = format!(
        "{{\n  \"controller\": \"mesa_limits={}\",\n  \"mesa_limits\": {},\n  \"do_rlof\": {},\n  \"varcontrol_target\": {:.17e},\n  \"mesh_delta_coeff\": {:.17e},\n  \"eps_mdot_factor\": {:.17e},\n  \"models\": {},\n  \"outcome\": \"{}\",\n  \"reason\": {reason_json},\n  \"wall_s\": {:.6},\n  \"total_retries\": {},\n  \"total_redos\": {},\n  \"max_m_tot_rel\": {:.17e},\n  \"final_period_days\": {:.17e},\n  \"final_m1_msun\": {:.17e},\n  \"final_m2_msun\": {:.17e},\n  \"final_rl1\": {:.17e},\n  \"final_rl2\": {:.17e},\n  \"analytic_sep_rel_err\": {analytic_json}\n}}\n",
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
    crate::star_run::reject_unread_star_env(crate::star_run::UNIFIED_STAR_ENV)?;
    fs::create_dir_all(&opts.out_dir)?;
    let (s1, cfg1, sp1) = load_star(opts, opts.m1_msun)?;
    let (s2, cfg2, sp2) = load_star(opts, opts.m2_msun)?;
    let sp1_chk = sp1.clone();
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

    for _ in 0..opts.max_models.unwrap_or(u64::MAX) {
        let step = drv.step()?;
        let (rec, term) = match step {
            BinaryOutcome::Accepted(r) => {
                if let Some(rc) = &cfg1.receipts {
                    if let Some(us) = rc.verify_after_step1().map_err(|v| {
                        format!(
                            "donor receipt check failed after step 1:\n{}",
                            spyres_next_star::receipts::format_violations(&v)
                        )
                    })? {
                        eprintln!("receipts (donor): verified in {us} us");
                    }
                }
                (r, None)
            }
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
        let lg_mdot = if rec.step_mtransfer_rate < 0.0 {
            log10((-rec.step_mtransfer_rate) * SECYER / MSUN)
        } else {
            -99.0
        };
        let s1_hr = hr(&drv.star1);
        let s2_hr = hr(&drv.star2);
        let s1_xc = center_h1(&drv.star1, &sp1_chk, cfg1.report);
        let _ = writeln!(
            tsv,
            "{}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.6e}\t{:.12e}\t{:.12e}\t{:.6}\t{}\t{}\t{:.6e}\t{:.6e}\t{:?}\t{:.9}\t{:.9}\t{:.9}\t{:.9}\t{:.12e}\t{}",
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
            s1_xc,
            rec.donor_index + 1,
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
    write_summary_json(
        &opts.out_dir.join("summary.json"),
        opts,
        &summary,
        None,
    )?;
    Ok(summary)
}

/// What a `run_binary_extras.f90` of MESA `26.4.1`'s binary test suite does
/// beyond MESA's test-suite hooks, by the SHA-256 of the file: whether it
/// ends the run when mass transfer starts, the largest relative error of the
/// separation it accepts, and whether it enforces wind-fed Eddington-cap
/// conservation checks. Each file was read by hand; the first two return
/// `keep_going` everywhere and add no column.
const BINARY_EXTRAS: [(&str, bool, Option<f64>, bool, bool); 6] = [
    (
        "f4f179ec30b27e8bafb3653cdec323fe6c51caaa3f148687348fbd7f5e862bb2",
        false,
        None,
        false,
        false,
    ),
    (
        "e37abffd7f346deecbd62c3bd7f904c20876469b85fe9e22b92368094ecb920c",
        false,
        None,
        false,
        false,
    ),
    (
        "758f4040da68c9249a3be339a2a12c5f48785519cd49e71685435435f8a4a229",
        true,
        Some(1e-2),
        false,
        false,
    ),
    (
        "fe3684c8587f832fd3b95d62d8860643720ff963c333943b675879f593231d9a",
        false,
        Some(1e-4),
        false,
        false,
    ),
    (
        "ff78e033f33a11475df6f441e7f2b638a85ce21bedc12189e99e1dd22238ae0a",
        false,
        None,
        true,
        false,
    ),
    // Binary finish-step hook (pre-ZAMS hold, RLOF engagement, BH transition,
    // helium depletion termination).
    (
        "1f96c306ca8421efb19655bc3b21dbb82bf42a6ee814dbfdd782586dab8584fa",
        false,
        None,
        false,
        true,
    ),
];

fn lookup_binary_extras(
    case_dir: &Path,
) -> Result<(bool, Option<f64>, bool, bool), String> {
    let path = case_dir.join("src/run_binary_extras.f90");
    let bytes =
        fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let digest = crate::sha256::hex_digest(&bytes);
    let Some((_, rlo, sep, wind_edd, needs_hook)) =
        BINARY_EXTRAS.iter().find(|e| e.0 == digest)
    else {
        return Err(format!(
            "{}: refused: the effect of this file is not known (SHA-256 \
             {digest})",
            path.display()
        ));
    };
    Ok((*rlo, *sep, *wind_edd, *needs_hook))
}

/// Checks that `opts` does what the case's `src/run_binary_extras.f90`
/// does ([`BinaryRunOptions::stop_on_rlo`],
/// [`BinaryRunOptions::max_sep_err`]).
///
/// # Errors
/// When the file cannot be read, is not one whose effect is known, or does
/// something `opts` does not ask for.
pub fn check_binary_extras(
    case_dir: &Path,
    opts: &BinaryRunOptions,
) -> Result<(), String> {
    let path = case_dir.join("src/run_binary_extras.f90");
    let (rlo, sep, _, _) = lookup_binary_extras(case_dir)?;
    if opts.stop_on_rlo != rlo || opts.max_sep_err != sep {
        return Err(format!(
            "{}: the file asks for stop_on_rlo = {rlo}, max_sep_err = \
             {sep:?}; the run has {}, {:?}",
            path.display(),
            opts.stop_on_rlo,
            opts.max_sep_err
        ));
    }
    Ok(())
}

/// Checks `&binary_job` / `&binary_controls` in `inlist_path` (and any
/// `read_extra_*_inlist` chain it names) against `policy` and any per-case
/// replacement declaration.
///
/// # Errors
/// Returns formatted `ERROR [CFG_REPLACEMENT_*]` lines when any un-bypassed
/// or stale replacement error is present.
pub fn check_binary_intake(
    inlist_path: &Path,
    policy: &Policy,
) -> Result<Vec<String>, String> {
    check_extra_groups_with_policy(inlist_path, policy)
}

#[allow(clippy::too_many_arguments)]
fn write_binary_run_txt(
    out_dir: &Path,
    mode: &str,
    case_name: &str,
    own_line: &str,
    summary: &BinaryRunSummary,
    policy: &Policy,
    warnings: &[String],
    decl: Option<&crate::intake::levels::ReplacementDeclaration>,
    j_cons_lines: &[String],
    star_switches: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut txt = String::new();
    let _ = writeln!(txt, "mode: {mode}");
    let _ = writeln!(txt, "case: {case_name}");
    let _ = writeln!(txt, "outcome: {}", summary.outcome);
    if let Some(r) = &summary.reason {
        let _ = writeln!(txt, "reason: {r}");
    }
    let _ = writeln!(txt, "models: {}", summary.models);
    let _ = writeln!(txt, "total_retries: {}", summary.total_retries);
    let _ = writeln!(txt, "total_redos: {}", summary.total_redos);
    let _ = writeln!(txt, "wall_s: {:.3}", summary.wall_s);
    let _ = writeln!(txt, "{own_line}");
    if let Some(line) = star_switches {
        let _ = writeln!(txt, "{line}");
    }
    for line in j_cons_lines {
        let _ = writeln!(txt, "{line}");
    }
    if let Some(d) = decl {
        let _ = writeln!(txt, "{}", format_declaration_line(d));
    }
    append_intake_lines(&mut txt, policy, warnings);
    fs::write(out_dir.join("run.txt"), &txt)?;
    Ok(())
}

/// Exact [`StarConfig`] and step-loop capability flags handed to `Engine::new`
/// by `binary_run` for one star.
#[derive(Debug, Clone)]
pub struct BinaryStarConfigPrep {
    /// Star configuration after `binary_run`'s overrides.
    pub cfg: StarConfig,
    /// Whether the coupled `BinaryDriver` evaluates stellar wind mass loss.
    pub donor_wind_wired: bool,
    /// Whether the binary driver initializes/evolves stellar rotation.
    pub start_rotation_wired: bool,
    /// Whether the binary driver populates and follows `auto_extend_net`.
    pub extend_net_wired: bool,
    /// Output from the single unified-defaults pass (preserving the first
    /// `resolve_core_edge()` reason line for `run.txt`).
    pub applied: crate::star_run::AppliedStarDefaults,
}

/// Reads `inlist_path` through [`CaseConfig::read_with_torque`] (matching
/// `star_run`'s `tdc = true` + declaration intake) and applies the exact
/// overrides `binary_run` performs before constructing `Engine::new`, without
/// loading a ZAMS model or building microphysics.
///
/// # Errors
/// Propagates intake parse errors or refused star settings.
pub fn prepare_binary_star_config(
    inlist_path: &Path,
    mesa_dir: &Path,
    opts: &BinaryRunOptions,
) -> Result<(CaseConfig, BinaryStarConfigPrep), Box<dyn std::error::Error>> {
    prepare_binary_star_config_with_decl(
        inlist_path,
        mesa_dir,
        opts,
        None,
        false,
    )
}

/// Applies `binary_run`'s explicit pair overrides and the shared unified star
/// defaults to `cfg` using caller-supplied `STAR_*` pairs.
///
/// The single `eps_mdot_factor` rule is: explicit CLI override wins; otherwise
/// an inlist-set `eps_mdot_factor` wins; otherwise `1.0` whenever mass changes
/// (`do_rlof || cfg.has_active_winds()`).
///
/// # Errors
/// Propagates errors from
/// [`crate::star_run::apply_unified_star_defaults_pairs`].
pub fn apply_binary_star_config_with_pairs(
    case: Option<&mut CaseConfig>,
    cfg: &mut StarConfig,
    pairs: &[(&str, &str)],
    do_rlof: bool,
    eps_mdot_factor_cli: Option<f64>,
    eps_mdot_factor_inlist_set: bool,
) -> Result<crate::star_run::AppliedStarDefaults, Box<dyn std::error::Error>> {
    cfg.first_model_of_run = true;
    cfg.external_mass_change = true;
    cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
    // Our explicit choice (not MESA's `dedt` default): total-energy form.
    cfg.energy_form = EnergyForm::TotalEnergy;
    if let Some(val) = eps_mdot_factor_cli {
        if do_rlof || cfg.has_active_winds() {
            cfg.eps_mdot_factor = val;
        }
    } else if !eps_mdot_factor_inlist_set && (do_rlof || cfg.has_active_winds())
    {
        cfg.eps_mdot_factor = 1.0;
    }
    crate::star_run::apply_unified_star_defaults_pairs(
        case,
        pairs,
        cfg,
        crate::star_run::StarRunnerKind::Binary,
        true,
    )
}

/// As [`prepare_binary_star_config`], applying an optional
/// `run_star_extras` [`StarHooksDeclaration`] before judging refused settings,
/// and accepting `use_other_torque` only when `binary_tidal_torque` is `true`
/// (i.e. the caller actually attaches the binary tidal torque hook).
///
/// # Errors
/// Propagates intake parse errors, declaration errors, or refused star
/// settings.
pub fn prepare_binary_star_config_with_decl(
    inlist_path: &Path,
    mesa_dir: &Path,
    opts: &BinaryRunOptions,
    decl: Option<&StarHooksDeclaration>,
    binary_tidal_torque: bool,
) -> Result<(CaseConfig, BinaryStarConfigPrep), Box<dyn std::error::Error>> {
    let owned_pairs = crate::star_run::process_star_env_pairs()?;
    let pairs: Vec<(&str, &str)> = owned_pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    prepare_binary_star_config_with_decl_and_pairs(
        inlist_path,
        mesa_dir,
        opts,
        decl,
        binary_tidal_torque,
        &pairs,
    )
}

/// As [`prepare_binary_star_config_with_decl`], accepting explicit `STAR_*`
/// pairs instead of reading the process environment.
///
/// # Errors
/// Propagates intake parse errors, declaration errors, or refused star
/// settings.
pub fn prepare_binary_star_config_with_decl_and_pairs(
    inlist_path: &Path,
    mesa_dir: &Path,
    opts: &BinaryRunOptions,
    decl: Option<&StarHooksDeclaration>,
    binary_tidal_torque: bool,
    pairs: &[(&str, &str)],
) -> Result<(CaseConfig, BinaryStarConfigPrep), Box<dyn std::error::Error>> {
    let torque = decl.is_some_and(crate::intake::decl_handles_other_torque)
        || binary_tidal_torque;
    let mut case =
        CaseConfig::read_with_torque(inlist_path, mesa_dir, true, torque)?;
    if let Some(d) = decl {
        case.apply_declaration(d)?;
    }
    let refused = case.report.refused_keys();
    if !refused.is_empty() {
        let mut keys: Vec<&str> = refused.iter().map(String::as_str).collect();
        keys.sort_unstable();
        return Err(format!(
            "{}: refused star setting(s): {}",
            inlist_path.display(),
            keys.join(", ")
        )
        .into());
    }
    let eps_inlist_set = case.report.lines.iter().any(|l| {
        l.group == "controls"
            && l.name == "eps_mdot_factor"
            && l.source != "default"
    });
    let eps_cli = opts
        .eps_mdot_factor_explicit
        .then_some(opts.eps_mdot_factor);
    let mut cfg = case.config.clone();
    let applied = apply_binary_star_config_with_pairs(
        Some(&mut case),
        &mut cfg,
        pairs,
        opts.do_rlof,
        eps_cli,
        eps_inlist_set,
    )?;
    cfg.extend_net = case.extend_net(opts.initial_z)?;
    let start_rotation_wired = cfg.rotation_run.is_some();
    Ok((
        case,
        BinaryStarConfigPrep {
            cfg,
            donor_wind_wired: false,
            start_rotation_wired,
            extend_net_wired: true,
            applied,
        },
    ))
}

/// Builds the binary tidal synchronization `other_torque` rule for `star1`
/// (`binary/private/binary_tides.f90:154-270`).
fn build_binary_tidal_torque(
    orbit: Arc<Mutex<TidalOrbitSnapshot>>,
    sync_type: SyncType,
    f_tid: f64,
    tidal_reduction: f64,
) -> OtherTorqueRule {
    Arc::new(move |view, extra_jdot| {
        let snap = orbit.lock().map_err(|_| {
            "binary tidal torque: poisoned orbit state".to_owned()
        })?;
        if sync_type == SyncType::HutConv
            && !snap.doing_first_model_of_run
            && snap.conv_env.is_none()
        {
            return Err(
                "binary tidal torque: HutConv missing convective envelope data"
                    .to_owned(),
            );
        }
        if sync_type == SyncType::HutConv && snap.doing_first_model_of_run {
            return Ok(());
        }
        let m_star_g = view.state.inner.m + view.state.dm.iter().sum::<f64>();
        let params = TidalSyncParams {
            sync_type,
            sync_mode: SyncMode::Uniform,
            f_tid,
            tidal_reduction,
            eccentricity: snap.eccentricity,
            period_s: snap.period_s,
            separation_cm: snap.separation_cm,
            m_star_g,
            m_companion_g: snap.m_companion_g,
            r_phot_cm: view.r_phot_cm,
            dt_s: view.dt_total,
            doing_first_model_of_run: snap.doing_first_model_of_run,
        };
        let res = compute_tidal_sync_step(
            view.i_rot,
            view.j_rot,
            view.dm_bar,
            &params,
            snap.conv_env.as_ref(),
        )
        .map_err(|e| format!("binary tidal torque: {e}"))?;
        if extra_jdot.len() != res.extra_jdot.len() {
            return Err("binary tidal torque: length mismatch".to_owned());
        }
        extra_jdot.copy_from_slice(&res.extra_jdot);
        Ok(())
    })
}

/// Enables `use_accreted_material_j` on a binary star when `do_j_accretion` is
/// set (`binary/private/run_binary_support.f90:261-263`).
fn effective_varcontrol_target(cfg: &StarConfig) -> f64 {
    if cfg.mesa_limits {
        cfg.mesa_controls.varcontrol_target
    } else {
        cfg.varcontrol_target
    }
}

fn apply_binary_j_accretion(cfg: &mut StarConfig, do_j_accretion: bool) {
    if do_j_accretion {
        cfg.use_accreted_material_j = true;
    }
}

fn format_binary_initial_y(
    label: &str,
    loaded_initial_y: f64,
    zams_path: &Path,
) -> String {
    format!(
        "binary_initial_y: {label}={loaded_initial_y} (loaded ZAMS model: {})",
        zams_path.display()
    )
}

fn format_binary_star_switches(
    cfg: &StarConfig,
    core_edge_lines: &[(&str, Option<&str>)],
    initial_y_lines: &[String],
) -> String {
    let mut lines = Vec::with_capacity(initial_y_lines.len() + 8);
    lines.extend(initial_y_lines.iter().cloned());
    for l in crate::star_run::format_unified_star_run_txt_lines(
        crate::star_run::StarRunnerKind::Binary,
        cfg,
        None,
        None,
    ) {
        if !l.starts_with("core_edge: ") {
            lines.push(l);
        }
    }
    for &(label, ce) in core_edge_lines {
        if let Some(reason) = ce {
            lines.push(format!("{label}: {reason}"));
        } else {
            lines.push(format!("{label}: core edge: off"));
        }
    }
    lines.join("\n")
}

struct LoadedBinaryStar {
    eng: StarEngine,
    cfg: StarConfig,
    micro: Micro,
    sp: Species,
    case: CaseConfig,
    max_model_number: Option<u64>,
    stops: Stops,
    warnings: Vec<String>,
    other_wind: Option<spyres_next_star::hooks::OtherWindRule>,
    active_torque: Option<OtherTorqueRule>,
    tidal_slot: Option<spyres_next_star::rotation::TidalSlot>,
    j_ledger: Option<spyres_next_star::rotation::JLedger>,
    initial_y_line: String,
    core_edge_use: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn build_binary_star_engine(
    cfg: &StarConfig,
    micro: &Micro,
    state: spyres_next_engine::state::State,
    case: &CaseConfig,
    tidal_slot: Option<spyres_next_star::rotation::TidalSlot>,
    active_torque: Option<OtherTorqueRule>,
    other_wind_present: bool,
) -> Result<
    (StarEngine, Option<spyres_next_star::rotation::JLedger>),
    Box<dyn std::error::Error>,
> {
    let mut comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    if let Some(rc) = &cfg.receipts {
        use spyres_next_star::receipts::ReceiptValue;
        let at = "crates/spyres-next-lab/src/binary_run.rs:1460";
        if cfg.use_accreted_material_j {
            if cfg.rotation.is_some() {
                rc.take(
                    "use_accreted_material_j",
                    ReceiptValue::Bool(true),
                    "binary_run",
                    at,
                );
            } else {
                rc.wait(
                    "use_accreted_material_j",
                    "rotation enabled with do_j_accretion",
                    "binary_run",
                    at,
                );
            }
        } else {
            rc.take(
                "use_accreted_material_j",
                ReceiptValue::Bool(false),
                "binary_run",
                at,
            );
        }
    }
    let j_ledger = cfg.rotation.map(|(rot, mut j_lost)| {
        if cfg.use_accreted_material_j {
            j_lost.use_accreted_material_j = true;
            j_lost.accreted_material_j = Some(cfg.accreted_material_j);
        }
        spyres_next_star::rotation::install(&mut comps, rot, j_lost)
    });
    comps.physics.tidal = tidal_slot;
    if let (Some(m), Some(r)) =
        (comps.mesh.rotation.as_mut(), &cfg.rotation_run)
    {
        m.omega_function_weight = r.omega_function_weight;
    }
    if cfg.rotation.is_some() {
        let run = cfg
            .rotation_run
            .as_ref()
            .ok_or("rotation without its run settings")?;
        let eos = micro
            .eos
            .fast()
            .cloned()
            .ok_or("rotation mixing needs the fast EOS")?;
        let tau_surf = cfg
            .surface
            .t_tau()
            .map(spyres_next_star::surface::TTau::tau_surf)
            .ok_or("rotation mixing needs T-tau surface")?;
        let mut hook = RotationHook::new(
            run,
            eos,
            Arc::clone(&micro.net),
            cfg.kap.clone(),
            tau_surf,
        );
        hook.phot_surface = match &cfg.surface {
            Surface::TTau(t) => Some((
                t.relation,
                cfg.live
                    .as_ref()
                    .map_or(t.tau_factor, |l| l.get().tau_factor),
                t.tau_base,
            )),
            _ => None,
        };
        hook.other_torque = active_torque.map(OtherTorqueSlot);
        hook.brunt_b_smoothing = cfg.brunt_b_smoothing;
        comps.transport.rotation_hook = Some(hook);
        if let Some(rc) = &cfg.receipts {
            use spyres_next_star::receipts::ReceiptValue;
            let read_bool = |key: &str| {
                case.report
                    .lines
                    .iter()
                    .rev()
                    .find(|l| l.group == "star_job" && l.name == key)
                    .is_some_and(|l| {
                        let v = l.value.trim().to_ascii_lowercase();
                        v == ".true." || v == "true" || v == "t"
                    })
            };
            let at = "crates/spyres-next-lab/src/binary_run.rs:1291";
            rc.take(
                "new_rotation_flag",
                ReceiptValue::Bool(read_bool("new_rotation_flag")),
                "binary_run",
                at,
            );
            rc.take(
                "change_rotation_flag",
                ReceiptValue::Bool(read_bool("change_rotation_flag")),
                "binary_run",
                at,
            );
            rc.take(
                "use_other_wind",
                ReceiptValue::Bool(other_wind_present),
                "binary_run",
                at,
            );
            let win = cfg.surf_avg_window();
            rc.take(
                "surf_avg_tau_min",
                ReceiptValue::Float(win.tau_min),
                "binary_run",
                at,
            );
            rc.take(
                "surf_avg_tau",
                ReceiptValue::Float(win.tau_max),
                "binary_run",
                at,
            );
        }
    }
    spyres_next_star::run::seed_start_mesa_faces(&mut comps, micro, &state)?;
    let nucls = nuclides(&species_of_net(&cfg.net_name)?);
    let mut eng =
        Engine::new(comps, NoExtras, state, cfg.engine_settings(nucls)?)?;
    eng.set_composition_sensitivity(cfg.composition_sensitivity()?)?;
    Ok((eng, j_ledger))
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn try_extend_binary_star(
    label: &str,
    eng: &mut StarEngine,
    cfg: &StarConfig,
    micro: &Micro,
    case: &CaseConfig,
    tidal_slot: Option<spyres_next_star::rotation::TidalSlot>,
    active_torque: Option<OtherTorqueRule>,
    other_wind_present: bool,
) -> Result<
    Option<(
        StarEngine,
        StarConfig,
        Micro,
        Stops,
        Option<spyres_next_star::rotation::JLedger>,
        spyres_next_star::extend_net::NetChange,
    )>,
    Box<dyn std::error::Error>,
> {
    let next_net = cfg.extend_net.as_ref().and_then(|ax| {
        ax.nets
            .next_net(
                &cfg.net_name,
                eng.state(),
                &micro.net.species,
                cfg.report,
            )
            .map(str::to_owned)
    });
    let Some(to) = next_net else {
        return Ok(None);
    };
    if let Some(rc) = &cfg.receipts {
        rc.take(
            "auto_extend_net",
            spyres_next_star::receipts::ReceiptValue::Bool(true),
            "binary_run",
            concat!(file!(), ":", line!()),
        );
    }
    let t_change = Instant::now();
    let mut new_cfg = cfg.clone();
    new_cfg.set_network(&to);
    let (cur_derived, _) = micro.evaluate(eng.state())?;
    let (new_micro, new_state, mut change) =
        spyres_next_star::run::extend_net_state(
            cfg,
            micro,
            &new_cfg,
            eng.state(),
            &cur_derived,
        )?;
    let snap = eng.snapshot();
    let (mut new_eng, new_j_ledger) = build_binary_star_engine(
        &new_cfg,
        &new_micro,
        new_state,
        case,
        tidal_slot,
        active_torque,
        other_wind_present,
    )?;
    spyres_next_star::run::carry_components(&mut new_eng, &snap)?;
    let mut new_stops = new_cfg.stops.clone();
    let skipped = new_stops.resolve(|n| new_micro.net.species.index(n));
    for sp_name in &skipped {
        eprintln!(
            "{label}: stop skipped: species '{sp_name}' is not in network {}",
            new_cfg.net_name
        );
    }
    change.wall_s = t_change.elapsed().as_secs_f64();
    eprintln!(
        "{label}: {}",
        spyres_next_star::run::format_net_change(&change)
    );
    Ok(Some((
        new_eng,
        new_cfg,
        new_micro,
        new_stops,
        new_j_ledger,
        change,
    )))
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn load_star_from_inlist(
    label: &str,
    inlist_path: &Path,
    mesa_dir: &Path,
    zams_override: &Path,
    mass_msun: f64,
    opts: &BinaryRunOptions,
    policy: &Policy,
    hooks_for: Option<&crate::star_run::HooksFor>,
    binary_torque: Option<OtherTorqueRule>,
    initial_sync_period_s: Option<f64>,
    tidal_slot: Option<spyres_next_star::rotation::TidalSlot>,
    do_j_accretion: bool,
) -> Result<LoadedBinaryStar, Box<dyn std::error::Error>> {
    let hooks = match hooks_for {
        Some(f) => {
            let probe = CaseConfig::read_with(inlist_path, mesa_dir, true)?;
            let env_case = std::env::var("STAR_CASE_NAME").ok();
            let name = crate::intake::start::case_name(
                inlist_path,
                env_case.as_deref(),
            );
            f(&name, &probe.report)?
        }
        None => None,
    };
    let hooks_decl = hooks.as_deref().map(StarHooks::declaration);
    let active_torque = match (
        binary_torque,
        hooks.as_deref().and_then(StarHooks::other_torque),
    ) {
        (Some(_), Some(_)) => {
            return Err(
                "both binary tidal torque and case other_torque hook are active"
                    .into(),
            );
        }
        (Some(t), None) | (None, Some(t)) => Some(t),
        (None, None) => None,
    };
    let decl = load_case_replacement_declaration(inlist_path)?;
    let (case, prep) = prepare_binary_star_config_with_decl(
        inlist_path,
        mesa_dir,
        opts,
        hooks_decl,
        active_torque.is_some(),
    )?;
    let header_name = inlist_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let (mut rep_warnings, rep_errors) = judge_replacements_for_header(
        header_name,
        &case.report.replacements,
        policy,
        decl.as_ref(),
    );
    if !rep_errors.is_empty() {
        let cmd = declare_command_for(inlist_path);
        let msg = format!(
            "undeclared replacement(s) (run `{cmd}`, accept finding_id, or pass STAR_LIVE_DANGEROUSLY=1):\n{}",
            rep_errors.join("\n")
        );
        eprintln!("{msg}");
        return Err(msg.into());
    }
    rep_warnings.extend(case.report.format_unreceipted_warnings());
    if let Some(summary) = case.report.format_unreceipted_summary() {
        rep_warnings.push(summary);
    }
    let mut cfg = prep.cfg;
    let core_edge_use = prep.applied.core_edge_use;
    let prev_use_acc_j = cfg.use_accreted_material_j;
    apply_binary_j_accretion(&mut cfg, do_j_accretion);
    let mut receipt_exps = case.receipt_expectations();
    let has_acc_j_exp = receipt_exps
        .iter()
        .any(|e| e.name.eq_ignore_ascii_case("use_accreted_material_j"));
    if do_j_accretion && !has_acc_j_exp {
        receipt_exps.push(spyres_next_star::receipts::Expectation {
            group: "controls",
            name: "use_accreted_material_j".to_owned(),
            value: spyres_next_star::receipts::ReceiptValue::Bool(true),
            source: "binary_controls:do_j_accretion".to_owned(),
            waiting_on: None,
        });
    }
    if !receipt_exps.is_empty() {
        let rc = spyres_next_star::receipts::ReceiptHandle::new(receipt_exps);
        if do_j_accretion && has_acc_j_exp && !prev_use_acc_j {
            rc.record_override(
                "use_accreted_material_j",
                spyres_next_star::receipts::ReceiptValue::Bool(false),
                spyres_next_star::receipts::ReceiptValue::Bool(true),
                "binary_controls:do_j_accretion",
                "crates/spyres-next-lab/src/binary_run.rs:1334",
            );
        }
        cfg.receipts = Some(rc);
    }

    let zams_path = if zams_override.as_os_str().is_empty() {
        mesa_dir.join("data/star_data/zams_models/zams_z2m2_y28.data")
    } else {
        zams_override.to_path_buf()
    };
    let sp = Species::of_net_in_dir(
        &cfg.net_name,
        cfg.special_rates.dir.as_deref(),
    )?;
    let spec = ZamsSpec {
        initial_mass: mass_msun,
        initial_z: opts.initial_z,
        initial_y: opts.initial_y,
        overrides: crate::intake::start::parse_start_overrides(&case.report)?,
    };
    let (mut loaded, zams_hdr) =
        spyres_next_star::init_zams::load_zams_file_with_header(
            &zams_path, &sp, &spec,
        )?;
    let initial_y_line =
        format_binary_initial_y(label, zams_hdr.initial_y, &zams_path);
    spyres_next_star::init_mod::apply_start_overrides_with_receipts(
        &mut loaded,
        &spec.overrides,
        cfg.receipts.as_ref(),
    );
    let mut relaxed_start = false;
    if let Some(rz) = crate::intake::start::parse_relax_z(&case.report)? {
        let mut op = spyres_next_star::relax_ops::RelaxZ::new(
            rz.new_z, rz.dlnz, rz.minq, rz.maxq,
        );
        let mut rcfg = crate::intake::start::relax_config(&cfg);
        rcfg.rotation = None;
        rcfg.rotation_run = None;
        rcfg.receipts = None;
        rcfg.first_model_of_run = !relaxed_start;
        let (ro, _) = spyres_next_star::relax::relax::<Exact>(
            &rcfg,
            loaded.state,
            &mut op,
        )?;
        if let Some(rc) = &cfg.receipts {
            use spyres_next_star::relax::RelaxOp as _;
            op.record_op_receipts(rc);
        }
        relaxed_start |= ro.steps > 0;
        eprintln!(
            "relax_Z: {} -> new_Z={} in {} steps",
            inlist_path.display(),
            rz.new_z,
            ro.steps
        );
        loaded.state = ro.final_state;
        loaded.dt_next = Some(loaded.state.dt);
    }
    if let Some(ry) = crate::intake::start::parse_relax_y(&case.report)? {
        let mut op = spyres_next_star::relax_ops::RelaxY::new(
            ry.new_y, ry.dy, ry.minq, ry.maxq,
        );
        let mut rcfg = crate::intake::start::relax_config(&cfg);
        rcfg.rotation = None;
        rcfg.rotation_run = None;
        rcfg.receipts = None;
        rcfg.first_model_of_run = !relaxed_start;
        let (ro, _) = spyres_next_star::relax::relax::<Exact>(
            &rcfg,
            loaded.state,
            &mut op,
        )?;
        if let Some(rc) = &cfg.receipts {
            use spyres_next_star::relax::RelaxOp as _;
            op.record_op_receipts(rc);
        }
        let _ = relaxed_start;
        eprintln!(
            "relax_Y: {} -> new_Y={} in {} steps",
            inlist_path.display(),
            ry.new_y,
            ro.steps
        );
        loaded.state = ro.final_state;
        loaded.dt_next = Some(loaded.state.dt);
    }
    let mut state = loaded.state;
    let other_wind_rule = hooks.as_deref().and_then(StarHooks::other_wind);
    let micro = Micro::new(&cfg)?;
    // Mirror `star_run.rs:2624`: initialize uniform rotation before building
    // the star engine, then optionally sync to the initial orbit period.
    if let (Some(run), Some((rot, _))) = (&cfg.rotation_run, cfg.rotation) {
        let omega_crit = if state.j_rot.is_none()
            && run.near_zams.is_none()
            && matches!(
                run.start,
                Some(
                    spyres_next_star::rotation_run::UniformOmega::OmegaDivOmegaCrit(
                        _
                    )
                )
            ) {
            Some(spyres_next_star::rotation_run::eval_start_omega_crit(
                &cfg,
                &state,
                &sp,
                &micro.kap,
                &rot.controls,
            )?)
        } else {
            None
        };
        run.start_rotation_with_omega_crit(
            &mut state,
            &rot.controls,
            omega_crit,
            cfg.receipts.as_ref(),
        )?;
        if let Some(p_s) = initial_sync_period_s {
            let omega_orb = initial_orbit_sync_omega(p_s)?;
            state.j_rot = Some(uniform_j_rot::<Exact>(
                &state,
                omega_orb,
                spyres_next_star::consts::G,
                &rot.controls,
            ));
        }
    }
    state.dt = loaded
        .dt_next
        .ok_or("ZAMS model missing dt_next for first step")?;
    let (eng, j_ledger) = build_binary_star_engine(
        &cfg,
        &micro,
        state,
        &case,
        tidal_slot.clone(),
        active_torque.clone(),
        other_wind_rule.is_some(),
    )?;
    let mut stops = cfg.stops.clone();
    let skipped = stops.resolve(|n| sp.index(n));
    for sp_name in &skipped {
        eprintln!(
            "{label}: stop skipped: species '{sp_name}' is not in network {}",
            cfg.net_name
        );
    }
    let max_model_number = case.stops.max_model_number;
    Ok(LoadedBinaryStar {
        eng,
        cfg,
        micro,
        sp,
        case,
        max_model_number,
        stops,
        warnings: rep_warnings,
        other_wind: other_wind_rule,
        active_torque,
        tidal_slot,
        j_ledger,
        initial_y_line,
        core_edge_use,
    })
}

/// Runs a binary directly from a MESA `inlist` file
/// (`inlist` -> `inlist_project` -> `inlist1`[, `inlist2`] via
/// [`CaseConfig::read`]), reading replacement [`Policy`] from the environment
/// (`STAR_LIVE_DANGEROUSLY`, `CFG_*` tokens in `STAR_ALLOW_MISSING`).
///
/// # Errors
/// Returns an error if parsing the binary or stellar inlists fails, any
/// undeclared or stale replacement error is present, any active binary control
/// is unsupported, loading the ZAMS start fails, or stepping/writing outputs
/// fails.
#[allow(clippy::type_complexity)]
pub fn run_from_inlist(
    opts: &BinaryRunOptions,
) -> Result<
    (BinaryRunSummary, Option<f64>, Option<f64>),
    Box<dyn std::error::Error>,
> {
    let policy = policy_from_env()?;
    run_from_inlist_with_policy(opts, &policy)
}

/// As [`run_from_inlist`], using an explicit replacement [`Policy`].
///
/// # Errors
/// As [`run_from_inlist`].
#[allow(clippy::type_complexity)]
pub fn run_from_inlist_with_policy(
    opts: &BinaryRunOptions,
    policy: &Policy,
) -> Result<
    (BinaryRunSummary, Option<f64>, Option<f64>),
    Box<dyn std::error::Error>,
> {
    run_from_inlist_with_hooks(opts, policy, None)
}

/// As [`run_from_inlist_with_policy`], attaching case-side star hooks from
/// `hooks_for` (matched by `STAR_CASE_NAME` when set, else by each star
/// inlist's parent directory) before judging refused star settings.
///
/// # Errors
/// As [`run_from_inlist`], and when `hooks_for` fails or supplies a second
/// `other_torque` hook alongside binary tidal synchronization.
#[allow(clippy::too_many_lines, clippy::type_complexity)]
pub fn run_from_inlist_with_hooks(
    opts: &BinaryRunOptions,
    policy: &Policy,
    hooks_for: Option<&crate::star_run::HooksFor>,
) -> Result<
    (BinaryRunSummary, Option<f64>, Option<f64>),
    Box<dyn std::error::Error>,
> {
    run_from_inlist_with_hooks_and_extras(opts, policy, hooks_for, None)
}

/// As [`run_from_inlist_with_hooks`], also attaching an optional
/// [`BinaryExtrasFor`] factory for `extras_binary_finish_step`.
///
/// # Errors
/// As [`run_from_inlist_with_hooks`], and when the binary extras file requires
/// a hook that was not supplied.
#[allow(clippy::too_many_lines, clippy::type_complexity)]
pub fn run_from_inlist_with_hooks_and_extras(
    opts: &BinaryRunOptions,
    policy: &Policy,
    hooks_for: Option<&crate::star_run::HooksFor>,
    binary_extras_for: Option<&BinaryExtrasFor>,
) -> Result<
    (BinaryRunSummary, Option<f64>, Option<f64>),
    Box<dyn std::error::Error>,
> {
    crate::star_run::reject_unread_star_env(crate::star_run::UNIFIED_STAR_ENV)?;
    const PM_HEADER: &str = "model_number\tage\tdt_yr\tperiod_days\tbinary_separation\tstar_1_mass\tstar_2_mass\tlg_mtransfer_rate\tJ_orb\tJdot\tJdot_gr\tJdot_ml\tJdot_ls\tJdot_mb\tredos\tretries\tdt_reason\ts1_logL\ts1_logTeff\trl_relative_overflow_1\ts1_center_h1\n";

    let inlist_path = opts
        .inlist_project
        .as_deref()
        .ok_or("--inlist requires a path")?;
    let mut all_warnings = match check_binary_intake(inlist_path, policy) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("{e}");
            return Err(e.into());
        }
    };
    let bcfg = parse_binary_inlist_file(inlist_path)?;
    if !bcfg.unsupported_controls.is_empty() {
        return Err(format!(
            "unsupported binary controls in {}: {}",
            inlist_path.display(),
            bcfg.unsupported_controls.join(", ")
        )
        .into());
    }

    let case_dir = inlist_path.parent().unwrap_or_else(|| Path::new("."));
    check_binary_extras(case_dir, opts)?;
    let (_, _, check_wind_edd, needs_finish_hook) =
        lookup_binary_extras(case_dir)?;
    let env_case = std::env::var("STAR_CASE_NAME").ok();
    let case_name =
        crate::intake::start::case_name(inlist_path, env_case.as_deref());
    let mut binary_extras = match binary_extras_for {
        Some(f) => f(&case_name)?,
        None => None,
    };
    if needs_finish_hook && binary_extras.is_none() {
        return Err(format!(
            "{}: run_binary_extras.f90 requires a BinaryExtrasHook, but none \
             was attached",
            case_dir.display()
        )
        .into());
    }
    let inlist1_path = case_dir.join(&bcfg.inlist_names[0]);
    let mesa_dir = opts
        .mesa_dir
        .clone()
        .or_else(|| std::env::var_os("MESA_DIR").map(PathBuf::from))
        .ok_or("--mesa-dir or MESA_DIR is required for --inlist")?;

    let init_period_s = bcfg.initial_period_s();
    let make_orbit_snap = |m_comp_msun: f64| {
        Arc::new(Mutex::new(TidalOrbitSnapshot {
            period_s: init_period_s.unwrap_or(1.0),
            separation_cm: bcfg.initial_separation_cm().unwrap_or(0.0),
            m_companion_g: m_comp_msun * MSUN,
            eccentricity: bcfg.initial_eccentricity,
            doing_first_model_of_run: true,
            conv_env: None,
        }))
    };
    let tidal_orbit = if bcfg.do_tidal_sync {
        Some(make_orbit_snap(bcfg.m2_msun))
    } else {
        None
    };
    let tidal_orbit_2 = if bcfg.evolve_both_stars && bcfg.do_tidal_sync {
        Some(make_orbit_snap(bcfg.m1_msun))
    } else {
        None
    };
    let torque_rule = tidal_orbit.as_ref().map(|slot| {
        build_binary_tidal_torque(
            Arc::clone(slot),
            bcfg.sync_type_1,
            bcfg.f_tid_1,
            bcfg.tidal_reduction,
        )
    });
    let torque_rule_2 = tidal_orbit_2.as_ref().map(|slot| {
        build_binary_tidal_torque(
            Arc::clone(slot),
            bcfg.sync_type_2,
            bcfg.f_tid_2,
            bcfg.tidal_reduction,
        )
    });
    let sync_period_1 = bcfg
        .do_initial_orbit_sync_1
        .then_some(init_period_s)
        .flatten();
    let sync_period_2 = (bcfg.evolve_both_stars
        && bcfg.do_initial_orbit_sync_2)
        .then_some(init_period_s)
        .flatten();
    let tidal_slots = if bcfg.use_tidal_deformation {
        spyres_next_binary::RocheDeformationTables::global()?;
        [
            Some(spyres_next_star::rotation::TidalSlot::default()),
            Some(spyres_next_star::rotation::TidalSlot::default()),
        ]
    } else {
        [None, None]
    };
    let LoadedBinaryStar {
        eng: eng1,
        cfg: mut cfg1,
        micro: mut micro1,
        sp: sp1,
        case: case1,
        max_model_number: stop1,
        stops: mut stops1,
        warnings: w1,
        other_wind: wind1,
        active_torque: active_torque1,
        tidal_slot: tidal_slot1,
        j_ledger: j_ledger1,
        initial_y_line: initial_y_line1,
        core_edge_use: core_edge_use1,
    } = load_star_from_inlist(
        "star1",
        &inlist1_path,
        &mesa_dir,
        &opts.zams_path,
        bcfg.m1_msun,
        opts,
        policy,
        hooks_for,
        torque_rule,
        sync_period_1,
        tidal_slots[0].clone(),
        bcfg.do_j_accretion,
    )?;
    all_warnings.extend(w1);
    let mut sp1_chk = sp1.clone();

    let mut ctrl = bcfg.to_binary_controls();
    ctrl.do_rlof = opts.do_rlof;
    ctrl.max_tries = opts.max_tries;
    if opts.accretor_overflow_terminate != 0.0 {
        ctrl.accretor_overflow_terminate = opts.accretor_overflow_terminate;
    }
    let vc1 = effective_varcontrol_target(&cfg1);
    ctrl.star_varcontrol_targets = [vc1, vc1];

    fs::create_dir_all(&opts.out_dir)?;

    let stop_flag = crate::star_run::install_stop_handler();
    let flush_interval = Duration::from_secs(10);
    if bcfg.evolve_both_stars {
        let inlist2_path = case_dir.join(&bcfg.inlist_names[1]);
        let LoadedBinaryStar {
            eng: eng2,
            cfg: mut cfg2,
            micro: mut micro2,
            sp: sp2,
            case: case2,
            max_model_number: stop2,
            stops: mut stops2,
            warnings: w2,
            other_wind: wind2,
            active_torque: active_torque2,
            tidal_slot: tidal_slot2,
            j_ledger: j_ledger2,
            initial_y_line: initial_y_line2,
            core_edge_use: core_edge_use2,
        } = load_star_from_inlist(
            "star2",
            &inlist2_path,
            &mesa_dir,
            &opts.zams_path,
            bcfg.m2_msun,
            opts,
            policy,
            hooks_for,
            torque_rule_2,
            sync_period_2,
            tidal_slots[1].clone(),
            bcfg.do_j_accretion,
        )?;
        all_warnings.extend(w2);
        let mut sp2_chk = sp2.clone();
        emit_intake_warnings_stderr(policy, &all_warnings);
        let period_s = match bcfg.initial_period_s() {
            Some(p) => p,
            None => {
                let sep_cm = bcfg
                    .initial_separation_cm()
                    .ok_or("missing initial period or separation")?;
                spyres_next_binary::orbit::period_from_separation(
                    bcfg.m1_msun * MSUN,
                    bcfg.m2_msun * MSUN,
                    sep_cm,
                )?
            }
        };
        if let Some(ex) = binary_extras.as_mut() {
            ex.on_init(ctrl.ignore_rlof_flag, period_s);
        }
        let mut j_ledger1_for_log = j_ledger1.clone();
        let mut j_ledger2_for_log = j_ledger2.clone();
        let mut omega_fallback_tries1 = 0_u64;
        let mut omega_fallback_tries2 = 0_u64;
        let wind1_present = wind1.is_some();
        let wind2_present = wind2.is_some();
        let tidal_orbit1_keep = tidal_orbit.clone();
        let tidal_orbit2_keep = tidal_orbit_2.clone();
        ctrl.star_varcontrol_targets[1] = effective_varcontrol_target(&cfg2);
        let mut drv = BinaryDriver::new(
            eng1,
            eng2,
            [cfg1.conv, cfg2.conv],
            [sp1, sp2],
            period_s,
            bcfg.initial_eccentricity,
            ctrl,
        )?
        .with_tidal_slots(tidal_slots)
        .with_tidal_orbits([tidal_orbit, tidal_orbit_2])
        .with_j_ledgers([j_ledger1, j_ledger2])
        .with_wind_configs([Some(cfg1.clone()), Some(cfg2.clone())])
        .with_other_wind(0, wind1)
        .with_other_wind(1, wind2);
        let m_tot_0 = drv.state.m[0] + drv.state.m[1];
        let j_orb_0 = drv.state.angular_momentum_j;
        let s1_0 = total_spin_j(drv.star1.state())?;
        let s2_0 = total_spin_j(drv.star2.state())?;
        let mut step1_j: Option<(f64, Option<f64>, Option<f64>)> = None;
        let mut cum_wind_am_loss_post1 = 0.0_f64;
        let mut cum_other_jdot_dt_post1 = 0.0_f64;
        let mut cum_hook_j_reset_post1 = 0.0_f64;
        let mut frozen_s1: Option<f64> = None;
        let mut frozen_s2: Option<f64> = None;
        let mut max_j_cons_rel = 0.0_f64;
        let mut max_j_cons_model = 0_u64;
        let j_tot_0_opt = match (s1_0, s2_0) {
            (Some(a), Some(b)) => Some(j_orb_0 + a + b),
            _ => None,
        };
        let mut am_file = if j_tot_0_opt.is_some() {
            let mut f = BufWriter::new(fs::File::create(
                opts.out_dir.join("am_trace.tsv"),
            )?);
            f.write_all(
                b"model\tage_yr\tP_days\tJ_orb\ts1_J\ts2_J\tjdot_ls\twind_am_loss\trel_err_post1\n",
            )?;
            Some(f)
        } else {
            None
        };
        let max_models = stop1
            .into_iter()
            .chain(stop2)
            .chain(opts.max_models)
            .min()
            .unwrap_or(u64::MAX);
        let mut hist_file = BufWriter::new(fs::File::create(
            opts.out_dir.join("binary_history.tsv"),
        )?);
        if j_tot_0_opt.is_some() {
            hist_file.write_all(TRACE_HEADER.trim_end().as_bytes())?;
            hist_file.write_all(
                b"\ts1_center_he4\ts2_center_he4\tJ_total\ts1_J\ts2_J\ts1_chi\ts2_chi\n",
            )?;
        } else {
            hist_file.write_all(TRACE_HEADER.as_bytes())?;
        }
        hist_file.flush()?;
        let mut last_flush = Instant::now();
        let mut row_buf = String::with_capacity(256);
        let mut streamed_rows = 0_u64;
        let mut total_retries = 0_u64;
        let mut total_redos = 0_u64;
        let mut max_m_tot_rel = 0.0_f64;
        let mut outcome = "max_models";
        let mut reason = None;
        let mut net_change_lines: Vec<String> = Vec::new();
        let mut collapse_lines: Vec<String> = Vec::new();
        let t0 = Instant::now();

        for _ in 0..max_models {
            if stop_flag.load(Ordering::Relaxed) {
                outcome = "stopped";
                reason = Some(format!(
                    "stopped from outside at model {}",
                    drv.state.model_number
                ));
                break;
            }
            let cap1 =
                stops1.age_cap(drv.star1.state().age, drv.star1.state().dt);
            let cap2 =
                stops2.age_cap(drv.star2.state().age, drv.star2.state().dt);
            if cap1.is_some_and(|c| c <= 0.0) {
                outcome = "terminated";
                reason = Some("star 1 stop: max_age".to_owned());
                break;
            }
            if cap2.is_some_and(|c| c <= 0.0) {
                outcome = "terminated";
                reason = Some("star 2 stop: max_age".to_owned());
                break;
            }
            let age_cap = match (cap1, cap2) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let step = drv.step_with_cap(age_cap)?;
            let (rec, term) = match step {
                BinaryOutcome::Accepted(r) => {
                    if let Some(rc) = &cfg1.receipts {
                        if let Some(us) = rc.verify_after_step1().map_err(|v| {
                            format!(
                                "star 1 receipt check failed after step 1:\n{}",
                                spyres_next_star::receipts::format_violations(&v)
                            )
                        })? {
                            eprintln!("receipts (star 1): verified in {us} us");
                        }
                    }
                    if let Some(rc) = &cfg2.receipts {
                        if let Some(us) = rc.verify_after_step1().map_err(|v| {
                            format!(
                                "star 2 receipt check failed after step 1:\n{}",
                                spyres_next_star::receipts::format_violations(&v)
                            )
                        })? {
                            eprintln!("receipts (star 2): verified in {us} us");
                        }
                    }
                    (r, None)
                }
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
            if drv.point_mass_i() != 1 {
                if let Some((
                    new_eng,
                    new_cfg,
                    new_micro,
                    new_stops,
                    new_j_ledger,
                    change,
                )) = try_extend_binary_star(
                    "star 1",
                    &mut drv.star1,
                    &cfg1,
                    &micro1,
                    &case1,
                    tidal_slot1.clone(),
                    active_torque1.clone(),
                    wind1_present,
                )? {
                    if let Some(old_l) = &j_ledger1_for_log {
                        omega_fallback_tries1 += old_l.omega_fallback_tries();
                    }
                    drv.replace_star1(
                        new_eng,
                        (*new_micro.net.species).clone(),
                        Some(new_cfg.clone()),
                        tidal_slot1.clone(),
                        tidal_orbit1_keep.clone(),
                        new_j_ledger.clone(),
                    );
                    cfg1 = new_cfg;
                    micro1 = new_micro;
                    sp1_chk = (*micro1.net.species).clone();
                    stops1 = new_stops;
                    j_ledger1_for_log = new_j_ledger;
                    net_change_lines.push(format!(
                        "star 1: {}",
                        spyres_next_star::run::format_net_change(&change)
                    ));
                }
            }
            if drv.point_mass_i() != 2 {
                if let Some((
                    new_eng,
                    new_cfg,
                    new_micro,
                    new_stops,
                    new_j_ledger,
                    change,
                )) = try_extend_binary_star(
                    "star 2",
                    &mut drv.star2,
                    &cfg2,
                    &micro2,
                    &case2,
                    tidal_slot2.clone(),
                    active_torque2.clone(),
                    wind2_present,
                )? {
                    if let Some(old_l) = &j_ledger2_for_log {
                        omega_fallback_tries2 += old_l.omega_fallback_tries();
                    }
                    drv.replace_star2(
                        new_eng,
                        (*new_micro.net.species).clone(),
                        Some(new_cfg.clone()),
                        tidal_slot2.clone(),
                        tidal_orbit2_keep.clone(),
                        new_j_ledger.clone(),
                    );
                    cfg2 = new_cfg;
                    micro2 = new_micro;
                    sp2_chk = (*micro2.net.species).clone();
                    stops2 = new_stops;
                    j_ledger2_for_log = new_j_ledger;
                    net_change_lines.push(format!(
                        "star 2: {}",
                        spyres_next_star::run::format_net_change(&change)
                    ));
                }
            }
            if rec.model_number == 1 {
                let s1_1 = if drv.point_mass_i() == 1 {
                    None
                } else {
                    total_spin_j(drv.star1.state())?
                };
                let s2_1 = if drv.point_mass_i() == 2 {
                    None
                } else {
                    total_spin_j(drv.star2.state())?
                };
                step1_j = Some((rec.j_orb, s1_1, s2_1));
                if let (Some(af), Some(s1_v), Some(s2_v)) =
                    (am_file.as_mut(), s1_1, s2_1)
                {
                    let _ = writeln!(
                        af,
                        "{}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.6e}\t{:.6e}\t+0.0000000000000000e+00",
                        rec.model_number,
                        rec.age / SECYER,
                        rec.period / DAY_S,
                        rec.j_orb,
                        s1_v,
                        s2_v,
                        drv.state.jdot_ls,
                        rec.wind_am_loss,
                    );
                }
            } else {
                cum_wind_am_loss_post1 += rec.wind_am_loss;
                let other_jdot = (drv.state.jdot_gr
                    + drv.state.jdot_mb
                    + drv.state.jdot_ml
                    + drv.state.jdot_missing_wind)
                    * drv.controls.jdot_multiplier;
                cum_other_jdot_dt_post1 += other_jdot * rec.dt;
                if let (Some(j_tot_0), Some((j1, Some(s1_1), Some(s2_1)))) =
                    (j_tot_0_opt, step1_j)
                {
                    let s1_cur = if drv.point_mass_i() == 1 {
                        frozen_s1.unwrap_or(0.0)
                    } else {
                        total_spin_j(drv.star1.state())?.unwrap_or(0.0)
                    };
                    let s2_cur = if drv.point_mass_i() == 2 {
                        frozen_s2.unwrap_or(0.0)
                    } else {
                        total_spin_j(drv.star2.state())?.unwrap_or(0.0)
                    };
                    let j_tot_1 = j1 + s1_1 + s2_1;
                    let j_tot_cur = rec.j_orb + s1_cur + s2_cur;
                    let rel = (j_tot_cur - j_tot_1 + cum_wind_am_loss_post1
                        - cum_other_jdot_dt_post1
                        - cum_hook_j_reset_post1)
                        / j_tot_0;
                    if rel.abs() > max_j_cons_rel.abs() {
                        max_j_cons_rel = rel;
                        max_j_cons_model = rec.model_number;
                    }
                    if let Some(af) = am_file.as_mut() {
                        let _ = writeln!(
                            af,
                            "{}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.6e}\t{:.6e}\t{:+.16e}",
                            rec.model_number,
                            rec.age / SECYER,
                            rec.period / DAY_S,
                            rec.j_orb,
                            s1_cur,
                            s2_cur,
                            drv.state.jdot_ls,
                            rec.wind_am_loss,
                            rel,
                        );
                    }
                }
            }
            let m1 = drv.state.m[0];
            let m2 = drv.state.m[1];
            let m_tot_rel = ((m1 + m2) - m_tot_0).abs() / m_tot_0;
            max_m_tot_rel = max_m_tot_rel.max(m_tot_rel);
            let lg_mdot = if rec.step_mtransfer_rate < 0.0 {
                log10((-rec.step_mtransfer_rate) * SECYER / MSUN)
            } else {
                -99.0
            };
            let s1_hr = hr(&drv.star1);
            let s2_hr = hr(&drv.star2);
            let s1_xc = center_h1(&drv.star1, &sp1_chk, cfg1.report);
            row_buf.clear();
            let _ = write!(
                row_buf,
                "{}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.6e}\t{:.12e}\t{:.12e}\t{:.6}\t{}\t{}\t{:.6e}\t{:.6e}\t{:?}\t{:.9}\t{:.9}\t{:.9}\t{:.9}\t{:.12e}\t{}",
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
                s1_xc,
                rec.donor_index + 1,
            );
            if j_tot_0_opt.is_some() {
                let s1_y = center_he4(&drv.star1, &sp1_chk, cfg1.report);
                let s2_y = center_he4(&drv.star2, &sp2_chk, cfg2.report);
                let s1_j = if drv.point_mass_i() == 1 {
                    frozen_s1.unwrap_or(f64::NAN)
                } else {
                    total_spin_j(drv.star1.state())?.unwrap_or(f64::NAN)
                };
                let s2_j = if drv.point_mass_i() == 2 {
                    frozen_s2.unwrap_or(f64::NAN)
                } else {
                    total_spin_j(drv.star2.state())?.unwrap_or(f64::NAN)
                };
                let j_tot = rec.j_orb + s1_j + s2_j;
                let _ = write!(
                    row_buf,
                    "\t{s1_y:.12e}\t{s2_y:.12e}\t{j_tot:.12e}\t{s1_j:.12e}\t{s2_j:.12e}\t{:.12e}\t{:.12e}",
                    spin_chi(s1_j, m1),
                    spin_chi(s2_j, m2),
                );
            }
            row_buf.push('\n');
            hist_file.write_all(row_buf.as_bytes())?;
            streamed_rows += 1;
            if streamed_rows == 1 || last_flush.elapsed() >= flush_interval {
                hist_file.flush()?;
                if let Some(af) = am_file.as_mut() {
                    af.flush()?;
                }
                last_flush = Instant::now();
            }
            if let Some(why) = term {
                outcome = "terminated";
                reason = Some(why);
                break;
            }
            if opts.stop_on_rlo
                && (rec.mtransfer_rate != 0.0
                    || rec.rl_relative_gap[rec.donor_index] >= 0.0)
            {
                outcome = "terminated";
                reason = Some("terminate due to beginning of RLO".to_owned());
                break;
            }
            if let Some(ex) = binary_extras.as_mut() {
                let sums = [
                    star_summary(&drv.star1, &sp1_chk, cfg1.report),
                    star_summary(&drv.star2, &sp2_chk, cfg2.report),
                ];
                let ignore = drv.controls.ignore_rlof_flag;
                let pm_before = drv.point_mass_i();
                let j_orb_before = drv.state.angular_momentum_j;
                let s1_before = if pm_before == 1 {
                    None
                } else {
                    total_spin_j(drv.star1.state())?
                };
                let s2_before = if pm_before == 2 {
                    None
                } else {
                    total_spin_j(drv.star2.state())?
                };
                let gaps = drv.state.rl_relative_gap;
                let ex_action = ex.finish_step(
                    &sums, ignore, pm_before, gaps, period_s, &mut drv,
                )?;
                let j_orb_after = drv.state.angular_momentum_j;
                if j_orb_after != j_orb_before {
                    cum_hook_j_reset_post1 += j_orb_after - j_orb_before;
                }
                let pm_after = drv.point_mass_i();
                if pm_before == 0 && pm_after == 1 {
                    frozen_s1 = s1_before;
                    let s1_j = s1_before.unwrap_or(f64::NAN);
                    let s2_j = s2_before.unwrap_or(f64::NAN);
                    collapse_lines.push(format!(
                        "collapse_star_1: model={} age_yr={:.12e} m1={:.12e} m2={:.12e} P_days={:.12e} s1_J={s1_j:.12e} s1_chi={:.12e} s2_J={s2_j:.12e} s2_chi={:.12e}",
                        rec.model_number,
                        rec.age / SECYER,
                        m1 / MSUN,
                        m2 / MSUN,
                        rec.period / DAY_S,
                        spin_chi(s1_j, m1),
                        spin_chi(s2_j, m2),
                    ));
                } else if pm_before == 0 && pm_after == 2 {
                    frozen_s2 = s2_before;
                    let s1_j = s1_before.unwrap_or(f64::NAN);
                    let s2_j = s2_before.unwrap_or(f64::NAN);
                    collapse_lines.push(format!(
                        "collapse_star_2: model={} age_yr={:.12e} m1={:.12e} m2={:.12e} P_days={:.12e} s1_J={s1_j:.12e} s1_chi={:.12e} s2_J={s2_j:.12e} s2_chi={:.12e}",
                        rec.model_number,
                        rec.age / SECYER,
                        m1 / MSUN,
                        m2 / MSUN,
                        rec.period / DAY_S,
                        spin_chi(s1_j, m1),
                        spin_chi(s2_j, m2),
                    ));
                }
                if let BinaryExtrasAction::Terminate(why) = ex_action {
                    outcome = "terminated";
                    reason = Some(why);
                    break;
                }
            }
            if drv.point_mass_i() != 1 {
                let m1_chk = StateMeasure::of_try(
                    drv.star1.state(),
                    &sp1_chk,
                    cfg1.report,
                );
                if let Verdict::Stop(why) = stops1.check(&m1_chk, Phase::Try)? {
                    outcome = "terminated";
                    reason = Some(format!("star 1 stop: {why}"));
                    break;
                }
            }
            if drv.point_mass_i() != 2 {
                let m2_chk = StateMeasure::of_try(
                    drv.star2.state(),
                    &sp2_chk,
                    cfg2.report,
                );
                if let Verdict::Stop(why) = stops2.check(&m2_chk, Phase::Try)? {
                    outcome = "terminated";
                    reason = Some(format!("star 2 stop: {why}"));
                    break;
                }
            }
        }
        let mesa_err = match opts.mesa_history.as_deref() {
            Some(p) => parse_mesa_binary_history_final_sep(p)?.map(|a_mesa| {
                ((a_mesa - drv.state.separation / RSUN) / a_mesa).abs()
            }),
            None => None,
        };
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
        hist_file.flush()?;
        if let Some(af) = am_file.as_mut() {
            af.flush()?;
        }
        let decl = load_case_replacement_declaration(inlist_path)
            .ok()
            .flatten();
        let mut j_cons_lines = Vec::new();
        j_cons_lines.extend(net_change_lines);
        j_cons_lines.extend(collapse_lines);
        j_cons_lines.push(format!(
            "rotation_omega_fallback_tries: star1={}, star2={}",
            omega_fallback_tries1
                + j_ledger1_for_log.as_ref().map_or(
                    0,
                    spyres_next_star::rotation::JLedger::omega_fallback_tries
                ),
            omega_fallback_tries2
                + j_ledger2_for_log.as_ref().map_or(
                    0,
                    spyres_next_star::rotation::JLedger::omega_fallback_tries
                ),
        ));
        if let (Some(s1_start), Some(s2_start)) = (s1_0, s2_0) {
            let s1_end = if drv.point_mass_i() == 1 {
                frozen_s1.unwrap_or(0.0)
            } else {
                total_spin_j(drv.star1.state())?.unwrap_or(0.0)
            };
            let s2_end = if drv.point_mass_i() == 2 {
                frozen_s2.unwrap_or(0.0)
            } else {
                total_spin_j(drv.star2.state())?.unwrap_or(0.0)
            };
            let j_tot_0 = j_orb_0 + s1_start + s2_start;
            let j_tot_end = drv.state.angular_momentum_j + s1_end + s2_end;
            let delta_j_tot = j_tot_end - j_tot_0;
            let delta_j_tot_rel = if j_tot_0 != 0.0 {
                delta_j_tot / j_tot_0
            } else {
                f64::NAN
            };
            j_cons_lines.push(format!(
                "j_tot_0={j_tot_0:.16e} j_tot_end={j_tot_end:.16e} \
                 delta_j_tot={delta_j_tot:+.16e} \
                 delta_j_tot_rel={delta_j_tot_rel:+.16e}"
            ));
            j_cons_lines.push(format!(
                "final_spin: m1={:.12e} m2={:.12e} P_days={:.12e} \
                 s1_J={s1_end:.12e} s1_chi={:.12e} s2_J={s2_end:.12e} \
                 s2_chi={:.12e}",
                drv.state.m[0] / MSUN,
                drv.state.m[1] / MSUN,
                drv.state.period / DAY_S,
                spin_chi(s1_end, drv.state.m[0]),
                spin_chi(s2_end, drv.state.m[1]),
            ));
            if let Some((j1, Some(s1_1), Some(s2_1))) = step1_j {
                let j_tot_1 = j1 + s1_1 + s2_1;
                let post1_rel = (j_tot_end - j_tot_1 + cum_wind_am_loss_post1
                    - cum_other_jdot_dt_post1
                    - cum_hook_j_reset_post1)
                    / j_tot_0;
                j_cons_lines.push(format!(
                    "j_orb_plus_s1_s2_conservation_rel (steps >= 2, end): \
                     {post1_rel:+.6e}"
                ));
                j_cons_lines.push(format!(
                    "j_orb_plus_s1_s2_conservation_max_rel (steps >= 2): \
                     {max_j_cons_rel:+.6e} at model {max_j_cons_model}"
                ));
                if cum_hook_j_reset_post1 != 0.0
                    || frozen_s1.is_some()
                    || frozen_s2.is_some()
                {
                    j_cons_lines.push(format!(
                        "j_orb_ledger_adjustments: \
                         hook_j_reset={cum_hook_j_reset_post1:+.6e} \
                         frozen_s1={frozen_s1:?} frozen_s2={frozen_s2:?}"
                    ));
                }
                eprintln!(
                    "AM conservation (steps >= 2): \
                     end={post1_rel:+.6e} \
                     max={max_j_cons_rel:+.6e} (model {max_j_cons_model}) \
                     [dJ_tot+wind_loss-other_jdot*dt-hook_j_reset]/J_tot_0 \
                     (J_tot_0={j_tot_0:.6e}, \
                     wind_loss={cum_wind_am_loss_post1:.6e}, \
                     other_jdot_dt={cum_other_jdot_dt_post1:.6e}, \
                     hook_j_reset={cum_hook_j_reset_post1:+.6e}, \
                     frozen_s1={frozen_s1:?}, frozen_s2={frozen_s2:?})"
                );
            }
        }
        let case_name = binary_case_name(opts);
        let (own_line, _) =
            format_binary_inlist_own_check(&case_name, &summary, None, None);
        let star_switches = format_binary_star_switches(
            &cfg1,
            &[
                ("star 1", core_edge_use1.as_deref()),
                ("star 2", core_edge_use2.as_deref()),
            ],
            &[initial_y_line1, initial_y_line2],
        );
        write_binary_run_txt(
            &opts.out_dir,
            "binary_inlist_both",
            &case_name,
            &own_line,
            &summary,
            policy,
            &all_warnings,
            decl.as_ref(),
            &j_cons_lines,
            Some(&star_switches),
        )?;
        emit_intake_warnings_stderr(policy, &all_warnings);
        write_summary_json(
            &opts.out_dir.join("summary.json"),
            opts,
            &summary,
            None,
        )?;
        return Ok((summary, None, mesa_err));
    }

    emit_intake_warnings_stderr(policy, &all_warnings);
    let mut j_ledger1_for_log = j_ledger1.clone();
    let mut omega_fallback_tries1 = 0_u64;
    let wind1_present = wind1.is_some();
    let tidal_orbit1_keep = tidal_orbit.clone();
    let mut drv = PointMassDriver::new(
        eng1,
        cfg1.conv,
        sp1,
        bcfg.m2_msun * MSUN,
        bcfg.initial_period_s(),
        bcfg.initial_separation_cm(),
        bcfg.initial_eccentricity,
        ctrl,
    )?
    .with_j_ledger(j_ledger1);
    if cfg1.has_active_winds() {
        drv = drv.with_donor_wind_config(cfg1.clone());
    }
    if let Some(slot) = tidal_orbit {
        drv = drv.with_tidal_orbit(slot);
    }

    let a0_cm = drv.state.separation;
    let a0_rsun = a0_cm / RSUN;
    let q0 = bcfg.m1_msun / bcfg.m2_msun;
    let m0 = bcfg.masses_g();
    let step_sep_err = |age_s: f64,
                        sep_cm: f64,
                        mdot: f64,
                        m1_g: f64,
                        m2_g: f64|
     -> Option<f64> {
        if bcfg.do_jdot_ml && !bcfg.do_jdot_gr && mdot < 0.0 {
            tauris_vanden_heuvel_2003_separation(
                a0_rsun,
                q0,
                m1_g / m2_g,
                bcfg.mass_transfer_alpha,
                bcfg.mass_transfer_beta,
                bcfg.mass_transfer_delta,
                bcfg.mass_transfer_gamma,
            )
            .ok()
            .map(|a_exp| ((a_exp - sep_cm / RSUN) / a_exp).abs())
        } else if bcfg.do_jdot_gr && !bcfg.do_jdot_mb {
            peters_1964_separation_cm(a0_cm, m0[0], m0[1], age_s)
                .ok()
                .map(|a_exp| ((a_exp - sep_cm) / a_exp).abs())
        } else {
            None
        }
    };
    let trace = binary_trace_enabled();
    let mut hist_file =
        fs::File::create(opts.out_dir.join("binary_history.tsv"))?;
    if check_wind_edd {
        hist_file.write_all(PM_HEADER.trim_end().as_bytes())?;
        hist_file.write_all(b"\tlg_mstar_dot_2\n")?;
    } else {
        hist_file.write_all(PM_HEADER.as_bytes())?;
    }
    hist_file.flush()?;
    let mut row_buf = String::with_capacity(256);
    let mut total_retries = 0_u64;
    let mut total_redos = 0_u64;
    let mut max_m_tot_rel = 0.0_f64;
    let m_tot_0 = drv.state.m[0] + drv.state.m[1];
    let j_orb_0 = drv.state.angular_momentum_j;
    let s1_0 = total_spin_j(drv.star1.state())?;
    let mut step1_j: Option<(f64, Option<f64>, f64)> = None;
    let mut int_jdot_gr_post1 = 0.0_f64;
    let mut outcome = "max_models";
    let mut reason = None;
    let mut tested_super_edd = false;
    let mut tested_sub_edd = false;
    let mut net_change_lines: Vec<String> = Vec::new();
    let max_models = stop1
        .into_iter()
        .chain(opts.max_models)
        .min()
        .unwrap_or(u64::MAX);
    let t0 = Instant::now();

    for _ in 0..max_models {
        if stop_flag.load(Ordering::Relaxed) {
            outcome = "stopped";
            reason = Some(format!(
                "stopped from outside at model {}",
                drv.state.model_number
            ));
            break;
        }
        let age_cap =
            stops1.age_cap(drv.star1.state().age, drv.star1.state().dt);
        if age_cap.is_some_and(|c| c <= 0.0) {
            outcome = "terminated";
            reason = Some("star 1 stop: max_age".to_owned());
            break;
        }
        let step = drv.step_with_cap(age_cap)?;
        let (rec, term) = match step {
            BinaryOutcome::Accepted(r) => {
                if let Some(rc) = &cfg1.receipts {
                    if let Some(us) = rc.verify_after_step1().map_err(|v| {
                        format!(
                            "donor receipt check failed after step 1:\n{}",
                            spyres_next_star::receipts::format_violations(&v)
                        )
                    })? {
                        eprintln!("receipts (donor): verified in {us} us");
                    }
                }
                (r, None)
            }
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
        if let Some((
            new_eng,
            new_cfg,
            new_micro,
            new_stops,
            new_j_ledger,
            change,
        )) = try_extend_binary_star(
            "star 1",
            &mut drv.star1,
            &cfg1,
            &micro1,
            &case1,
            tidal_slot1.clone(),
            active_torque1.clone(),
            wind1_present,
        )? {
            if let Some(old_l) = &j_ledger1_for_log {
                omega_fallback_tries1 += old_l.omega_fallback_tries();
            }
            let new_wind = new_cfg.has_active_winds().then(|| new_cfg.clone());
            drv.replace_star1(
                new_eng,
                (*new_micro.net.species).clone(),
                new_wind,
                tidal_orbit1_keep.clone(),
                new_j_ledger.clone(),
            );
            cfg1 = new_cfg;
            micro1 = new_micro;
            sp1_chk = (*micro1.net.species).clone();
            stops1 = new_stops;
            j_ledger1_for_log = new_j_ledger;
            net_change_lines.push(format!(
                "star 1: {}",
                spyres_next_star::run::format_net_change(&change)
            ));
        }
        if rec.model_number == 1 {
            let s1_cur = total_spin_j(drv.star1.state())?;
            step1_j = Some((rec.j_orb, s1_cur, rec.jdot_gr * rec.dt));
        } else {
            int_jdot_gr_post1 += rec.jdot_gr * rec.dt;
        }
        let m1 = drv.state.m[0];
        let m2 = drv.state.m[1];
        let m_tot_rel = ((m1 + m2) - m_tot_0).abs() / m_tot_0;
        max_m_tot_rel = max_m_tot_rel.max(m_tot_rel);
        let lg_mdot = if rec.step_mtransfer_rate < 0.0 {
            log10((-rec.step_mtransfer_rate) * SECYER / MSUN)
        } else {
            -99.0
        };
        let s1_hr = hr(&drv.star1);
        let s1_xc = center_h1(&drv.star1, &sp1_chk, cfg1.report);
        row_buf.clear();
        let _ = write!(
            row_buf,
            "{}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.12e}\t{:.6}\t{:.12e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{}\t{}\t{:?}\t{:.9}\t{:.9}\t{:.12e}\t{:.12e}",
            rec.model_number,
            rec.age / SECYER,
            rec.dt / SECYER,
            rec.period / DAY_S,
            rec.separation / RSUN,
            m1 / MSUN,
            m2 / MSUN,
            lg_mdot,
            rec.j_orb,
            drv.state.jdot,
            rec.jdot_gr,
            drv.state.jdot_ml,
            drv.state.jdot_ls,
            rec.jdot_mb,
            rec.redos,
            rec.retries,
            rec.dt_reason,
            s1_hr.0,
            s1_hr.1,
            rec.rl_relative_gap[0],
            s1_xc,
        );
        if check_wind_edd {
            let lg_mstar_dot_2 = rec.wind_edd.map_or(f64::NAN, |w| {
                log10(
                    (w.component_mdot_accretor.abs() * SECYER / MSUN)
                        .max(1.0e-99),
                )
            });
            let _ = write!(row_buf, "\t{lg_mstar_dot_2:.6}");
        }
        row_buf.push('\n');
        hist_file.write_all(row_buf.as_bytes())?;
        hist_file.flush()?;
        if trace {
            eprintln!(
                "bin-trace m={} age_yr={:.6e} dt_yr={:.3e} m1={:.5} \
                 P_d={:.5} lg_mdot={lg_mdot:.3} gap1={:.5} reason={:?} \
                 redos={} retries={}",
                rec.model_number,
                rec.age / SECYER,
                rec.dt / SECYER,
                m1 / MSUN,
                rec.period / DAY_S,
                rec.rl_relative_gap[0],
                rec.dt_reason,
                rec.redos,
                rec.retries,
            );
        }
        if check_wind_edd {
            if let Some(w) = rec.wind_edd {
                let (sub, sup) = check_wind_edd_step(
                    &w,
                    rec.step_mtransfer_rate,
                    rec.model_number,
                )?;
                tested_sub_edd |= sub;
                tested_super_edd |= sup;
            }
        }
        if let Some(why) = term {
            outcome = "terminated";
            reason = Some(why);
            break;
        }
        if opts.stop_on_rlo
            && (rec.mtransfer_rate != 0.0
                || rec.rl_relative_gap[rec.donor_index] >= 0.0)
        {
            outcome = "terminated";
            reason = Some("terminate due to beginning of RLO".to_owned());
            break;
        }
        if let Some(max_err) = opts.max_sep_err {
            if let Some(err) = step_sep_err(
                drv.state.age,
                drv.state.separation,
                rec.mtransfer_rate,
                m1,
                m2,
            ) {
                if err > max_err {
                    outcome = "terminated";
                    reason = Some(
                        "Terminate because of large error in orbital separation"
                            .to_owned(),
                    );
                    break;
                }
            }
        }
        let m1_chk =
            StateMeasure::of_try(drv.star1.state(), &sp1_chk, cfg1.report);
        if let Verdict::Stop(why) = stops1.check(&m1_chk, Phase::Try)? {
            outcome = "terminated";
            reason = Some(format!("star 1 stop: {why}"));
            break;
        }
    }

    if check_wind_edd {
        if tested_super_edd && tested_sub_edd {
            println!("Properly tested sub and super Eddington phases");
        } else {
            println!(
                "System did not have both sub and super Eddington phases \
                 (super={tested_super_edd}, sub={tested_sub_edd})"
            );
        }
    }

    let analytic_err = step_sep_err(
        drv.state.age,
        drv.state.separation,
        drv.state.mtransfer_rate,
        drv.state.m[0],
        drv.state.m[1],
    );
    let mesa_err = match opts.mesa_history.as_deref() {
        Some(p) => parse_mesa_binary_history_final_sep(p)?.map(|a_mesa| {
            ((a_mesa - drv.state.separation / RSUN) / a_mesa).abs()
        }),
        None => None,
    };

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
    drop(hist_file);
    let decl = load_case_replacement_declaration(inlist_path)
        .ok()
        .flatten();
    let mut j_cons_lines = Vec::new();
    j_cons_lines.extend(net_change_lines);
    j_cons_lines.push(format!(
        "rotation_omega_fallback_tries: star1={}",
        omega_fallback_tries1
            + j_ledger1_for_log.as_ref().map_or(
                0,
                spyres_next_star::rotation::JLedger::omega_fallback_tries
            ),
    ));
    if let (Some(s0), Some(s_end)) = (s1_0, total_spin_j(drv.star1.state())?) {
        let j_tot_0 = j_orb_0 + s0;
        let j_tot_end = drv.state.angular_momentum_j + s_end;
        let delta_j_tot = j_tot_end - j_tot_0;
        let delta_j_tot_rel = if j_tot_0 != 0.0 {
            delta_j_tot / j_tot_0
        } else {
            f64::NAN
        };
        j_cons_lines.push(format!(
            "j_tot_0={j_tot_0:.16e} j_tot_end={j_tot_end:.16e} \
             delta_j_tot={delta_j_tot:+.16e} \
             delta_j_tot_rel={delta_j_tot_rel:+.16e}"
        ));
        let int_gr_all =
            step1_j.map_or(0.0, |(_, _, g1)| g1) + int_jdot_gr_post1;
        let whole_rel = ((j_tot_end - j_tot_0) - int_gr_all) / j_tot_0;
        j_cons_lines.push(format!(
            "j_orb_plus_s1_minus_gr_rel (whole run): {whole_rel:+.6e}"
        ));
        if let Some((j1, Some(s1), g1)) = step1_j {
            let j_tot_1 = j1 + s1;
            let step1_rel = ((j_tot_1 - j_tot_0) - g1) / j_tot_0;
            let post1_rel =
                ((j_tot_end - j_tot_1) - int_jdot_gr_post1) / j_tot_1;
            j_cons_lines.push(format!(
                "j_orb_plus_s1_minus_gr_rel (step 1, excluded from jdot_ls as in MESA): {step1_rel:+.6e}"
            ));
            j_cons_lines.push(format!(
                "j_orb_plus_s1_minus_gr_rel (steps >= 2): {post1_rel:+.6e}"
            ));
        }
    }
    let case_name = binary_case_name(opts);
    let (own_line, _) = format_binary_inlist_own_check(
        &case_name,
        &summary,
        analytic_err,
        opts.max_sep_err,
    );
    let star_switches = format_binary_star_switches(
        &cfg1,
        &[("star 1", core_edge_use1.as_deref())],
        &[initial_y_line1],
    );
    write_binary_run_txt(
        &opts.out_dir,
        "binary_inlist_point_mass",
        &case_name,
        &own_line,
        &summary,
        policy,
        &all_warnings,
        decl.as_ref(),
        &j_cons_lines,
        Some(&star_switches),
    )?;
    emit_intake_warnings_stderr(policy, &all_warnings);
    write_summary_json(
        &opts.out_dir.join("summary.json"),
        opts,
        &summary,
        analytic_err,
    )?;
    Ok((summary, analytic_err, mesa_err))
}

fn binary_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("BINARY_TRACE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Resolves the case name from `star_case_name` env override, else
/// `opts.inlist_project`'s parent folder name, else `"binary"`.
fn binary_case_name_with_env(
    opts: &BinaryRunOptions,
    star_case_name: Option<&str>,
) -> String {
    if let Some(name) = star_case_name.map(str::trim).filter(|s| !s.is_empty())
    {
        return name.to_owned();
    }
    opts.inlist_project
        .as_deref()
        .and_then(|p| p.parent())
        .and_then(|d| d.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("binary")
        .to_owned()
}

/// Extracts the case name using `STAR_CASE_NAME` first, then
/// `opts.inlist_project`'s parent folder name, falling back to `"binary"`.
fn binary_case_name(opts: &BinaryRunOptions) -> String {
    let env_name = std::env::var("STAR_CASE_NAME").ok();
    binary_case_name_with_env(opts, env_name.as_deref())
}

/// Formats the `own_check` line and failure flag for a binary `--inlist` run.
#[must_use]
pub fn format_binary_inlist_own_check(
    case: &str,
    summary: &BinaryRunSummary,
    analytic_err: Option<f64>,
    limit: Option<f64>,
) -> (String, bool) {
    if summary.outcome == "max_models" {
        return (
            format!(
                "own_check {case} stop_wrong actual=max_models \
                 required=terminated"
            ),
            true,
        );
    }
    if let Some(lim) = limit {
        let failed = summary.models == 0
            || !analytic_err.is_some_and(|e| e.is_finite() && e <= lim);
        return (
            format_binary_own_check(case, summary.models, analytic_err, limit),
            failed,
        );
    }
    if summary.outcome == "terminated" {
        return (
            format!(
                "own_check {case} stop_ok actual=terminated \
                 required=terminated"
            ),
            false,
        );
    }
    (format!("own_check {case} none - -"), false)
}

/// Formats the canonical `own_check` line for a binary run. When `limit` is
/// `None`, emits `none - -` without judging the error.
#[must_use]
pub fn format_binary_own_check(
    case: &str,
    checked: u64,
    err: Option<f64>,
    limit: Option<f64>,
) -> String {
    let Some(limit) = limit else {
        return format!("own_check {case} none - -");
    };
    let err = err.unwrap_or(f64::NAN);
    let ok = checked > 0 && err.is_finite() && err <= limit;
    let verdict = if ok { "good" } else { "bad" };
    format!(
        "own_check {case} {verdict} checked={checked},max_sep_rel_err={err:e} \
         limit={limit:e}"
    )
}

/// CLI entry point for `binary_run`.
///
/// # Errors
/// Returns an error if arguments are invalid or the run fails.
pub fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    run_with_hooks(args, None)
}

/// As [`run`], attaching case-side star hooks from `hooks_for` in `--inlist`
/// mode ([`run_from_inlist_with_hooks`]).
///
/// # Errors
/// As [`run`], and when `hooks_for` fails.
pub fn run_with_hooks(
    args: &[String],
    hooks_for: Option<&crate::star_run::HooksFor>,
) -> Result<(), Box<dyn std::error::Error>> {
    run_with_hooks_and_extras(args, hooks_for, None)
}

/// As [`run_with_hooks`], also attaching a [`BinaryExtrasFor`] factory.
///
/// # Errors
/// As [`run_with_hooks`].
pub fn run_with_hooks_and_extras(
    args: &[String],
    hooks_for: Option<&crate::star_run::HooksFor>,
    binary_extras_for: Option<&BinaryExtrasFor>,
) -> Result<(), Box<dyn std::error::Error>> {
    let opts = parse_args(args)?;
    if opts.orbit_check {
        let summary = run_orbit_check(&opts)?;
        let case_name = binary_case_name(&opts);
        let err = summary.max_analytic_rel_err;
        let own_line = format_binary_own_check(
            &case_name,
            summary.steps,
            Some(err),
            opts.max_sep_err,
        );
        println!(
            "binary_orbit_check done: check={} steps={} age_yr={:.6e} a_rsun={:.12e} P_days={:.9e} max_analytic_rel_err={:.3e} final_analytic_rel_err={:.3e} mesa_sep_rel_err={:?} unsupported={}",
            summary.analytic_check,
            summary.steps,
            summary.final_age_yr,
            summary.final_separation_rsun,
            summary.final_period_days,
            summary.max_analytic_rel_err,
            summary.final_analytic_rel_err,
            summary.final_mesa_sep_rel_err,
            summary.unsupported_controls.len(),
        );
        println!("{own_line}");
        if let Some(limit) = opts.max_sep_err {
            let bad = summary.steps == 0 || !err.is_finite() || err > limit;
            let verdict = if bad { "BAD" } else { "GOOD" };
            eprintln!(
                "{case_name}: {} checked, max_sep_rel_err {err:.6e}, limit {limit:e}, {verdict}",
                summary.steps,
            );
            if bad {
                return Err(format!(
                    "{case_name}: {} checked, max_sep_rel_err {err:.6e}, limit {limit:e}, BAD",
                    summary.steps,
                )
                .into());
            }
        }
        return Ok(());
    }
    if opts.inlist_mode {
        let policy = policy_from_env()?;
        let (summary, analytic_err, mesa_err) =
            run_from_inlist_with_hooks_and_extras(
                &opts,
                &policy,
                hooks_for,
                binary_extras_for,
            )?;
        println!(
            "binary_run done: models={} outcome={} reason={:?} wall_s={:.3} retries={} redos={} P_days={:.6} m1={:.6} m2={:.6} analytic_err={:?} mesa_sep_rel_err={:?}",
            summary.models,
            summary.outcome,
            summary.reason,
            summary.wall_s,
            summary.total_retries,
            summary.total_redos,
            summary.final_period_days,
            summary.final_masses_msun[0],
            summary.final_masses_msun[1],
            analytic_err,
            mesa_err,
        );
        let case_name = binary_case_name(&opts);
        let (own, failed) = format_binary_inlist_own_check(
            &case_name,
            &summary,
            analytic_err,
            opts.max_sep_err,
        );
        println!("{own}");
        if failed {
            return Err(own.into());
        }
        return Ok(());
    }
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
    println!(
        "{}",
        format_binary_own_check(
            &binary_case_name(&opts),
            summary.models,
            None,
            opts.max_sep_err,
        )
    );
    Ok(())
}

/// Verifies one point-mass step's wind-fed accretion and Eddington-cap mass
/// balance using the step's applied `step_mtransfer_rate` (`mdot_try`,
/// `g s^-1`). Returns `(tested_sub_edd, tested_super_edd)`.
fn check_wind_edd_step(
    w: &WindEddingtonDiag,
    step_mtransfer_rate: f64,
    model_number: u64,
) -> Result<(bool, bool), String> {
    if w.component_mdot_accretor
        > w.mdot_edd * (1.0 - w.mdot_edd_eta) * (1.0 + 1.0e-10)
    {
        return Err("ERROR: BH is accreting above Eddington".into());
    }
    let actual_mtransfer = w.mdot_wind_transfer + step_mtransfer_rate;
    let (tested_sub_edd, tested_super_edd, expected_mdot_system) =
        if -actual_mtransfer > w.mdot_edd {
            (
                false,
                true,
                actual_mtransfer + w.mdot_edd
                    - w.accretion_luminosity / (CLIGHT * CLIGHT),
            )
        } else {
            (true, false, -w.accretion_luminosity / (CLIGHT * CLIGHT))
        };
    if model_number > 1 && expected_mdot_system != 0.0 {
        let frac_error = ((w.mdot_system_transfer_accretor
            - expected_mdot_system)
            / expected_mdot_system)
            .abs();
        if frac_error > 1.0e-15 {
            return Err(format!(
                "ERROR: mass lost from the vicinity of the BH is incorrect: \
                 {} vs {} (frac_error={frac_error:e})",
                w.mdot_system_transfer_accretor, expected_mdot_system
            ));
        }
    }
    if w.mdot_wind_transfer != 0.0 {
        let expected_wind_xfer = w.donor_wind_mdot * w.wind_xfer_fraction;
        let frac_error = ((w.mdot_wind_transfer - expected_wind_xfer)
            / w.mdot_wind_transfer)
            .abs();
        if frac_error > 1.0e-10 {
            return Err(format!(
                "ERROR: unexpected difference in expected wind mdot: {} vs {} \
                 (frac_error={frac_error:e})",
                w.mdot_wind_transfer, expected_wind_xfer
            ));
        }
    }
    let expected_mdot_wind = w.donor_wind_mdot * (1.0 - w.wind_xfer_fraction);
    if expected_mdot_wind != 0.0 {
        let frac_error = ((w.mdot_system_wind_donor - expected_mdot_wind)
            / expected_mdot_wind)
            .abs();
        if frac_error > 1.0e-10 {
            return Err(format!(
                "ERROR: calculation of mass leaving system from vicinity of \
                 donor failed: {} vs {} (frac_error={frac_error:e})",
                w.mdot_system_wind_donor, expected_mdot_wind
            ));
        }
    }
    Ok((tested_sub_edd, tested_super_edd))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wind_edd_check_uses_step_mtransfer_rate_not_accepted_next_rate() {
        let step_mtransfer_rate = -9.8e8_f64;
        let mdot_wind_transfer = -1.2e9_f64;
        let mdot_edd = 1.0e9_f64;
        let mdot_edd_eta = 0.1_f64;
        let accretion_luminosity = mdot_edd_eta * mdot_edd * CLIGHT * CLIGHT;
        let actual_step = mdot_wind_transfer + step_mtransfer_rate;
        let w = WindEddingtonDiag {
            component_mdot_accretor: mdot_edd * (1.0 - mdot_edd_eta),
            mdot_edd,
            mdot_edd_eta,
            mdot_system_transfer_accretor: actual_step + mdot_edd
                - accretion_luminosity / (CLIGHT * CLIGHT),
            mdot_wind_transfer,
            mdot_system_wind_donor: 0.0,
            wind_xfer_fraction: 1.0,
            donor_wind_mdot: mdot_wind_transfer,
            accretion_luminosity,
        };
        let (sub, sup) = check_wind_edd_step(&w, step_mtransfer_rate, 2)
            .expect("step_mtransfer_rate must match within 1e-15");
        assert!(!sub && sup);
        // Using the accepted next-step mtransfer_rate (0.0) must fail.
        let err = check_wind_edd_step(&w, 0.0, 2)
            .expect_err("accepted next-step rate 0.0 must fail 1e-15 check");
        assert!(
            err.contains("mass lost from the vicinity of the BH"),
            "{err}"
        );
    }

    #[test]
    fn initial_orbit_sync_matches_tides_omega_orb() {
        let period_s = 86_400.0;
        let expected = 2.0 * std::f64::consts::PI / period_s;
        let got = initial_orbit_sync_omega(period_s).expect("omega_orb");
        assert!((got - expected).abs() <= 1.0e-15 * expected);
    }

    #[test]
    fn prepare_binary_star_config_refuses_use_other_torque_without_hook() {
        let dir = std::env::temp_dir().join(format!(
            "spyres-binary-torque-refusal-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        let inlist = dir.join("inlist1");
        fs::write(
            &inlist,
            "&star_job\n/\n&controls\n  use_other_torque = .true.\n/\n",
        )
        .expect("write temp inlist");
        let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
        let opts = BinaryRunOptions::default();
        let res = prepare_binary_star_config(&inlist, &mesa, &opts);
        let _ = fs::remove_file(&inlist);
        let _ = fs::remove_dir(&dir);
        let err = res
            .expect_err("must refuse use_other_torque when hook not attached");
        assert!(
            err.to_string().contains("use_other_torque"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn format_binary_own_check_emits_good_bad_and_none() {
        let alpha_ok = format_binary_own_check(
            "alpha_case",
            10,
            Some(5.0e-5),
            Some(1.0e-4),
        );
        assert!(
            alpha_ok.starts_with("own_check alpha_case good "),
            "{alpha_ok}"
        );
        let alpha_bad = format_binary_own_check(
            "alpha_case",
            10,
            Some(2.0e-4),
            Some(1.0e-4),
        );
        assert!(
            alpha_bad.starts_with("own_check alpha_case bad "),
            "{alpha_bad}"
        );
        let beta_zero =
            format_binary_own_check("beta_case", 0, Some(0.0), Some(1.0e-2));
        assert!(
            beta_zero.starts_with("own_check beta_case bad "),
            "{beta_zero}"
        );
        assert_eq!(
            format_binary_own_check("gamma_case", 10, Some(5.0e-5), None),
            "own_check gamma_case none - -"
        );
    }

    #[test]
    fn apply_binary_j_accretion_matches_do_j_accretion() {
        let mut cfg_off = StarConfig::new("basic.net", 0.02, 1.89);
        assert!(!cfg_off.use_accreted_material_j);
        apply_binary_j_accretion(&mut cfg_off, false);
        assert!(!cfg_off.use_accreted_material_j);

        let mut cfg_on = StarConfig::new("basic.net", 0.02, 1.89);
        apply_binary_j_accretion(&mut cfg_on, true);
        assert!(cfg_on.use_accreted_material_j);

        let mut cfg_keep = StarConfig::new("basic.net", 0.02, 1.89);
        cfg_keep.use_accreted_material_j = true;
        apply_binary_j_accretion(&mut cfg_keep, false);
        assert!(cfg_keep.use_accreted_material_j);
    }

    #[test]
    fn binary_case_name_prefers_star_case_name_env() {
        let mut opts = BinaryRunOptions {
            inlist_project: Some(std::path::PathBuf::from(
                "work/inlist_project",
            )),
            ..BinaryRunOptions::default()
        };
        assert_eq!(
            binary_case_name_with_env(&opts, Some("  jdot_gr_check  ")),
            "jdot_gr_check"
        );
        assert_eq!(binary_case_name_with_env(&opts, Some("   ")), "work");
        assert_eq!(binary_case_name_with_env(&opts, None), "work");
        opts.inlist_project = None;
        assert_eq!(binary_case_name_with_env(&opts, None), "binary");
    }

    #[test]
    fn format_binary_inlist_own_check_handles_outcomes_and_limits() {
        let mk = |outcome: &str, models: u64| BinaryRunSummary {
            models,
            outcome: outcome.to_owned(),
            reason: None,
            wall_s: 0.0,
            total_retries: 0,
            total_redos: 0,
            max_m_tot_rel: 0.0,
            final_period_days: 1.0,
            final_masses_msun: [1.0, 1.0],
            final_rl_gaps: [0.0, 0.0],
        };
        assert_eq!(
            format_binary_inlist_own_check(
                "jdot_gr_check",
                &mk("max_models", 2),
                Some(1e-6),
                Some(1e-2),
            ),
            (
                "own_check jdot_gr_check stop_wrong actual=max_models \
                 required=terminated"
                    .to_owned(),
                true
            )
        );
        assert_eq!(
            format_binary_inlist_own_check(
                "double_bh",
                &mk("terminated", 100),
                None,
                None,
            ),
            (
                "own_check double_bh stop_ok actual=terminated \
                 required=terminated"
                    .to_owned(),
                false
            )
        );
        let (ok_line, ok_fail) = format_binary_inlist_own_check(
            "jdot_gr_check",
            &mk("terminated", 10),
            Some(5e-3),
            Some(1e-2),
        );
        assert!(!ok_fail);
        assert!(ok_line.starts_with("own_check jdot_gr_check good "));
        let (bad_line, bad_fail) = format_binary_inlist_own_check(
            "jdot_gr_check",
            &mk("terminated", 10),
            Some(2e-2),
            Some(1e-2),
        );
        assert!(bad_fail);
        assert!(bad_line.starts_with("own_check jdot_gr_check bad "));
        assert_eq!(
            format_binary_inlist_own_check(
                "double_bh",
                &mk("stopped", 5),
                None,
                None,
            ),
            ("own_check double_bh none - -".to_owned(), false)
        );
    }

    #[test]
    fn write_binary_run_txt_writes_case_and_own_check() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_binary_run_txt_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let summary = BinaryRunSummary {
            models: 2,
            outcome: "terminated".to_owned(),
            reason: None,
            wall_s: 0.5,
            total_retries: 0,
            total_redos: 0,
            max_m_tot_rel: 0.0,
            final_period_days: 1.0,
            final_masses_msun: [1.0, 1.0],
            final_rl_gaps: [0.0, 0.0],
        };
        let (own_line, _) = format_binary_inlist_own_check(
            "jdot_gr_check",
            &summary,
            None,
            None,
        );
        let policy = Policy {
            accept_ids: std::collections::BTreeSet::new(),
            live_dangerously: false,
        };
        write_binary_run_txt(
            &dir,
            "binary_inlist_point_mass",
            "jdot_gr_check",
            &own_line,
            &summary,
            &policy,
            &[],
            None,
            &[],
            Some("star_defaults_switches: burn_row_compose=true"),
        )
        .expect("write_binary_run_txt succeeds");
        let txt = fs::read_to_string(dir.join("run.txt")).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert!(txt.contains("case: jdot_gr_check\n"), "{txt}");
        assert!(txt.contains("own_check jdot_gr_check stop_ok"), "{txt}");
    }

    #[test]
    fn format_binary_star_switches_prints_each_stars_core_edge_reason() {
        let cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let r1 = "core edge where it applies: off for the whole run, because it cannot be used with rotation";
        let r2 = "core edge where it applies: on, with BDF2 burning, in the steps with a convective hydrogen core; the plain scheme in all others";
        let both = format_binary_star_switches(
            &cfg,
            &[("star 1", Some(r1)), ("star 2", Some(r2))],
            &[],
        );
        assert!(both.contains(&format!("star 1: {r1}")), "{both}");
        assert!(both.contains(&format!("star 2: {r2}")), "{both}");
        assert!(!both.contains("\ncore_edge: off"), "{both}");

        let pm =
            format_binary_star_switches(&cfg, &[("star 1", Some(r1))], &[]);
        assert!(pm.contains(&format!("star 1: {r1}")), "{pm}");
        assert!(!pm.contains("star 2:"), "{pm}");
        assert!(!pm.contains("\ncore_edge: off"), "{pm}");
    }

    #[test]
    fn binary_allowed_star_env_includes_mesh_smooth_and_mix_heat_keys() {
        for &key in crate::star_run::MESH_SMOOTH_STAR_ENV {
            assert!(
                crate::star_run::UNIFIED_STAR_ENV.contains(&key),
                "missing {key} in UNIFIED_STAR_ENV"
            );
        }
        for &key in crate::star_run::MIX_HEAT_STAR_ENV {
            assert!(
                crate::star_run::UNIFIED_STAR_ENV.contains(&key),
                "missing {key} in UNIFIED_STAR_ENV"
            );
        }
    }

    #[test]
    fn binary_load_star_refuses_inlist_suite_case() {
        let mut opts = BinaryRunOptions::default();
        opts.inlist_mode = true;
        let err = super::load_star(&opts, 1.0)
            .err()
            .expect("suite case must be refused in synthetic load_star")
            .to_string();
        assert!(err.contains("synthetic no-inlist path"), "{err}");
    }

    #[test]
    fn binary_initial_y_line_prints_loaded_value() {
        let line = super::format_binary_initial_y(
            "star1",
            0.264,
            Path::new("zams_z1m2_y264.data"),
        );
        assert_eq!(
            line,
            "binary_initial_y: star1=0.264 (loaded ZAMS model: zams_z1m2_y264.data)"
        );
    }

    #[test]
    fn binary_refuses_non_identity_accuracy_dial() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert!(super::apply_binary_star_config_with_pairs(
            None,
            &mut cfg,
            &[],
            false,
            None,
            false
        )
        .is_ok());

        for pairs in [
            vec![("STAR_ACCURACY", "4")],
            vec![("STAR_ACCURACY_STEPS", "2")],
            vec![("STAR_ACCURACY_LAYERS", "0.5")],
            vec![("STAR_ACCURACY_SOLVER", "0.5")],
        ] {
            let mut c = StarConfig::new("basic.net", 0.02, 2.0);
            let err = super::apply_binary_star_config_with_pairs(
                None, &mut c, &pairs, false, None, false,
            )
            .err()
            .expect("non-identity accuracy must be refused")
            .to_string();
            assert!(err.contains("refused in binary_run"), "{err}");
            assert!(err.contains("fr, fj, fm, fe"), "{err}");
        }
    }

    #[test]
    fn binary_eps_mdot_inlist_wins_over_default_unless_cli_explicit() {
        let mut c_inlist = StarConfig::new("basic.net", 0.02, 2.0);
        c_inlist.eps_mdot_factor = 0.25;
        super::apply_binary_star_config_with_pairs(
            None,
            &mut c_inlist,
            &[],
            true,
            None,
            true,
        )
        .expect("inlist wins");
        assert_eq!(c_inlist.eps_mdot_factor, 0.25);

        let mut c_cli = StarConfig::new("basic.net", 0.02, 2.0);
        c_cli.eps_mdot_factor = 0.25;
        super::apply_binary_star_config_with_pairs(
            None,
            &mut c_cli,
            &[],
            true,
            Some(0.5),
            true,
        )
        .expect("explicit CLI wins");
        assert_eq!(c_cli.eps_mdot_factor, 0.5);

        let mut c_def = StarConfig::new("basic.net", 0.02, 2.0);
        super::apply_binary_star_config_with_pairs(
            None,
            &mut c_def,
            &[],
            true,
            None,
            false,
        )
        .expect("default 1.0 when mass changes");
        assert_eq!(c_def.eps_mdot_factor, 1.0);
    }
}
