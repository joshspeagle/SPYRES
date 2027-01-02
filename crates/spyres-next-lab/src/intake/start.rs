// SPDX-License-Identifier: GPL-3.0-or-later
//! The start of a case run (`#2225`): the engine starts only from a saved
//! state, the frozen engine's capture of the case. The case's own start
//! (`&star_job`'s `load_saved_model`, `create_pre_main_sequence_model`,
//! or MESA's default ZAMS model) is a shortcut: the run starts from the
//! capture, so the capture must be of the same case and part, and must
//! begin at the part's first model unless the run says it starts late.
//!
//! [`capture_start`] is the rule, shared by `star_run` and the scoreboard:
//! it reads only the manifest text and what the caller passes.

use std::fmt;
use std::path::{Path, PathBuf};

use spyres_next_engine::state::State;
use spyres_next_num::Exact;
use spyres_next_rsp::params::RspParams;
use spyres_next_star::consts::YEAR;
use spyres_next_star::init_initial_model::{
    build_initial_model_with_stats, InitialModelSpec,
};
use spyres_next_star::init_mod::{
    LoadedModel, StartOverrides, UniformCompOverride,
};
use spyres_next_star::init_prems::{build_pre_ms_model, PreMsSpec};
use spyres_next_star::init_zams::ZamsSpec;
use spyres_next_star::mesa_limits::MesaLimitControls;
use spyres_next_star::prems_relax::{relax_after_pre_ms, PreMsRelax};
use spyres_next_star::recipe::StarConfig;
use spyres_next_star::relax::relax as run_relax;
use spyres_next_star::relax_ops::RelaxNumSteps;
use spyres_next_star::species::Species;
use spyres_turb::{MltOption, SemiconvectionOption};

use super::Report;

/// Resolved `&star_job` mass-relaxation request for a [`SavedModSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxMassSpec {
    /// Target mass `new_mass` (`Msun`) when `relax_initial_mass = .true.`.
    pub new_mass: Option<f64>,
    /// `extra_mass_retained_by_remove_H_env` (`Msun`, default `5e-3`) when
    /// `relax_initial_mass_to_remove_H_env = .true.`.
    pub remove_h_env_extra: Option<f64>,
    /// `lg_max_abs_mdot` (`log10(Msun yr^-1)`, default `-100.0`).
    pub lg_max_abs_mdot: f64,
    /// `&controls accrete_same_as_surface` (MESA default `.true.`).
    pub accrete_same_as_surface: bool,
    /// `&controls set_rho_to_dm_div_dV` (MESA default `.true.`).
    pub rho_from_volume: bool,
}

/// `&star_job relax_initial_mass_scale` for a [`SavedModSpec`]
/// (`run_star_support.f90:2480-2487`): every cell's mass scaled in steps to
/// `new_mass` ([`spyres_next_star::relax_ops::RelaxMassScale`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxMassScaleSpec {
    /// `new_mass` (`Msun`).
    pub new_mass: f64,
    /// `dlgm_per_step` (`star_job.defaults:1030`, `1d-3`).
    pub dlgm_per_step: f64,
    /// `change_mass_years_for_dt` (yr; `star_job.defaults:1031`, `1`).
    pub change_mass_years_for_dt: f64,
    /// `&controls set_rho_to_dm_div_dV` (MESA default `.true.`).
    pub rho_from_volume: bool,
}

/// `&star_job relax_Z` / `relax_initial_Z` (`run_star_support.f90:2386-2401`,
/// `relax.f90:3536-3701`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxZSpec {
    /// `new_Z`.
    pub new_z: f64,
    /// `relax_dlnZ` (`controls.defaults:11681`, `0.23025850929940459`).
    pub dlnz: f64,
    /// `relax_Z_minq` (`star_job.defaults:971`, `0`).
    pub minq: f64,
    /// `relax_Z_maxq` (`star_job.defaults:972`, `1`).
    pub maxq: f64,
}

/// `&star_job relax_Y` / `relax_initial_Y` (`run_star_support.f90:2403-2418`,
/// `relax.f90:3704-3875`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxYSpec {
    /// `new_Y`.
    pub new_y: f64,
    /// `relax_dY` (`controls.defaults:11670`, `0.005`).
    pub dy: f64,
    /// `relax_Y_minq` (`star_job.defaults:939`, `0`).
    pub minq: f64,
    /// `relax_Y_maxq` (`star_job.defaults:940`, `1`).
    pub maxq: f64,
}

/// Refuses a mass-adding `relax_initial_mass` when
/// `accrete_same_as_surface = .false.`.
///
/// # Errors
/// Returns an error naming `accrete_same_as_surface` when
/// `target_msun > start_msun && !rm.accrete_same_as_surface`.
pub fn check_relax_mass_accretion(
    rm: &RelaxMassSpec,
    start_msun: f64,
    target_msun: f64,
) -> Result<(), String> {
    if target_msun > start_msun && !rm.accrete_same_as_surface {
        return Err(format!(
            "relax_initial_mass refuses mass gain ({start_msun:.6} -> \
             {target_msun:.6} Msun) when accrete_same_as_surface = .false."
        ));
    }
    Ok(())
}

/// Resolved `.mod` file and `&star_job` overrides for a native start.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedModSpec {
    /// Path to the `.mod` file on disk (may not exist when validation fails).
    pub path: PathBuf,
    /// `&star_job` overrides mapped into [`StartOverrides`].
    pub overrides: StartOverrides,
    /// `relax_initial_to_xaccrete`, before the mass relaxes
    /// (`run_star_support.f90:2241-2244`).
    pub relax_to_xaccrete: Option<RelaxToXaccreteSpec>,
    /// `relax_initial_composition`, `relax_initial_angular_momentum`, and
    /// `relax_initial_entropy` (`run_star_support.f90:2236-2259`).
    pub profile_relaxes: InitialProfileRelaxes,
    /// Optional pre-evolution mass relaxation (`relax_initial_mass` or
    /// `relax_initial_mass_to_remove_H_env`).
    pub relax_mass: Option<RelaxMassSpec>,
    /// `relax_Z` / `relax_initial_Z` (`run_star_support.f90:2386-2401`).
    /// Runs before `relax_Y` (since `relax_Z` can change `Y`).
    pub relax_z: Option<RelaxZSpec>,
    /// `relax_Y` / `relax_initial_Y` (`run_star_support.f90:2403-2418`).
    pub relax_y: Option<RelaxYSpec>,
    /// `relax_initial_mass_scale` / `relax_mass_scale`, after the mass
    /// relaxes and before `relax_core` (`run_star_support.f90:2467-2496`).
    pub relax_mass_scale: Option<RelaxMassScaleSpec>,
    /// Relaxes of `tau_factor` and the irradiation, after the mass's
    /// (`run_star_support.f90:2542-2566`).
    pub relax_surface: RelaxSurfaceSpec,
}

/// `&star_job relax_initial_to_xaccrete` (`run_star_support.f90:2241-2244`,
/// `relax.f90:550-684`): `num_steps_to_relax_composition` models toward
/// the composition `get_xa_for_accretion` gives from the `accretion_*`
/// controls (`adjust_xyz.f90:910-947`), which it reads whatever
/// `accrete_same_as_surface` is.
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxToXaccreteSpec {
    /// `num_steps_to_relax_composition` (default `100`).
    pub num_steps: i64,
    /// The accreted composition's controls.
    pub accretion: spyres_next_star::accretion::AccretionComposition,
}

/// `&star_job relax_core`, `relax_initial_tau_factor` and
/// `relax_initial_irradiation` for a start from a saved model, run in
/// MESA's order after the mass relaxes
/// (`star/job/run_star_support.f90:2489-2566`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RelaxSurfaceSpec {
    /// `(start, relax_to_this_tau_factor, dlogtau_factor)` when
    /// `relax_initial_tau_factor = .true.`; `start` is
    /// `set_to_this_tau_factor` under `set_tau_factor` or
    /// `set_initial_tau_factor` (`run_star_support.f90:1949-1953`), else
    /// the saved model's (`read_model.f90:307-315`, 1 when its header has
    /// none).
    pub tau_factor: Option<(f64, f64, f64)>,
    /// `relax_initial_irradiation`: the irradiation of `&controls` before
    /// it, the target (`relax_to_this_irrad_flux`, `irrad_col_depth`),
    /// `relax_irradiation_min_steps` and `relax_irradiation_max_yrs_dt`.
    pub irradiation: Option<RelaxIrradiationSpec>,
    /// `relax_core` or `relax_initial_core`, which runs before the other
    /// two (`run_star_support.f90:2489-2497`).
    pub core: Option<spyres_next_star::relax_core::RelaxCore>,
}

/// The parameters of `relax_initial_irradiation`
/// ([`RelaxSurfaceSpec::irradiation`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxIrradiationSpec {
    /// `irradiation_flux` and `column_depth_for_irradiation` of
    /// `&controls`, before the relax.
    pub old: spyres_next_star::irradiation::Irradiation,
    /// `relax_to_this_irrad_flux` and `irrad_col_depth`.
    pub target: spyres_next_star::irradiation::Irradiation,
    /// `relax_irradiation_min_steps`.
    pub min_steps: u64,
    /// `relax_irradiation_max_yrs_dt` (yr).
    pub max_yrs_dt: f64,
}

/// Parsed default ZAMS start request before catalog path resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct ZamsStartRequest {
    /// Catalog filename from `&controls zams_filename`.
    pub filename: String,
    /// Parameters and `&star_job` overrides passed to
    /// [`spyres_next_star::init_zams`].
    pub spec: ZamsSpec,
}

/// Parsed `create_pre_main_sequence_model = .true.` start request mapped into
/// [`PreMsSpec`] (no relax loop is executed here; wiring into `star_run`
/// waits for the general relax phase).
#[derive(Debug, Clone, PartialEq)]
pub struct PreMsStartRequest {
    /// Typed parameters, microphysics options, and overrides for
    /// [`spyres_next_star::init_prems::build_pre_ms_model`].
    pub spec: PreMsSpec,
}

/// Parsed `create_initial_model = .true.` start request mapped into
/// [`InitialModelSpec`].
#[derive(Debug, Clone, PartialEq)]
pub struct InitialModelStartRequest {
    /// Typed parameters and overrides for
    /// [`spyres_next_star::init_initial_model::build_initial_model`].
    pub spec: InitialModelSpec,
}

/// `&star_job relax_initial_composition` (`run_star_support.f90:2236-2239`,
/// `relax.f90:316-545`).
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxCompositionSpec {
    /// Resolved path to `relax_composition_filename`.
    pub path: PathBuf,
    /// `num_steps_to_relax_composition` (default `100`).
    pub num_steps: i64,
    /// `timescale_for_relax_composition` (seconds; default `-1.0`).
    pub timescale_s: f64,
}

/// `&star_job relax_initial_angular_momentum`
/// (`run_star_support.f90:2251-2254`, `relax.f90:947-1238`).
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxAngularMomentumSpec {
    /// Resolved path to `relax_angular_momentum_filename`.
    pub path: PathBuf,
    /// `timescale_for_relax_angular_momentum` (yr; default `1e-10`).
    pub timescale_yr: f64,
    /// `max_dt_for_relax_angular_momentum` (yr; default `1e-9`).
    pub max_dt_yr: f64,
    /// `num_timescales_for_relax_angular_momentum` (default `1000`).
    pub num_timescales: f64,
    /// `max_steps_to_relax_angular_momentum` (default `1000`).
    pub max_steps: i64,
    /// `relax_angular_momentum_constant_omega_center` (default `true`).
    pub constant_omega_center: bool,
}

/// `&star_job relax_initial_entropy` (`run_star_support.f90:2256-2259`,
/// `relax.f90:694-945`).
#[derive(Debug, Clone, PartialEq)]
pub struct RelaxEntropySpec {
    /// Resolved path to `relax_entropy_filename`.
    pub path: PathBuf,
    /// `timescale_for_relax_entropy` (yr; default `1e-9`).
    pub timescale_yr: f64,
    /// `max_dt_for_relax_entropy` (yr; default `1e-9`).
    pub max_dt_yr: f64,
    /// `num_timescales_for_relax_entropy` (default `100`).
    pub num_timescales: f64,
    /// `max_steps_to_relax_entropy` (default `1000`).
    pub max_steps: i64,
}

/// Profile-driven initial relaxes shared by saved-model and ZAMS starts, in
/// MESA's order (`run_star_support.f90:2236-2259`): composition, then angular
/// momentum, then entropy.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InitialProfileRelaxes {
    /// `relax_initial_composition`.
    pub composition: Option<RelaxCompositionSpec>,
    /// `relax_initial_angular_momentum`.
    pub angular_momentum: Option<RelaxAngularMomentumSpec>,
    /// `relax_initial_entropy`.
    pub entropy: Option<RelaxEntropySpec>,
}

/// Resolved default ZAMS catalog path and parameters for a native start.
#[derive(Debug, Clone, PartialEq)]
pub struct ZamsStartSpec {
    /// Path to the `zams_*.data` catalog on disk.
    pub path: PathBuf,
    /// Parameters and `&star_job` overrides passed to
    /// [`spyres_next_star::init_zams`].
    pub spec: ZamsSpec,
    /// `relax_initial_composition`, `relax_initial_angular_momentum`, and
    /// `relax_initial_entropy` (`run_star_support.f90:2236-2259`).
    pub profile_relaxes: InitialProfileRelaxes,
}

/// How a `star_run` invocation obtains its starting state.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum StartSource {
    /// Frozen-engine capture directory (`manifest.toml` + `stepdump.txt`).
    Capture {
        /// Capture directory.
        dir: PathBuf,
        /// First evolved model number in the capture.
        first_model: u64,
        /// Run-record description line.
        note: String,
    },
    /// Native MESA `.mod` start loaded by [`spyres_next_star::init_mod`].
    SavedMod {
        /// Resolved `.mod` path and overrides.
        spec: SavedModSpec,
        /// Run-record description line.
        note: String,
    },
    /// Native MESA default ZAMS start loaded by
    /// [`spyres_next_star::init_zams`].
    Zams {
        /// Resolved ZAMS catalog path, parameters, and overrides.
        spec: ZamsStartSpec,
        /// Run-record description line.
        note: String,
    },
    /// Native pre-main-sequence start built by
    /// [`spyres_next_star::init_prems::build_pre_ms_model`] and relaxed by
    /// [`spyres_next_star::prems_relax::relax_after_pre_ms`].
    PreMs {
        /// Parsed pre-MS request from the case's inlists.
        req: Box<PreMsStartRequest>,
        /// Run-record description line.
        note: String,
    },
    /// Native adiabatic initial model start built by
    /// [`spyres_next_star::init_initial_model::build_initial_model`] and
    /// optionally relaxed with [`RelaxNumSteps`] (`init.f90:1110-1117`).
    InitialModel {
        /// Parsed initial-model request from the case's inlists.
        req: Box<InitialModelStartRequest>,
        /// Run-record description line.
        note: String,
    },
}

/// The configuration a start-up relax runs with: the run's, with backward
/// Euler in time. A relax is MESA's construction of the start model, not
/// part of the evolution, so the run's time scheme (`#2225`) does not apply
/// to it and a run's start model does not depend on that setting.
pub fn relax_config(cfg: &StarConfig) -> StarConfig {
    let mut c = cfg.clone();
    c.time_scheme = spyres_next_star::physics::TimeScheme::BackwardEuler;
    c
}

/// [`relax_config`] for the relaxes that build the start model (pre-main
/// sequence, initial model): with `tau_factor` 1, since MESA sets
/// `set_to_this_tau_factor` only after loading or creating the model
/// (`run_star_support.f90:459-464`, `:1949-1953`).
#[must_use]
pub fn creation_config(cfg: &StarConfig) -> StarConfig {
    let mut c = relax_config(cfg);
    if let spyres_next_star::surface::Surface::TTau(t) = &mut c.surface {
        t.tau_factor = 1.0;
    }
    c
}

/// Builds and relaxes a pre-main-sequence starting state using the single
/// shared call sequence for both `star_run` (`STAR_START=prems`) and
/// `tests/make_zams_start.rs` (`build_pre_ms_model` -> `PreMsRelax::mesa` ->
/// `relax_after_pre_ms`).
///
/// # Errors
/// Returns a message if the network cannot be loaded, `build_pre_ms_model`
/// fails or omits `dt_next`, `pre_ms_relax_num_steps` is negative, or
/// `relax_after_pre_ms` fails.
pub fn build_and_relax_pre_ms(
    cfg: &StarConfig,
    req: &PreMsStartRequest,
) -> Result<State, String> {
    let sp =
        Species::of_net_in_dir(&cfg.net_name, cfg.special_rates.dir.as_deref())
            .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
    let mut built = build_pre_ms_model(&sp, &req.spec)
        .map_err(|e| format!("pre-MS build: {e}"))?;
    spyres_next_star::init_mod::apply_start_overrides_with_receipts(
        &mut built,
        &req.spec.overrides,
        cfg.receipts.as_ref(),
    );
    let dt = built
        .dt_next
        .ok_or_else(|| "pre-MS build did not return dt_next".to_owned())?;
    let cfg_relax = creation_config(cfg);
    let mut relax = PreMsRelax::mesa(req.spec.initial_mass, dt);
    relax.relax_num_steps = u64::try_from(req.spec.pre_ms_relax_num_steps)
        .map_err(|_| {
            "pre_ms_relax_num_steps must be non-negative".to_owned()
        })?;
    if !req.spec.pre_ms_relax_to_start_radiative_core {
        relax.radiative_core = None;
    }
    let relaxed = relax_after_pre_ms::<Exact>(&cfg_relax, built.state, &relax)
        .map_err(|e| format!("pre-MS relax: {e}"))?;
    let total_eval_backoffs: u64 =
        relaxed.relaxes.iter().map(|r| r.eval_backoffs).sum();
    eprintln!(
        "pre-MS relax: eval_backoffs {total_eval_backoffs} (mode {:?})",
        cfg.eval_backoff
    );
    for (i, r) in relaxed.relaxes.iter().enumerate() {
        if r.eval_backoffs > 0 {
            eprintln!(
                "  relax[{i}] ({}): steps {} eval_backoffs {}",
                r.stop, r.steps, r.eval_backoffs
            );
        }
    }
    let mut final_state = relaxed.final_state;
    spyres_next_star::init_mod::apply_uniform_initial_composition(
        &mut final_state,
        &sp,
        &req.spec.overrides,
    )
    .map_err(|e| format!("set_uniform_initial_composition: {e}"))?;
    Ok(final_state)
}

/// Shooting diagnostics returned by [`build_and_relax_initial_model`] so
/// callers (`star_run`) handle reporting without printing from library code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InitialModelStats {
    /// Number of 2D Newton shooting iterations executed.
    pub shoots: u64,
    /// Total `FastEos::eval_zone` evaluations summed deterministically.
    pub eos_evals: u64,
    /// Number of zones in the built initial model (before optional relax).
    pub built_zones: usize,
}

/// Builds and optionally relaxes an adiabatic initial model
/// (`init.f90:950-966, 1110-1117`).
///
/// # Errors
/// Returns a message if the network cannot be loaded,
/// `build_initial_model_with_stats` fails or omits `dt_next`, or
/// [`RelaxNumSteps`] fails.
pub fn build_and_relax_initial_model(
    cfg: &StarConfig,
    req: &InitialModelStartRequest,
) -> Result<(State, InitialModelStats), String> {
    let sp =
        Species::of_net_in_dir(&cfg.net_name, cfg.special_rates.dir.as_deref())
            .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
    let mut built = build_initial_model_with_stats(&sp, &req.spec)
        .map_err(|e| format!("create_initial_model build: {e}"))?;
    spyres_next_star::init_mod::apply_start_overrides_with_receipts(
        &mut built.model,
        &req.spec.overrides,
        cfg.receipts.as_ref(),
    );
    let stats = InitialModelStats {
        shoots: built.shoots,
        eos_evals: built.eos_evals,
        built_zones: built.model.state.n_zones(),
    };
    let loaded = built.model;
    // MESA checks `initial_model_relax_num_steps > 0` (`init.f90:1110-1111`);
    // 0 or negative means skip the relax step.
    let mut final_state = if req.spec.relax_num_steps <= 0 {
        loaded.state
    } else {
        #[allow(clippy::cast_sign_loss)]
        let n_relax = req.spec.relax_num_steps as u64;
        let dt = loaded.dt_next.ok_or_else(|| {
            "create_initial_model did not return dt_next".to_owned()
        })?;
        let mut op = RelaxNumSteps {
            n: n_relax,
            max_dt: dt,
        };
        let (out, _) =
            run_relax::<Exact>(&creation_config(cfg), loaded.state, &mut op)
                .map_err(|e| format!("create_initial_model relax: {e}"))?;
        out.final_state
    };
    spyres_next_star::init_mod::apply_uniform_initial_composition(
        &mut final_state,
        &sp,
        &req.spec.overrides,
    )
    .map_err(|e| format!("set_uniform_initial_composition: {e}"))?;
    Ok((final_state, stats))
}

/// Parses `create_initial_model = .true.` from a case intake report into
/// [`InitialModelStartRequest`].
///
/// # Errors
/// Returns a message naming any missing, invalid, or non-positive control.
pub fn parse_initial_model_start_request(
    report: &Report,
    cfg: &StarConfig,
) -> Result<Option<InitialModelStartRequest>, String> {
    if !job_bool(report, "create_initial_model") {
        return Ok(None);
    }
    validate_common_start_gates("create_initial_model", report)?;
    let use_other_builder = report.lines.iter().any(|l| {
        l.group == "controls"
            && l.name == "use_other_build_initial_model"
            && matches!(
                l.value.trim().to_ascii_lowercase().as_str(),
                ".true." | "true" | "t"
            )
    });
    if !use_other_builder {
        if let Some(l) = report.lines.iter().find(|l| {
            l.group == "eos"
                && l.source != "default"
                && !is_eos_include_line(&l.name)
        }) {
            return Err(format!(
                "create_initial_model intake does not yet map non-default \
                 &eos {} = {}",
                l.name, l.value
            ));
        }
    }
    let mass_g = if use_other_builder {
        parse_opt_f64(
            report,
            "star_job",
            "mass_in_gm_for_create_initial_model",
        )?
        .unwrap_or(0.0)
    } else {
        let m =
            parse_required_f64(report, "mass_in_gm_for_create_initial_model")?;
        if !m.is_finite() || m <= 0.0 {
            return Err(format!(
                "&star_job mass_in_gm_for_create_initial_model = {m} must be \
                 positive"
            ));
        }
        m
    };
    let radius_cm = if use_other_builder {
        parse_opt_f64(
            report,
            "star_job",
            "radius_in_cm_for_create_initial_model",
        )?
        .unwrap_or(0.0)
    } else {
        let r = parse_required_f64(
            report,
            "radius_in_cm_for_create_initial_model",
        )?;
        if !r.is_finite() || r <= 0.0 {
            return Err(format!(
                "&star_job radius_in_cm_for_create_initial_model = {r} \
                 must be positive"
            ));
        }
        r
    };
    let initial_z = if use_other_builder {
        parse_opt_f64(report, "controls", "initial_z")?.unwrap_or(cfg.zbase)
    } else {
        parse_controls_required_f64(report, "initial_z")?
    };
    let mut spec = InitialModelSpec::new(mass_g, radius_cm, initial_z);
    if let Some(v) = parse_opt_f64(report, "controls", "initial_y")? {
        spec.initial_y = v;
    }
    if let Some(v) = parse_opt_i64(report, "star_job", "initial_zfracs")? {
        let zf = i32::try_from(v).map_err(|e| {
            format!("&star_job initial_zfracs = {v} out of range ({e})")
        })?;
        spec.initial_zfracs = zf;
    }
    if let Some(v) =
        parse_opt_bool(report, "star_job", "dump_missing_metals_into_heaviest")?
    {
        spec.dump_missing_metals_into_heaviest = v;
    }
    if let Some(v) = parse_opt_f64(report, "star_job", "initial_model_eps")? {
        spec.initial_model_eps = v;
    }
    if let Some(v) = parse_opt_f64(
        report,
        "star_job",
        "center_logp_1st_try_for_create_initial_model",
    )? {
        spec.center_log_p_1st_try = v;
    }
    if let Some(v) = parse_opt_f64(
        report,
        "star_job",
        "entropy_1st_try_for_create_initial_model",
    )? {
        spec.entropy_1st_try = v;
    }
    if let Some(v) =
        parse_opt_i64(report, "star_job", "max_tries_for_create_initial_model")?
    {
        spec.max_tries = usize::try_from(v).map_err(|_| {
            format!(
                "&star_job max_tries_for_create_initial_model = {v} must be \
                 >= 0"
            )
        })?;
    }
    if let Some(v) = parse_opt_f64(
        report,
        "star_job",
        "abs_e01_tolerance_for_create_initial_model",
    )? {
        spec.abs_e01_tol = v;
    }
    if let Some(v) = parse_opt_f64(
        report,
        "star_job",
        "abs_e02_tolerance_for_create_initial_model",
    )? {
        spec.abs_e02_tol = v;
    }
    if let Some(v) =
        parse_opt_i64(report, "star_job", "initial_model_relax_num_steps")?
    {
        spec.relax_num_steps = v;
    }
    spec.net_name = cfg.net_name.clone();
    spec.kap_cfg = cfg.kap.clone();
    spec.kap_cfg.zbase = cfg.zbase;
    spec.overrides = parse_start_overrides(report)?;
    Ok(Some(InitialModelStartRequest { spec }))
}

/// Resolves `load_model_filename` inside `case_dir`, checking `<file>` first
/// and then `standard_<file>` (shipped test-suite model copies).
#[must_use]
pub fn resolve_mod_file(case_dir: &Path, filename: &str) -> Option<PathBuf> {
    let trimmed = filename.trim_matches('\'').trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = case_dir.join(trimmed);
    if direct.is_file() {
        return Some(direct);
    }
    let std_name = case_dir.join(format!("standard_{trimmed}"));
    std_name.is_file().then_some(std_name)
}

fn parse_required_f64(report: &Report, name: &str) -> Result<f64, String> {
    let raw = job_value(report, name)
        .ok_or_else(|| format!("&star_job {name} is missing or unset"))?;
    let val =
        raw.trim()
            .replace(['D', 'd'], "E")
            .parse::<f64>()
            .map_err(|e| {
                format!(
                    "&star_job {name} = {raw:?} is not a valid number ({e})"
                )
            })?;
    if !val.is_finite() {
        return Err(format!("&star_job {name} = {raw:?} must be finite"));
    }
    Ok(val)
}

fn parse_optional_f64(
    report: &Report,
    name: &str,
) -> Result<Option<f64>, String> {
    let Some(raw) = job_value(report, name) else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "(unset)" {
        return Ok(None);
    }
    let val = trimmed
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .map_err(|e| {
            format!("&star_job {name} = {raw:?} is not a valid number ({e})")
        })?;
    if !val.is_finite() {
        return Err(format!("&star_job {name} = {raw:?} must be finite"));
    }
    Ok(Some(val))
}

fn parse_dt_override(
    report: &Report,
    switch_name: &str,
) -> Result<(Option<f64>, Option<f64>), String> {
    let yr = parse_optional_f64(report, "years_for_initial_dt")?;
    let sec = parse_optional_f64(report, "seconds_for_initial_dt")?;
    if let Some(y) = yr.filter(|&v| v > 0.0) {
        Ok((Some(y), None))
    } else if let Some(s) = sec.filter(|&v| v > 0.0) {
        Ok((None, Some(s)))
    } else {
        Err(format!(
            "&star_job {switch_name} = .true. requires positive \
             years_for_initial_dt or seconds_for_initial_dt \
             (got years_for_initial_dt={yr:?}, seconds_for_initial_dt={sec:?})"
        ))
    }
}

fn parse_optional_job_bool(
    report: &Report,
    name: &str,
) -> Result<Option<bool>, String> {
    let Some(raw) = job_value(report, name) else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "(unset)" {
        return Ok(None);
    }
    if trimmed.eq_ignore_ascii_case(".true.") {
        Ok(Some(true))
    } else if trimmed.eq_ignore_ascii_case(".false.") {
        Ok(Some(false))
    } else {
        Err(format!(
            "&star_job {name} = {raw:?} must be .true. or .false."
        ))
    }
}

fn job_bool(report: &Report, name: &str) -> bool {
    job_value(report, name)
        .is_some_and(|v| v.trim().eq_ignore_ascii_case(".true."))
}

pub(crate) fn parse_start_overrides(
    report: &Report,
) -> Result<StartOverrides, String> {
    let mut ov = StartOverrides::default();
    if job_bool(report, "set_initial_age") {
        ov.set_initial_age_yr =
            Some(parse_required_f64(report, "initial_age")?);
    }
    if job_bool(report, "set_initial_model_number") {
        let raw =
            job_value(report, "initial_model_number").ok_or_else(|| {
                "&star_job set_initial_model_number = .true. requires \
             initial_model_number"
                    .to_owned()
            })?;
        ov.set_initial_model_number =
            Some(raw.trim().parse::<u64>().map_err(|e| {
                format!(
                    "&star_job initial_model_number = {raw:?} is not a valid \
                     u64 ({e})"
                )
            })?);
    }
    if job_bool(report, "set_initial_dt") {
        let (yr, sec) = parse_dt_override(report, "set_initial_dt")?;
        ov.set_initial_dt_yr = yr;
        ov.set_initial_dt_sec = sec;
    }
    if job_bool(report, "limit_initial_dt") {
        let (yr, sec) = parse_dt_override(report, "limit_initial_dt")?;
        ov.limit_initial_dt_yr = yr;
        ov.limit_initial_dt_sec = sec;
    }
    if job_bool(report, "set_initial_cumulative_energy_error") {
        ov.set_initial_cumulative_energy_error =
            Some(parse_required_f64(report, "new_cumulative_energy_error")?);
    }
    if job_bool(report, "set_initial_number_retries") {
        let raw =
            job_value(report, "initial_number_retries").ok_or_else(|| {
                "&star_job set_initial_number_retries = .true. requires \
             initial_number_retries"
                    .to_owned()
            })?;
        let val = raw.trim().parse::<i32>().map_err(|e| {
            format!(
                "&star_job initial_number_retries = {raw:?} is not a valid \
                 i32 ({e})"
            )
        })?;
        if val < 0 {
            return Err(format!(
                "&star_job initial_number_retries = {val} must be >= 0"
            ));
        }
        ov.set_initial_number_retries = Some(val);
    }
    ov.net_change = job_bool(report, "change_net")
        || job_bool(report, "change_initial_net");
    // `change_Z` or `change_initial_Z` (`run_star_support.f90:2290-2298`),
    // after the network change and the uniform composition.
    if job_bool(report, "change_z") || job_bool(report, "change_initial_z") {
        let z = parse_optional_f64(report, "new_z")?.ok_or(
            "&star_job change_Z / change_initial_Z requires new_Z".to_owned(),
        )?;
        ov.new_z = Some(z);
    }
    if let Some(raw) = job_value(report, "adjust_abundances_for_new_isos") {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case(".true.") {
            ov.adjust_abundances_for_new_isos = Some(true);
        } else if trimmed.eq_ignore_ascii_case(".false.") {
            ov.adjust_abundances_for_new_isos = Some(false);
        } else {
            return Err(format!(
                "&star_job adjust_abundances_for_new_isos = {raw:?} \
                 must be .true. or .false."
            ));
        }
    }
    ov.lgt_lo_for_set_new_abundances =
        parse_controls_optional_f64(report, "lgt_lo_for_set_new_abundances")?;
    ov.lgt_hi_for_set_new_abundances =
        parse_controls_optional_f64(report, "lgt_hi_for_set_new_abundances")?;
    if let (Some(lo), Some(hi)) = (
        ov.lgt_lo_for_set_new_abundances,
        ov.lgt_hi_for_set_new_abundances,
    ) {
        if lo >= hi {
            return Err(format!(
                "&controls lgT_lo_for_set_new_abundances ({lo}) must be \
                 < lgT_hi_for_set_new_abundances ({hi})"
            ));
        }
    }
    if let Some(t) =
        parse_optional_f64(report, "remove_initial_center_by_temperature")?
    {
        if t < 0.0 {
            return Err(format!(
                "&star_job remove_initial_center_by_temperature = {t} \
                 must be >= 0"
            ));
        }
        ov.remove_initial_center_by_temperature = (t > 0.0).then_some(t);
    }
    if let Some(s) =
        parse_optional_f64(report, "remove_initial_center_by_entropy")?
    {
        if s < 0.0 {
            return Err(format!(
                "&star_job remove_initial_center_by_entropy = {s} must be >= 0"
            ));
        }
        ov.remove_initial_center_by_entropy = (s > 0.0).then_some(s);
    }
    ov.remove_center_adjust_l_center =
        parse_optional_job_bool(report, "remove_center_adjust_l_center")?;
    ov.remove_center_set_zero_v_center =
        parse_optional_job_bool(report, "remove_center_set_zero_v_center")?;
    if job_bool(report, "set_uniform_initial_composition") {
        const TINY: f64 = 1.0e-15;
        let h1 =
            parse_opt_f64(report, "star_job", "initial_h1")?.unwrap_or(-1.0);
        let h2 =
            parse_opt_f64(report, "star_job", "initial_h2")?.unwrap_or(-1.0);
        let he3 =
            parse_opt_f64(report, "star_job", "initial_he3")?.unwrap_or(-1.0);
        let he4 =
            parse_opt_f64(report, "star_job", "initial_he4")?.unwrap_or(-1.0);
        for (name, val) in [
            ("initial_h1", h1),
            ("initial_h2", h2),
            ("initial_he3", he3),
            ("initial_he4", he4),
        ] {
            if !val.is_finite() || (val < 0.0 && val.abs() > TINY) {
                return Err(format!(
                    "&star_job set_uniform_initial_composition = .true. \
                     requires finite {name} >= -{TINY:e} (got {val})"
                ));
            }
        }
        let sum = h1 + h2 + he3 + he4;
        if sum > 1.0 + TINY {
            return Err(format!(
                "&star_job set_uniform_initial_composition mass fractions \
                 sum to {sum} > 1 + {TINY:e}"
            ));
        }
        let zf =
            parse_opt_i64(report, "star_job", "initial_zfracs")?.unwrap_or(3);
        let initial_zfracs = i32::try_from(zf).map_err(|e| {
            format!("&star_job initial_zfracs = {zf} out of range ({e})")
        })?;
        if initial_zfracs == 0 {
            return Err(String::from(
                "&star_job set_uniform_initial_composition refuses custom \
                 initial_zfracs = 0",
            ));
        }
        if 1.0 - sum >= 1.0e-8 && !(1..=10).contains(&initial_zfracs) {
            return Err(format!(
                "&star_job set_uniform_initial_composition refuses \
                 initial_zfracs = {initial_zfracs} with non-zero metals"
            ));
        }
        let dump_missing_metals_into_heaviest = parse_opt_bool(
            report,
            "star_job",
            "dump_missing_metals_into_heaviest",
        )?
        .unwrap_or(true);
        ov.uniform_comp = Some(UniformCompOverride {
            h1,
            h2,
            he3,
            he4,
            initial_zfracs,
            dump_missing_metals_into_heaviest,
        });
    }
    Ok(ov)
}

fn parse_controls_optional_f64(
    report: &Report,
    name: &str,
) -> Result<Option<f64>, String> {
    let Some(raw) = controls_value(report, name) else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "(unset)" {
        return Ok(None);
    }
    let val = trimmed
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .map_err(|e| {
            format!("&controls {name} = {raw:?} is not a valid number ({e})")
        })?;
    if !val.is_finite() {
        return Err(format!("&controls {name} = {raw:?} must be finite"));
    }
    Ok(Some(val))
}

fn parse_controls_required_f64(
    report: &Report,
    name: &str,
) -> Result<f64, String> {
    let raw = controls_value(report, name)
        .ok_or_else(|| format!("&controls {name} is missing or unset"))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "(unset)" {
        return Err(format!("&controls {name} is missing or unset"));
    }
    let val = trimmed
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .map_err(|e| {
            format!("&controls {name} = {raw:?} is not a valid number ({e})")
        })?;
    if !val.is_finite() {
        return Err(format!("&controls {name} = {raw:?} must be finite"));
    }
    Ok(val)
}

fn is_default_zams(report: &Report) -> bool {
    !START_SWITCHES.iter().any(|sw| job_bool(report, sw))
}

/// Resolves `zams_filename` inside `case_dir` first, then
/// `<mesa_dir>/data/star_data/zams_models/<filename>`
/// (`star/private/init_model.f90:162-173`).
///
/// # Errors
/// Returns a message naming `zams_filename` and the searched paths when blank
/// or absent.
pub fn resolve_zams_file(
    case_dir: &Path,
    mesa_dir: &Path,
    filename: &str,
) -> Result<PathBuf, String> {
    let trimmed = filename.trim_matches(['\'', '"']).trim();
    if trimmed.is_empty() || trimmed == "(unset)" {
        return Err("&controls zams_filename must not be blank".to_owned());
    }
    let local = case_dir.join(trimmed);
    if local.is_file() {
        return Ok(local);
    }
    let mesa_path = mesa_dir
        .join("data")
        .join("star_data")
        .join("zams_models")
        .join(trimmed);
    if mesa_path.is_file() {
        return Ok(mesa_path);
    }
    Err(format!(
        "STAR_START=zams: zams_filename '{trimmed}' not found at '{}' or '{}' \
         (set MESA_DIR to a MESA installation)",
        local.display(),
        mesa_path.display()
    ))
}

/// Extracts [`ZamsStartRequest`] from a case intake report when no explicit
/// start switch in `START_SWITCHES` is `.true.`. Returns `Ok(None)` when the
/// case uses another start switch.
///
/// # Errors
/// Returns a message naming the offending `&controls` or `&star_job` control
/// when `zams_filename`, `initial_mass`, `initial_z`, `initial_y`, or an
/// enabled override is missing, blank, unparseable, or non-finite.
pub fn parse_zams_start_request(
    report: &Report,
) -> Result<Option<ZamsStartRequest>, String> {
    if !is_default_zams(report) {
        return Ok(None);
    }
    let raw_file =
        controls_value(report, "zams_filename").ok_or_else(|| {
            "&controls zams_filename is missing or unset".to_owned()
        })?;
    let filename = raw_file.trim_matches(['\'', '"']).trim();
    if filename.is_empty() || filename == "(unset)" {
        return Err("&controls zams_filename must not be blank".to_owned());
    }
    let initial_mass = parse_controls_required_f64(report, "initial_mass")?;
    let initial_z = parse_controls_required_f64(report, "initial_z")?;
    let initial_y = parse_controls_required_f64(report, "initial_y")?;
    let overrides = parse_start_overrides(report)?;
    Ok(Some(ZamsStartRequest {
        filename: filename.to_owned(),
        spec: ZamsSpec {
            initial_mass,
            initial_z,
            initial_y,
            overrides,
        },
    }))
}

fn parse_opt_f64(
    report: &Report,
    group: &str,
    name: &str,
) -> Result<Option<f64>, String> {
    let Some(raw) = report
        .lines
        .iter()
        .find(|l| l.group == group && l.name == name)
        .map(|l| l.value.as_str())
    else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "(unset)" {
        return Ok(None);
    }
    let val = trimmed
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .map_err(|e| {
            format!("&{group} {name} = {raw:?} is not a valid number ({e})")
        })?;
    if !val.is_finite() {
        return Err(format!("&{group} {name} = {raw:?} must be finite"));
    }
    Ok(Some(val))
}

fn parse_opt_bool(
    report: &Report,
    group: &str,
    name: &str,
) -> Result<Option<bool>, String> {
    let Some(raw) = report
        .lines
        .iter()
        .find(|l| l.group == group && l.name == name)
        .map(|l| l.value.as_str())
    else {
        return Ok(None);
    };
    let t = raw.trim();
    if t.eq_ignore_ascii_case(".true.") || t.eq_ignore_ascii_case("true") {
        Ok(Some(true))
    } else if t.eq_ignore_ascii_case(".false.")
        || t.eq_ignore_ascii_case("false")
    {
        Ok(Some(false))
    } else if t.is_empty() || t == "(unset)" {
        Ok(None)
    } else {
        Err(format!("&{group} {name} = {raw:?} is not a valid bool"))
    }
}

fn parse_opt_i64(
    report: &Report,
    group: &str,
    name: &str,
) -> Result<Option<i64>, String> {
    let Some(raw) = report
        .lines
        .iter()
        .find(|l| l.group == group && l.name == name)
        .map(|l| l.value.as_str())
    else {
        return Ok(None);
    };
    let t = raw.trim();
    if t.is_empty() || t == "(unset)" {
        return Ok(None);
    }
    t.parse::<i64>()
        .map(Some)
        .map_err(|e| format!("&{group} {name} = {raw:?} is not an int ({e})"))
}

fn parse_mlt_option(raw: &str) -> Result<MltOption, String> {
    match raw.trim().trim_matches(['\'', '"']).trim() {
        "TDC" => Ok(MltOption::Tdc),
        "Cox" => Ok(MltOption::Cox),
        "Henyey" => Ok(MltOption::Henyey),
        "ML1" => Ok(MltOption::Ml1),
        "ML2" => Ok(MltOption::Ml2),
        "Mihalas" => Ok(MltOption::Mihalas),
        "none" => Ok(MltOption::None),
        other => Err(format!(
            "&controls mlt_option = {other:?} is unsupported for pre-MS"
        )),
    }
}

fn parse_sc_option(raw: &str) -> Result<SemiconvectionOption, String> {
    match raw.trim().trim_matches(['\'', '"']).trim() {
        "Langer_85 mixing; gradT = gradr" => {
            Ok(SemiconvectionOption::Langer85GradTIsGradr)
        }
        "Langer_85" => Ok(SemiconvectionOption::Langer85),
        other => Err(format!(
            "&controls semiconvection_option = {other:?} is unsupported for \
             pre-MS"
        )),
    }
}

/// Returns `true` when `name` (with optional `(k)` array subscript) is an
/// exact `&eos` include directive (`#2489`).
fn is_eos_include_line(name: &str) -> bool {
    let base = name.split('(').next().unwrap_or(name);
    super::EOS_KAP_INCLUDE_KEYS.contains(&("eos", base))
}

/// Extracts [`PreMsStartRequest`] when
/// `&star_job create_pre_main_sequence_model = .true.`, mapping every
/// [`PreMsSpec`] field explicitly and failing closed on unsupported values.
/// Returns `Ok(None)` when `create_pre_main_sequence_model` is not `.true.`.
///
/// # Errors
/// Returns a message naming any offending control (missing required scalar,
/// non-finite/malformed value, custom `initial_zfracs = 0`, non-default `&eos`
/// setting, unsupported MLT/semiconvection option, blank `new_net_name`, or an
/// unsupported start-only relax/composition/rotation gate).
#[allow(clippy::too_many_lines)]
pub fn parse_pre_ms_start_request(
    report: &Report,
    cfg: &StarConfig,
) -> Result<Option<PreMsStartRequest>, String> {
    if !job_bool(report, "create_pre_main_sequence_model") {
        return Ok(None);
    }
    validate_common_start_gates("pre-MS start", report)?;
    // The blend's component switches reach the build through
    // `cfg.eos_config()` (`StarConfig::eos_components`); `use_PC` and
    // `use_CMS` are accepted at MESA's `.false.` only.
    let mapped = |l: &super::Line| match l.name.as_str() {
        "use_skye" | "use_freeeos" | "use_opal_scvh" => true,
        "use_pc" | "use_cms" => l.value.trim().eq_ignore_ascii_case(".false."),
        n => is_eos_include_line(n),
    };
    if let Some(l) = report
        .lines
        .iter()
        .find(|l| l.group == "eos" && l.source != "default" && !mapped(l))
    {
        return Err(format!(
            "pre-MS intake does not yet map non-default &eos {} = {}",
            l.name, l.value
        ));
    }
    let initial_mass = parse_controls_required_f64(report, "initial_mass")?;
    let initial_z = parse_controls_required_f64(report, "initial_z")?;
    let initial_y = parse_controls_required_f64(report, "initial_y")?;
    let mut spec = PreMsSpec::new(initial_mass, initial_z);
    spec.initial_y = initial_y;
    if let Some(v) = parse_opt_f64(report, "controls", "initial_he3")? {
        spec.initial_he3 = v;
    }
    if let Some(v) = parse_opt_f64(report, "star_job", "pre_ms_t_c")? {
        spec.pre_ms_t_c = v;
    }
    if let Some(v) = parse_opt_f64(report, "star_job", "pre_ms_guess_rho_c")? {
        spec.pre_ms_guess_rho_c = v;
    }
    if let Some(v) = parse_opt_f64(report, "star_job", "pre_ms_d_log10_p")? {
        spec.pre_ms_d_log10_p = v;
    }
    if let Some(v) =
        parse_opt_f64(report, "star_job", "pre_ms_logt_surf_limit")?
    {
        spec.pre_ms_log_t_surf_limit = v;
    }
    if let Some(v) =
        parse_opt_f64(report, "star_job", "pre_ms_logp_surf_limit")?
    {
        spec.pre_ms_log_p_surf_limit = v;
    }
    if let Some(v) =
        parse_opt_i64(report, "star_job", "pre_ms_relax_num_steps")?
    {
        spec.pre_ms_relax_num_steps = v;
    }
    if let Some(v) = parse_opt_bool(
        report,
        "star_job",
        "pre_ms_relax_to_start_radiative_core",
    )? {
        spec.pre_ms_relax_to_start_radiative_core = v;
    }
    if let Some(v) = parse_opt_i64(report, "star_job", "initial_zfracs")? {
        let zf = i32::try_from(v).map_err(|e| {
            format!("&star_job initial_zfracs = {v} out of range ({e})")
        })?;
        if zf == 0 {
            return Err(String::from(
                "pre-MS intake refuses custom &star_job initial_zfracs = 0 \
                 (not supported by init_prems)",
            ));
        }
        spec.pre_ms_initial_zfracs = zf;
    }
    if let Some(v) =
        parse_opt_bool(report, "star_job", "dump_missing_metals_into_heaviest")?
    {
        spec.pre_ms_dump_missing_heaviest = v;
    }
    let overrides = parse_start_overrides(report)?;
    spec.net_name = if overrides.net_change {
        let raw = job_value(report, "new_net_name").ok_or_else(|| {
            "&star_job change_net/change_initial_net requires new_net_name"
                .to_owned()
        })?;
        let trimmed = raw.trim().trim_matches(['\'', '"']).trim();
        if trimmed.is_empty() || trimmed == "(unset)" {
            return Err(String::from(
                "&star_job new_net_name must not be blank",
            ));
        }
        trimmed.to_owned()
    } else {
        cfg.net_name.clone()
    };
    if let Some(v) = parse_opt_f64(report, "controls", "mixing_length_alpha")? {
        spec.mixing_length_alpha = v;
    }
    if let Some(raw) = controls_value(report, "mlt_option") {
        let t = raw.trim();
        if !t.is_empty() && t != "(unset)" {
            spec.mlt_option = parse_mlt_option(t)?;
        }
    }
    if let Some(v) = parse_opt_f64(report, "controls", "henyey_mlt_nu_param")? {
        spec.henyey_mlt_nu_param = v;
    }
    if let Some(v) = parse_opt_f64(report, "controls", "henyey_mlt_y_param")? {
        spec.henyey_mlt_y_param = v;
    }
    if let Some(v) = parse_opt_bool(report, "controls", "use_ledoux_criterion")?
    {
        spec.use_ledoux_criterion = v;
    }
    if let Some(raw) = controls_value(report, "semiconvection_option") {
        let t = raw.trim();
        if !t.is_empty() && t != "(unset)" {
            spec.semiconvection_option = parse_sc_option(t)?;
        }
    }
    if let Some(v) = parse_opt_f64(report, "controls", "alpha_semiconvection")?
    {
        spec.alpha_semiconvection = v;
    }
    if let Some(v) =
        parse_opt_bool(report, "controls", "use_simple_es_for_kap")?
    {
        spec.use_simple_es_for_kap = v;
    }
    if let Some(v) =
        parse_opt_bool(report, "controls", "alt_scale_height_flag")?
    {
        spec.alt_scale_height_flag = v;
    }
    if let Some(v) = parse_opt_f64(report, "controls", "remove_small_d_limit")?
    {
        spec.remove_small_d_limit = v;
    }
    if let Some(v) = parse_opt_bool(
        report,
        "controls",
        "do_normalize_dqs_as_part_of_set_qs",
    )? {
        spec.do_normalize_dqs_as_part_of_set_qs = v;
    }
    if let Some(v) = parse_opt_f64(
        report,
        "controls",
        "tdc_num_innermost_cells_forced_nonturbulent",
    )? {
        spec.tdc_num_innermost_cells_forced_nonturbulent = v;
    }
    if let Some(v) = parse_opt_f64(
        report,
        "controls",
        "tdc_num_outermost_cells_forced_nonturbulent",
    )? {
        spec.tdc_num_outermost_cells_forced_nonturbulent = v;
    }
    spec.kap_cfg = cfg.kap.clone();
    spec.kap_cfg.zbase = cfg.zbase;
    spec.eos_cfg = cfg.eos_config();
    spec.overrides = overrides;
    Ok(Some(PreMsStartRequest { spec }))
}

/// Validates that a case may construct a pre-main-sequence start model via
/// [`spyres_next_star::init_prems::build_pre_ms_model`], failing closed on
/// competing start switches, unsupported composition/relax flags, or rotating
/// starts.
///
/// # Errors
/// Returns a message naming the offending control or gate.
pub fn validate_pre_ms_start(
    report: &Report,
    cfg: &StarConfig,
) -> Result<PreMsSpec, String> {
    for sw in [
        "create_merger_model",
        "load_saved_model",
        "create_initial_model",
        "create_rsp_model",
        "create_rsp2_model",
    ] {
        if job_bool(report, sw) {
            return Err(format!(
                "pre-MS start does not support &star_job {sw} = .true."
            ));
        }
    }
    validate_common_start_gates("pre-MS start", report)?;
    let req = parse_pre_ms_start_request(report, cfg)?.ok_or_else(|| {
        "pre-MS start requires &star_job create_pre_main_sequence_model = \
         .true."
            .to_owned()
    })?;
    Ok(req.spec)
}

/// Extracts [`SavedModSpec`] from a case intake report when
/// `load_saved_model = .true.`. Returns `Ok(None)` when `load_saved_model` is
/// `.false.` or absent.
///
/// # Errors
/// Returns a message naming the offending `&star_job` control when
/// `load_saved_model = .true.` and `load_model_filename` is blank/missing, or
/// when any enabled `set_initial_*` / `limit_initial_dt` override has a
/// missing, unparseable, non-finite, or out-of-domain value.
pub fn parse_saved_mod(
    header: &Path,
    report: &Report,
) -> Result<Option<SavedModSpec>, String> {
    if !job_bool(report, "load_saved_model") {
        return Ok(None);
    }
    let raw_file = job_value(report, "load_model_filename")
        .ok_or_else(|| {
            "&star_job load_saved_model = .true. requires load_model_filename"
                .to_owned()
        })?
        .trim_matches('\'')
        .trim();
    if raw_file.is_empty() {
        return Err("&star_job load_model_filename must not be blank when \
             load_saved_model = .true."
            .to_owned());
    }
    let case_dir = header.parent().ok_or_else(|| {
        format!(
            "cannot determine case directory for header {}",
            header.display()
        )
    })?;
    let path = resolve_mod_file(case_dir, raw_file)
        .unwrap_or_else(|| case_dir.join(raw_file));
    let overrides = parse_start_overrides(report)?;
    let relax_to_xaccrete = parse_relax_to_xaccrete(report)?;
    let profile_relaxes = parse_initial_profile_relaxes(case_dir, report)?;
    let relax_z = parse_relax_z(report)?;
    let relax_y = parse_relax_y(report)?;
    let relax_mass = parse_relax_mass(report)?;
    let relax_mass_scale = parse_relax_mass_scale(report)?;
    let relax_surface = parse_relax_surface(report, &path)?;
    Ok(Some(SavedModSpec {
        path,
        overrides,
        relax_to_xaccrete,
        profile_relaxes,
        relax_z,
        relax_y,
        relax_mass,
        relax_mass_scale,
        relax_surface,
    }))
}

/// [`RelaxToXaccreteSpec`] when `relax_initial_to_xaccrete = .true.`.
fn parse_relax_to_xaccrete(
    report: &Report,
) -> Result<Option<RelaxToXaccreteSpec>, String> {
    if !job_bool(report, "relax_initial_to_xaccrete") {
        return Ok(None);
    }
    let num_steps =
        parse_opt_i64(report, "star_job", "num_steps_to_relax_composition")?
            .unwrap_or(100);
    let accretion =
        spyres_next_star::accretion::AccretionComposition::from_controls(
            &|n| controls_value(report, n).map(str::to_owned),
        )?;
    Ok(Some(RelaxToXaccreteSpec {
        num_steps,
        accretion,
    }))
}

fn parse_job_profile_path(
    case_dir: &Path,
    report: &Report,
    flag_name: &str,
    file_key: &str,
) -> Result<PathBuf, String> {
    let raw = job_value(report, file_key)
        .ok_or_else(|| {
            format!("&star_job {flag_name} = .true. requires {file_key}")
        })?
        .trim_matches(['\'', '"'])
        .trim();
    if raw.is_empty() {
        return Err(format!(
            "&star_job {file_key} must not be blank when {flag_name} = .true."
        ));
    }
    let candidate = PathBuf::from(raw);
    let path = if candidate.is_absolute() {
        candidate
    } else {
        case_dir.join(candidate)
    };
    if !path.is_file() {
        return Err(format!(
            "&star_job {file_key} = {raw:?} not found at {}",
            path.display()
        ));
    }
    Ok(path)
}

fn parse_opt_job_bool(
    report: &Report,
    name: &str,
    default: bool,
) -> Result<bool, String> {
    let Some(raw) = job_value(report, name) else {
        return Ok(default);
    };
    let v = raw.trim();
    if v.eq_ignore_ascii_case(".true.") || v.eq_ignore_ascii_case("true") {
        Ok(true)
    } else if v.eq_ignore_ascii_case(".false.")
        || v.eq_ignore_ascii_case("false")
    {
        Ok(false)
    } else {
        Err(format!(
            "&star_job {name} = {v:?} is not a valid logical (.true./.false.)"
        ))
    }
}

/// Parses `relax_initial_composition`, `relax_initial_angular_momentum`, and
/// `relax_initial_entropy` (`run_star_support.f90:2236-2259`).
///
/// # Errors
/// Missing/blank/absent profile filename, unparseable or non-finite values, or
/// out-of-domain bounds.
pub fn parse_initial_profile_relaxes(
    case_dir: &Path,
    report: &Report,
) -> Result<InitialProfileRelaxes, String> {
    let composition = if job_bool(report, "relax_initial_composition") {
        let path = parse_job_profile_path(
            case_dir,
            report,
            "relax_initial_composition",
            "relax_composition_filename",
        )?;
        let num_steps = parse_opt_i64(
            report,
            "star_job",
            "num_steps_to_relax_composition",
        )?
        .unwrap_or(100);
        let timescale_s = parse_opt_f64(
            report,
            "star_job",
            "timescale_for_relax_composition",
        )?
        .unwrap_or(-1.0);
        if !timescale_s.is_finite() {
            return Err(format!(
                "&star_job timescale_for_relax_composition must be finite, \
                 got {timescale_s:e}"
            ));
        }
        if timescale_s < 0.0 && num_steps <= 0 {
            return Err(format!(
                "&star_job num_steps_to_relax_composition = {num_steps} must \
                 be > 0 when timescale_for_relax_composition < 0"
            ));
        }
        Some(RelaxCompositionSpec {
            path,
            num_steps,
            timescale_s,
        })
    } else {
        None
    };

    let angular_momentum = if job_bool(report, "relax_initial_angular_momentum")
    {
        let path = parse_job_profile_path(
            case_dir,
            report,
            "relax_initial_angular_momentum",
            "relax_angular_momentum_filename",
        )?;
        let timescale_yr = parse_opt_f64(
            report,
            "star_job",
            "timescale_for_relax_angular_momentum",
        )?
        .unwrap_or(1.0e-10);
        let max_dt_yr = parse_opt_f64(
            report,
            "star_job",
            "max_dt_for_relax_angular_momentum",
        )?
        .unwrap_or(1.0e-9);
        let num_timescales = parse_opt_f64(
            report,
            "star_job",
            "num_timescales_for_relax_angular_momentum",
        )?
        .unwrap_or(1000.0);
        let max_steps = parse_opt_i64(
            report,
            "star_job",
            "max_steps_to_relax_angular_momentum",
        )?
        .unwrap_or(1000);
        let constant_omega_center = parse_opt_job_bool(
            report,
            "relax_angular_momentum_constant_omega_center",
            true,
        )?;
        if !timescale_yr.is_finite() || timescale_yr <= 0.0 {
            return Err(format!(
                "&star_job timescale_for_relax_angular_momentum must be \
                     finite and > 0, got {timescale_yr:e}"
            ));
        }
        if !max_dt_yr.is_finite() || max_dt_yr <= 0.0 {
            return Err(format!(
                "&star_job max_dt_for_relax_angular_momentum must be \
                     finite and > 0, got {max_dt_yr:e}"
            ));
        }
        if !num_timescales.is_finite() || num_timescales <= 0.0 {
            return Err(format!(
                "&star_job num_timescales_for_relax_angular_momentum must \
                     be finite and > 0, got {num_timescales:e}"
            ));
        }
        if max_steps <= 0 {
            return Err(format!(
                "&star_job max_steps_to_relax_angular_momentum = \
                     {max_steps} must be > 0"
            ));
        }
        Some(RelaxAngularMomentumSpec {
            path,
            timescale_yr,
            max_dt_yr,
            num_timescales,
            max_steps,
            constant_omega_center,
        })
    } else {
        None
    };

    let entropy = if job_bool(report, "relax_initial_entropy") {
        let path = parse_job_profile_path(
            case_dir,
            report,
            "relax_initial_entropy",
            "relax_entropy_filename",
        )?;
        let timescale_yr =
            parse_opt_f64(report, "star_job", "timescale_for_relax_entropy")?
                .unwrap_or(1.0e-9);
        let max_dt_yr =
            parse_opt_f64(report, "star_job", "max_dt_for_relax_entropy")?
                .unwrap_or(1.0e-9);
        let num_timescales = parse_opt_f64(
            report,
            "star_job",
            "num_timescales_for_relax_entropy",
        )?
        .unwrap_or(100.0);
        let max_steps =
            parse_opt_i64(report, "star_job", "max_steps_to_relax_entropy")?
                .unwrap_or(1000);
        if !timescale_yr.is_finite() || timescale_yr <= 0.0 {
            return Err(format!(
                "&star_job timescale_for_relax_entropy must be finite and > 0, \
                 got {timescale_yr:e}"
            ));
        }
        if !max_dt_yr.is_finite() || max_dt_yr <= 0.0 {
            return Err(format!(
                "&star_job max_dt_for_relax_entropy must be finite and > 0, \
                 got {max_dt_yr:e}"
            ));
        }
        if !num_timescales.is_finite() || num_timescales <= 0.0 {
            return Err(format!(
                "&star_job num_timescales_for_relax_entropy must be finite \
                 and > 0, got {num_timescales:e}"
            ));
        }
        if max_steps <= 0 {
            return Err(format!(
                "&star_job max_steps_to_relax_entropy = {max_steps} must be \
                 > 0"
            ));
        }
        Some(RelaxEntropySpec {
            path,
            timescale_yr,
            max_dt_yr,
            num_timescales,
            max_steps,
        })
    } else {
        None
    };

    Ok(InitialProfileRelaxes {
        composition,
        angular_momentum,
        entropy,
    })
}

/// A `&controls` real, as the intake report holds it.
fn controls_f64(report: &Report, name: &str) -> Result<f64, String> {
    let line = report
        .lines
        .iter()
        .find(|l| l.group == "controls" && l.name == name)
        .ok_or_else(|| format!("&controls {name} is not in the report"))?;
    let v = line.value.trim();
    v.replace(['D', 'd'], "E").parse::<f64>().map_err(|e| {
        format!("&controls {name} = {v:?} is not a valid number ({e})")
    })
}

/// `tau_factor` in a saved model's header (`write_model.f90:150-152`
/// writes it only when it is not 1), or 1.
fn mod_tau_factor(path: &Path) -> Result<f64, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("reading {}: {e}", path.display()))?;
    for line in text.lines() {
        let mut w = line.split_whitespace();
        match w.next() {
            Some("tau_factor") => {
                let v = w.next().unwrap_or("");
                return v.replace(['D', 'd'], "E").parse::<f64>().map_err(
                    |e| format!("{}: tau_factor {v:?} ({e})", path.display()),
                );
            }
            // The column names end the header.
            Some("lnd") => break,
            _ => {}
        }
    }
    Ok(1.0)
}

fn parse_relax_surface(
    report: &Report,
    path: &Path,
) -> Result<RelaxSurfaceSpec, String> {
    use spyres_next_star::irradiation::Irradiation;
    let tau_factor = if job_bool(report, "relax_initial_tau_factor") {
        let start = if job_bool(report, "set_tau_factor")
            || job_bool(report, "set_initial_tau_factor")
        {
            parse_required_f64(report, "set_to_this_tau_factor")?
        } else {
            mod_tau_factor(path)?
        };
        Some((
            start,
            parse_required_f64(report, "relax_to_this_tau_factor")?,
            parse_required_f64(report, "dlogtau_factor")?,
        ))
    } else {
        None
    };
    let irradiation = if job_bool(report, "relax_initial_irradiation") {
        let steps = parse_required_f64(report, "relax_irradiation_min_steps")?;
        if steps < 1.0 || steps.fract() != 0.0 {
            return Err(format!(
                "&star_job relax_irradiation_min_steps = {steps} must be a \
                 positive integer (relax.f90:1842 divides by it)"
            ));
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let min_steps = steps as u64;
        Some(RelaxIrradiationSpec {
            old: Irradiation {
                flux: controls_f64(report, "irradiation_flux")?,
                column_depth: controls_f64(
                    report,
                    "column_depth_for_irradiation",
                )?,
            },
            target: Irradiation {
                flux: parse_required_f64(report, "relax_to_this_irrad_flux")?,
                column_depth: parse_required_f64(report, "irrad_col_depth")?,
            },
            min_steps,
            max_yrs_dt: parse_required_f64(
                report,
                "relax_irradiation_max_yrs_dt",
            )?,
        })
    } else {
        None
    };
    let core = if job_bool(report, "relax_core")
        || job_bool(report, "relax_initial_core")
    {
        Some(spyres_next_star::relax_core::RelaxCore {
            new_core_mass: parse_required_f64(report, "new_core_mass")?,
            dlg_core_mass_per_step: parse_required_f64(
                report,
                "dlg_core_mass_per_step",
            )?,
            relax_core_years_for_dt: parse_required_f64(
                report,
                "relax_core_years_for_dt",
            )?,
            core_avg_rho: parse_required_f64(report, "core_avg_rho")?,
            core_avg_eps: parse_required_f64(report, "core_avg_eps")?,
            // MESA's default `.true.` (`controls.defaults`).
            rho_from_volume: parse_opt_bool(
                report,
                "controls",
                "set_rho_to_dm_div_dv",
            )?
            .unwrap_or(true),
        })
    } else {
        None
    };
    Ok(RelaxSurfaceSpec {
        tau_factor,
        irradiation,
        core,
    })
}

fn parse_job_optional_f64(
    report: &Report,
    name: &str,
) -> Result<Option<f64>, String> {
    let Some(raw) = job_value(report, name) else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "(unset)" || trimmed == "(default)" {
        return Ok(None);
    }
    let val = trimmed
        .replace(['D', 'd'], "E")
        .parse::<f64>()
        .map_err(|e| {
            format!("&star_job {name} = {raw:?} is not a valid number ({e})")
        })?;
    if !val.is_finite() {
        return Err(format!("&star_job {name} = {raw:?} must be finite"));
    }
    Ok(Some(val))
}

/// `relax_Z` / `relax_initial_Z` with `new_Z`, `relax_dlnZ`,
/// `relax_Z_minq`, and `relax_Z_maxq` (`run_star_support.f90:2386-2401`).
///
/// # Errors
/// Returns an error if `new_Z` is missing or outside `[0, 1]`, or if optional
/// floats cannot be parsed.
pub fn parse_relax_z(report: &Report) -> Result<Option<RelaxZSpec>, String> {
    if !(job_bool(report, "relax_initial_z") || job_bool(report, "relax_z")) {
        return Ok(None);
    }
    let new_z = parse_required_f64(report, "new_z")?;
    if !(0.0..=1.0).contains(&new_z) {
        return Err(format!(
            "relax_initial_z / relax_z requires new_z in [0, 1], got {new_z}"
        ));
    }
    Ok(Some(RelaxZSpec {
        new_z,
        dlnz: parse_opt_f64(report, "controls", "relax_dlnz")?
            .unwrap_or(2.302_585_092_994_046e-1),
        minq: parse_job_optional_f64(report, "relax_z_minq")?.unwrap_or(0.0),
        maxq: parse_job_optional_f64(report, "relax_z_maxq")?.unwrap_or(1.0),
    }))
}

/// `relax_Y` / `relax_initial_Y` with `new_Y`, `relax_dY`,
/// `relax_Y_minq`, and `relax_Y_maxq` (`run_star_support.f90:2403-2418`).
///
/// # Errors
/// Returns an error if `new_Y` is missing or outside `[0, 1]`, or if optional
/// floats cannot be parsed.
pub fn parse_relax_y(report: &Report) -> Result<Option<RelaxYSpec>, String> {
    if !(job_bool(report, "relax_initial_y") || job_bool(report, "relax_y")) {
        return Ok(None);
    }
    let new_y = parse_required_f64(report, "new_y")?;
    if !(0.0..=1.0).contains(&new_y) {
        return Err(format!(
            "relax_initial_y / relax_y requires new_y in [0, 1], got {new_y}"
        ));
    }
    Ok(Some(RelaxYSpec {
        new_y,
        dy: parse_opt_f64(report, "controls", "relax_dy")?.unwrap_or(0.005),
        minq: parse_job_optional_f64(report, "relax_y_minq")?.unwrap_or(0.0),
        maxq: parse_job_optional_f64(report, "relax_y_maxq")?.unwrap_or(1.0),
    }))
}

/// `relax_initial_mass_scale` / `relax_mass_scale` with `new_mass`,
/// `dlgm_per_step` and `change_mass_years_for_dt`
/// (`run_star_support.f90:2480-2487`); MESA's own checks of them are
/// [`spyres_next_star::relax_ops::RelaxMassScale`]'s.
fn parse_relax_mass_scale(
    report: &Report,
) -> Result<Option<RelaxMassScaleSpec>, String> {
    if !(job_bool(report, "relax_initial_mass_scale")
        || job_bool(report, "relax_mass_scale"))
    {
        return Ok(None);
    }
    Ok(Some(RelaxMassScaleSpec {
        new_mass: parse_required_f64(report, "new_mass")?,
        dlgm_per_step: parse_job_optional_f64(report, "dlgm_per_step")?
            .unwrap_or(1e-3),
        change_mass_years_for_dt: parse_job_optional_f64(
            report,
            "change_mass_years_for_dt",
        )?
        .unwrap_or(1.0),
        rho_from_volume: parse_opt_bool(
            report,
            "controls",
            "set_rho_to_dm_div_dv",
        )?
        .unwrap_or(true),
    }))
}

fn parse_relax_mass(report: &Report) -> Result<Option<RelaxMassSpec>, String> {
    let do_mass = job_bool(report, "relax_initial_mass")
        || job_bool(report, "relax_mass");
    let do_rm_h = job_bool(report, "relax_initial_mass_to_remove_h_env");
    if !do_mass && !do_rm_h {
        return Ok(None);
    }
    if do_mass && do_rm_h {
        return Err("&star_job relax_mass/relax_initial_mass and \
             relax_initial_mass_to_remove_H_env cannot both be .true."
            .to_owned());
    }
    let lg_max_abs_mdot =
        parse_job_optional_f64(report, "lg_max_abs_mdot")?.unwrap_or(-100.0);
    let accrete_same_as_surface = !report
        .lines
        .iter()
        .find(|l| l.group == "controls" && l.name == "accrete_same_as_surface")
        .is_some_and(|l| l.value.trim().eq_ignore_ascii_case(".false."));
    let rho_from_volume =
        parse_opt_bool(report, "controls", "set_rho_to_dm_div_dv")?
            .unwrap_or(true);
    if do_mass {
        let new_mass = parse_required_f64(report, "new_mass")?;
        if new_mass <= 0.0 {
            return Err(format!(
                "&star_job new_mass = {new_mass} must be positive"
            ));
        }
        Ok(Some(RelaxMassSpec {
            new_mass: Some(new_mass),
            remove_h_env_extra: None,
            lg_max_abs_mdot,
            accrete_same_as_surface,
            rho_from_volume,
        }))
    } else {
        let extra = parse_job_optional_f64(
            report,
            "extra_mass_retained_by_remove_h_env",
        )?
        .unwrap_or(5e-3);
        if extra < 0.0 {
            return Err(format!(
                "&star_job extra_mass_retained_by_remove_H_env = {extra} \
                 must be >= 0"
            ));
        }
        Ok(Some(RelaxMassSpec {
            new_mass: None,
            remove_h_env_extra: Some(extra),
            lg_max_abs_mdot,
            accrete_same_as_surface,
            rho_from_volume,
        }))
    }
}

fn validate_common_start_gates(
    mode: &str,
    report: &Report,
) -> Result<(), String> {
    if report.lines.iter().any(|l| {
        matches!(
            &l.class,
            super::Class::Refused { key, .. }
                if key == super::rotation::START_KEY
        )
    }) {
        return Err(format!(
            "{mode} refused: rotating start model [{}; not allowable]",
            super::rotation::START_KEY
        ));
    }
    if mode != "STAR_START=mod"
        && (job_bool(report, "change_initial_z")
            || job_bool(report, "change_z"))
    {
        let key = if job_bool(report, "change_initial_z") {
            "change_initial_z"
        } else {
            "change_z"
        };
        return Err(format!(
            "{mode} does not support &star_job {key} = .true."
        ));
    }
    for l in report.lines.iter().filter(|l| l.group == "star_job") {
        let allowed_mod = mode == "STAR_START=mod"
            && matches!(
                l.name.as_str(),
                "relax_mass"
                    | "relax_initial_mass"
                    | "relax_initial_mass_to_remove_h_env"
                    | "relax_mass_scale"
                    | "relax_initial_mass_scale"
                    | "relax_z"
                    | "relax_initial_z"
                    | "relax_y"
                    | "relax_initial_y"
                    | "relax_initial_tau_factor"
                    | "relax_initial_irradiation"
                    | "relax_initial_core"
                    | "relax_core"
                    | "relax_initial_to_xaccrete"
            );
        let allowed_profile = (mode == "STAR_START=mod"
            || mode == "STAR_START=zams")
            && matches!(
                l.name.as_str(),
                "relax_initial_composition"
                    | "relax_initial_angular_momentum"
                    | "relax_initial_entropy"
                    | "relax_initial_omega_div_omega_crit"
            );
        if (l.name.starts_with("relax_initial_")
            || l.name.starts_with("near_zams_relax_")
            || matches!(
                l.name.as_str(),
                "relax_core"
                    | "relax_mass"
                    | "relax_mass_scale"
                    | "relax_z"
                    | "relax_y"
            ))
            && l.value.trim().eq_ignore_ascii_case(".true.")
            && !allowed_mod
            && !allowed_profile
            && !matches!(
                l.class,
                super::Class::Inert(_) | super::Class::InertByCase(_)
            )
            // The near-ZAMS rotation start runs after the first steps, on
            // any start, where the intake honours it.
            && !(l.name.starts_with("near_zams_relax_")
                && matches!(l.class, super::Class::Honoured(_)))
        {
            return Err(format!(
                "{mode} does not support &star_job {} = .true.",
                l.name
            ));
        }
    }
    Ok(())
}

/// Validates that a case may start natively from a `.mod` file
/// (`STAR_START=mod`), failing closed by name on unsupported start switches,
/// composition/relaxation steps, missing files, or rotating starts.
///
/// # Errors
/// Returns a message naming the offending control, file, or rotation gate.
///
/// With `built`, the case's hooks build the model before it is loaded
/// ([`spyres_next_star::hooks::StarHooks::start_model`]), so the file need
/// not exist.
pub fn validate_saved_mod_start(
    report: &Report,
    spec: Option<&SavedModSpec>,
    built: bool,
) -> Result<SavedModSpec, String> {
    for sw in [
        "create_merger_model",
        "create_pre_main_sequence_model",
        "create_initial_model",
        "create_rsp_model",
        "create_rsp2_model",
    ] {
        if job_bool(report, sw) {
            return Err(format!(
                "STAR_START=mod does not support &star_job {sw} = .true."
            ));
        }
    }
    validate_common_start_gates("STAR_START=mod", report)?;
    let Some(spec) = spec else {
        return Err(
            "STAR_START=mod requires &star_job load_saved_model = .true. with \
             load_model_filename"
                .to_owned(),
        );
    };
    if !built && !spec.path.is_file() {
        return Err(format!(
            "STAR_START=mod: saved model file '{}' does not exist",
            spec.path.display()
        ));
    }
    Ok(spec.clone())
}

/// Validates that a case may start natively from MESA's default ZAMS catalog
/// (`STAR_START=zams`), failing closed by name on explicit start switches,
/// unsupported composition/relaxation steps, rotating starts, missing
/// parameters, or missing catalog files.
///
/// # Errors
/// Returns a message naming the offending control, file, or gate.
pub fn validate_zams_start(
    header: &Path,
    report: &Report,
    req: Option<&ZamsStartRequest>,
    mesa_dir: &Path,
) -> Result<ZamsStartSpec, String> {
    for sw in START_SWITCHES {
        if job_bool(report, sw) {
            return Err(format!(
                "STAR_START=zams does not support &star_job {sw} = .true."
            ));
        }
    }
    validate_common_start_gates("STAR_START=zams", report)?;
    let parsed = if req.is_none() {
        Some(parse_zams_start_request(report)?.ok_or_else(|| {
            "STAR_START=zams requires default ZAMS start (no load or \
             create switch)"
                .to_owned()
        })?)
    } else {
        None
    };
    let req = req.or(parsed.as_ref()).ok_or_else(|| {
        "STAR_START=zams requires default ZAMS start (no load or \
         create switch)"
            .to_owned()
    })?;
    let case_dir = header.parent().ok_or_else(|| {
        format!(
            "cannot determine case directory for header {}",
            header.display()
        )
    })?;
    let path = resolve_zams_file(case_dir, mesa_dir, &req.filename)?;
    let profile_relaxes = parse_initial_profile_relaxes(case_dir, report)?;
    Ok(ZamsStartSpec {
        path,
        spec: req.spec,
        profile_relaxes,
    })
}

/// Computes step-1 `dt_next` (`s`) after loading a `.mod`, matching MESA's
/// `model_builder` tail (`star/private/init.f90:1052-1053`,
/// `max_years_for_timestep` and `max_timestep`).
#[must_use]
pub fn initial_dt_for_mod(
    loaded: &LoadedModel,
    limits: &MesaLimitControls,
) -> f64 {
    let mut dt = loaded.dt_next.unwrap_or(loaded.state.dt);
    if limits.max_years_for_timestep > 0.0 {
        dt = dt.min(YEAR * limits.max_years_for_timestep);
    }
    if limits.max_timestep > 0.0 {
        dt = dt.min(limits.max_timestep);
    }
    dt
}

/// `&star_job` switches that build or load the start model, in the order
/// MESA tests them (`star/job/run_star_support.f90`).
const START_SWITCHES: &[&str] = &[
    "create_merger_model",
    "load_saved_model",
    "create_pre_main_sequence_model",
    "create_initial_model",
    "create_rsp_model",
    "create_rsp2_model",
];

/// What a capture is, for a case and part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureStart {
    /// Of this case and part, beginning at the part's first model.
    Start {
        /// The capture's first model.
        first_model: u64,
    },
    /// Of this case and part, beginning after the part's first model
    /// (`part_first_model`), or where the part's first model cannot be
    /// told (`None`).
    Late {
        /// The capture's first model.
        first_model: u64,
        /// The part's first model.
        part_first_model: Option<u64>,
    },
    /// Of another case or part.
    WrongCase {
        /// The manifest's suite, case and part inlist.
        found: String,
    },
    /// The manifest does not say what the capture is.
    Incomplete(String),
}

impl fmt::Display for CaptureStart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Start { first_model } => write!(
                f,
                "begins at model {first_model}, the part's first model"
            ),
            Self::Late {
                first_model,
                part_first_model: Some(p),
            } => write!(
                f,
                "begins at model {first_model}, later than the part's first \
                 model {p}"
            ),
            Self::Late { first_model, .. } => write!(
                f,
                "begins at model {first_model}; the part's first model is not \
                 known (the manifest has no [case] part_first_model and the \
                 case's start model cannot be read)"
            ),
            Self::WrongCase { found } => write!(f, "is of {found}"),
            Self::Incomplete(why) => write!(f, "manifest incomplete: {why}"),
        }
    }
}

/// The value of `key` in `[section]` of a capture manifest (TOML, read
/// line by line: a quoted string, or a bare number or word).
fn manifest_value(text: &str, section: &str, key: &str) -> Option<String> {
    let mut current = "";
    for line in text.lines() {
        let l = line.trim();
        if let Some(s) = l.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            current = s.trim();
            continue;
        }
        if current != section {
            continue;
        }
        let Some((k, v)) = l.split_once('=') else {
            continue;
        };
        if k.trim() == key {
            let v = v.trim();
            return Some(match v.strip_prefix('"') {
                Some(q) => q.split('"').next().unwrap_or("").to_owned(),
                None => v.split_whitespace().next().unwrap_or("").to_owned(),
            });
        }
    }
    None
}

/// What the capture whose `manifest.toml` text is `manifest` is, for case
/// `case` of `suite` and the part whose header inlist is named `part`.
///
/// The capture's case is `[case] suite`, `case` and the first word of
/// `part_inlist`; its first model is `[request] first_model`. The part's
/// first model is `[case] part_first_model` when the manifest records it,
/// else `part_first_model` (from the case's start model,
/// [`part_first_model`]).
#[must_use]
pub fn capture_start(
    manifest: &str,
    suite: &str,
    case: &str,
    part: &str,
    part_first_model: Option<u64>,
) -> CaptureStart {
    let field = |s: &str, k: &str| manifest_value(manifest, s, k);
    let (Some(m_suite), Some(m_case), Some(m_part)) = (
        field("case", "suite"),
        field("case", "case"),
        field("case", "part_inlist"),
    ) else {
        return CaptureStart::Incomplete(
            "[case] needs suite, case and part_inlist".to_owned(),
        );
    };
    let m_part = m_part.split_whitespace().next().unwrap_or("");
    if (m_suite.as_str(), m_case.as_str(), m_part) != (suite, case, part) {
        return CaptureStart::WrongCase {
            found: format!("{m_suite}/{m_case} part {m_part}"),
        };
    }
    let Some(first_model) =
        field("request", "first_model").and_then(|v| v.parse::<u64>().ok())
    else {
        return CaptureStart::Incomplete(
            "[request] needs first_model".to_owned(),
        );
    };
    let part_first = field("case", "part_first_model")
        .and_then(|v| v.parse::<u64>().ok())
        .or(part_first_model);
    match part_first {
        Some(p) if first_model == p => CaptureStart::Start { first_model },
        Some(p) if first_model < p => CaptureStart::Incomplete(format!(
            "the capture begins at model {first_model}, before the part's \
             first model {p}"
        )),
        p => CaptureStart::Late {
            first_model,
            part_first_model: p,
        },
    }
}

/// The value of `&star_job` member `name` in the intake's account.
fn job_value<'a>(report: &'a Report, name: &str) -> Option<&'a str> {
    report
        .lines
        .iter()
        .find(|l| l.group == "star_job" && l.name == name)
        .map(|l| l.value.as_str())
}

/// The value of `&controls` member `name` in the intake's account.
fn controls_value<'a>(report: &'a Report, name: &str) -> Option<&'a str> {
    report
        .lines
        .iter()
        .find(|l| l.group == "controls" && l.name == name)
        .map(|l| l.value.as_str())
}

/// How an RSP run obtains its initial model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RspStartMode {
    /// Build a fresh hydrostatic envelope from `RSP_*` parameters.
    Create,
    /// Load an existing RSP `.mod` file (`file_type` bit `15`).
    Load(PathBuf),
}

/// Provenance of one parsed `RSP` parameter field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RspValueSource {
    /// Set explicitly in the case's inlists.
    Inlist,
    /// Inherited from MESA `26.4.1` `.defaults` (`RspParams::mesa_defaults`).
    #[default]
    MesaDefault,
}

/// Per-field provenance for [`spyres_next_rsp::params::TurbParams`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(missing_docs)]
pub struct RspTurbSources {
    pub alfa: RspValueSource,
    pub alfac: RspValueSource,
    pub alfas: RspValueSource,
    pub alfad: RspValueSource,
    pub alfap: RspValueSource,
    pub alfat: RspValueSource,
    pub alfam: RspValueSource,
    pub gammar: RspValueSource,
    pub cq: RspValueSource,
    pub zsh: RspValueSource,
    pub efl0: RspValueSource,
    pub theta: RspValueSource,
    pub thetat: RspValueSource,
    pub thetae: RspValueSource,
    pub thetaq: RspValueSource,
    pub thetau: RspValueSource,
    pub wtr: RspValueSource,
    pub wtc: RspValueSource,
    pub wtt: RspValueSource,
    pub gam: RspValueSource,
    pub nz_div_ibotom: RspValueSource,
    pub min_tau_for_turbulent_flux: RspValueSource,
}

/// Per-field provenance for [`RspParams`] (plus the resolved network name).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(missing_docs)]
pub struct RspParamSources {
    pub net_name: RspValueSource,
    pub mass: RspValueSource,
    pub teff: RspValueSource,
    pub lum: RspValueSource,
    pub x: RspValueSource,
    pub z: RspValueSource,
    pub zbase: RspValueSource,
    pub initial_zfracs: RspValueSource,
    pub initial_he3: RspValueSource,
    pub initial_dump_missing_heaviest: RspValueSource,
    pub nz: RspValueSource,
    pub nz_outer: RspValueSource,
    pub t_anchor: RspValueSource,
    pub t_inner: RspValueSource,
    pub dq_1_factor: RspValueSource,
    pub max_outer_dm_tries: RspValueSource,
    pub max_inner_scale_tries: RspValueSource,
    pub t_anchor_tolerance: RspValueSource,
    pub t_inner_tolerance: RspValueSource,
    pub relax_initial_model: RspValueSource,
    pub relax_alfap_before_alfat: RspValueSource,
    pub relax_max_tries: RspValueSource,
    pub relax_dm_tolerance: RspValueSource,
    pub relax_adjust_inner_mass_distribution: RspValueSource,
    pub kick_vsurf_km_per_sec: RspValueSource,
    pub fraction_1st_overtone: RspValueSource,
    pub fraction_2nd_overtone: RspValueSource,
    pub avel: RspValueSource,
    pub arnd: RspValueSource,
    pub nmodes: RspValueSource,
    pub mode_for_setting_periodlin: RspValueSource,
    pub default_periodlin: RspValueSource,
    pub target_steps_per_cycle: RspValueSource,
    pub grekm_avg_abs_frac_new: RspValueSource,
    pub initial_dt_factor: RspValueSource,
    pub v_div_cs_threshold_for_dt_limit: RspValueSource,
    pub max_dt_times_min_dr_div_cs: RspValueSource,
    pub max_dt_times_min_rad_diff_time: RspValueSource,
    pub max_dt: RspValueSource,
    pub max_timestep_factor: RspValueSource,
    pub use_prad_for_psurf: RspValueSource,
    pub use_atm_grey_with_kap_for_psurf: RspValueSource,
    pub tau_surf_for_atm_grey_with_kap: RspValueSource,
    pub fixed_psurf: RspValueSource,
    pub psurf: RspValueSource,
    pub set_psurf_to_multiple_of_initial_p1: RspValueSource,
    pub surface_tau: RspValueSource,
    pub tol_max_corr: RspValueSource,
    pub max_iters_per_try: RspValueSource,
    pub max_retries_per_step: RspValueSource,
    pub do_check_omega: RspValueSource,
    pub min_deltar_for_periods: RspValueSource,
    pub max_num_periods: RspValueSource,
    pub kap_density_factor: RspValueSource,
    pub opacity_factor: RspValueSource,
    pub min_logt_for_opacity_factor_off: RspValueSource,
    pub min_logt_for_opacity_factor_on: RspValueSource,
    pub max_logt_for_opacity_factor_on: RspValueSource,
    pub max_logt_for_opacity_factor_off: RspValueSource,
    pub kap_option: RspValueSource,
    pub kap_co_option: RspValueSource,
    pub kap_low_t_option: RspValueSource,
    pub turb: RspTurbSources,
}

/// Compile-time exhaustive correspondence guard ensuring every field of
/// [`RspParams`] and [`spyres_next_rsp::params::TurbParams`] has a matching
/// provenance entry in [`RspParamSources`].
pub fn assert_rsp_param_sources_exhaustive(
    params: &RspParams,
    sources: &RspParamSources,
) {
    let RspParams {
        mass: _,
        teff: _,
        lum: _,
        x: _,
        z: _,
        zbase: _,
        initial_zfracs: _,
        initial_he3: _,
        initial_dump_missing_heaviest: _,
        nz: _,
        nz_outer: _,
        t_anchor: _,
        t_inner: _,
        dq_1_factor: _,
        max_outer_dm_tries: _,
        max_inner_scale_tries: _,
        t_anchor_tolerance: _,
        t_inner_tolerance: _,
        relax_initial_model: _,
        relax_alfap_before_alfat: _,
        relax_max_tries: _,
        relax_dm_tolerance: _,
        relax_adjust_inner_mass_distribution: _,
        kick_vsurf_km_per_sec: _,
        fraction_1st_overtone: _,
        fraction_2nd_overtone: _,
        avel: _,
        arnd: _,
        nmodes: _,
        mode_for_setting_periodlin: _,
        default_periodlin: _,
        target_steps_per_cycle: _,
        grekm_avg_abs_frac_new: _,
        initial_dt_factor: _,
        v_div_cs_threshold_for_dt_limit: _,
        max_dt_times_min_dr_div_cs: _,
        max_dt_times_min_rad_diff_time: _,
        max_dt: _,
        max_timestep_factor: _,
        use_prad_for_psurf: _,
        use_atm_grey_with_kap_for_psurf: _,
        tau_surf_for_atm_grey_with_kap: _,
        fixed_psurf: _,
        psurf: _,
        set_psurf_to_multiple_of_initial_p1: _,
        surface_tau: _,
        tol_max_corr: _,
        max_iters_per_try: _,
        max_retries_per_step: _,
        do_check_omega: _,
        min_deltar_for_periods: _,
        max_num_periods: _,
        kap_density_factor: _,
        opacity_factor: _,
        min_logt_for_opacity_factor_off: _,
        min_logt_for_opacity_factor_on: _,
        max_logt_for_opacity_factor_on: _,
        max_logt_for_opacity_factor_off: _,
        kap_option: _,
        kap_co_option: _,
        kap_low_t_option: _,
        turb,
    } = params;
    let spyres_next_rsp::params::TurbParams {
        alfa: _,
        alfac: _,
        alfas: _,
        alfad: _,
        alfap: _,
        alfat: _,
        alfam: _,
        gammar: _,
        cq: _,
        zsh: _,
        efl0: _,
        theta: _,
        thetat: _,
        thetae: _,
        thetaq: _,
        thetau: _,
        wtr: _,
        wtc: _,
        wtt: _,
        gam: _,
        nz_div_ibotom: _,
        min_tau_for_turbulent_flux: _,
    } = turb;
    let RspParamSources {
        net_name: _,
        mass: _,
        teff: _,
        lum: _,
        x: _,
        z: _,
        zbase: _,
        initial_zfracs: _,
        initial_he3: _,
        initial_dump_missing_heaviest: _,
        nz: _,
        nz_outer: _,
        t_anchor: _,
        t_inner: _,
        dq_1_factor: _,
        max_outer_dm_tries: _,
        max_inner_scale_tries: _,
        t_anchor_tolerance: _,
        t_inner_tolerance: _,
        relax_initial_model: _,
        relax_alfap_before_alfat: _,
        relax_max_tries: _,
        relax_dm_tolerance: _,
        relax_adjust_inner_mass_distribution: _,
        kick_vsurf_km_per_sec: _,
        fraction_1st_overtone: _,
        fraction_2nd_overtone: _,
        avel: _,
        arnd: _,
        nmodes: _,
        mode_for_setting_periodlin: _,
        default_periodlin: _,
        target_steps_per_cycle: _,
        grekm_avg_abs_frac_new: _,
        initial_dt_factor: _,
        v_div_cs_threshold_for_dt_limit: _,
        max_dt_times_min_dr_div_cs: _,
        max_dt_times_min_rad_diff_time: _,
        max_dt: _,
        max_timestep_factor: _,
        use_prad_for_psurf: _,
        use_atm_grey_with_kap_for_psurf: _,
        tau_surf_for_atm_grey_with_kap: _,
        fixed_psurf: _,
        psurf: _,
        set_psurf_to_multiple_of_initial_p1: _,
        surface_tau: _,
        tol_max_corr: _,
        max_iters_per_try: _,
        max_retries_per_step: _,
        do_check_omega: _,
        min_deltar_for_periods: _,
        max_num_periods: _,
        kap_density_factor: _,
        opacity_factor: _,
        min_logt_for_opacity_factor_off: _,
        min_logt_for_opacity_factor_on: _,
        max_logt_for_opacity_factor_on: _,
        max_logt_for_opacity_factor_off: _,
        kap_option: _,
        kap_co_option: _,
        kap_low_t_option: _,
        turb: ts,
    } = sources;
    let RspTurbSources {
        alfa: _,
        alfac: _,
        alfas: _,
        alfad: _,
        alfap: _,
        alfat: _,
        alfam: _,
        gammar: _,
        cq: _,
        zsh: _,
        efl0: _,
        theta: _,
        thetat: _,
        thetae: _,
        thetaq: _,
        thetau: _,
        wtr: _,
        wtc: _,
        wtt: _,
        gam: _,
        nz_div_ibotom: _,
        min_tau_for_turbulent_flux: _,
    } = ts;
}

/// Parsed RSP start request (`create_rsp_model = .true.` or
/// `load_saved_model = .true.` pointing at an RSP `.mod`) mapped into
/// [`RspParams`] (`#2407`).
#[derive(Debug, Clone, PartialEq)]
pub struct RspSpec {
    /// Whether to build a fresh envelope or load an RSP `.mod`.
    pub start_mode: RspStartMode,
    /// Network name for `Create` (`new_net_name` or MESA's
    /// `'o18_and_ne22.net'` default from `star/private/rsp.f90:85`).
    pub net_name: String,
    /// Complete parameter set for `spyres_next_rsp`.
    pub params: RspParams,
    /// Per-field provenance (`Inlist` vs `MesaDefault`).
    pub sources: RspParamSources,
    /// `&eos use_PC` (default `.false.`).
    pub use_pc: bool,
    /// `&eos use_Skye` (default `.true.`).
    pub use_skye: bool,
    /// Optional initial age override in years (`set_initial_age`).
    pub reset_age_yr: Option<f64>,
    /// Optional initial model number override (`set_initial_model_number`).
    pub reset_model_number: Option<u64>,
    /// Optional cumulative energy error override
    /// (`set_initial_cumulative_energy_error`).
    pub reset_cum_e_err: Option<f64>,
    /// Step cap from `&controls max_model_number` (`0` = unlimited).
    pub max_model_number: u64,
    /// Cadence for `LOGS/history.data` rows (at least `1`).
    pub history_interval: usize,
    /// Whether `&star_job save_model_when_terminate = .true.`.
    pub save_model_when_terminate: bool,
    /// Target filename from `&star_job save_model_filename`.
    pub save_model_filename: Option<String>,
    /// Optional cycle-count stop from declared `&controls x_integer_ctrl(1)`.
    pub stop_periods: Option<usize>,
    /// Optional expected period in days from declared `&controls x_ctrl(1)`.
    pub target_period_days: Option<f64>,
}

/// Parses an RSP start request (`create_rsp_model = .true.` or
/// `load_saved_model = .true.` on an RSP `.mod` file) from `report` (`#2407`).
/// Returns `Ok(None)` when neither applies.
///
/// # Errors
/// Returns an error if mutually exclusive start switches are set, required
/// `create_RSP_model` settings are missing or invalid, an unsupported
/// start-only relax/composition/rotation gate is enabled, or any `RSP_*` /
/// `&kap` / `initial_zfracs` / reset override cannot be parsed.
#[allow(clippy::too_many_lines)]
pub fn parse_rsp_start(
    report: &Report,
    inlist_dir: Option<&Path>,
) -> Result<Option<RspSpec>, String> {
    let start_mode = if job_bool(report, "create_rsp_model") {
        for sw in [
            "create_merger_model",
            "create_pre_main_sequence_model",
            "create_initial_model",
            "load_saved_model",
            "create_rsp2_model",
        ] {
            if job_bool(report, sw) {
                return Err(format!(
                    "&star_job create_rsp_model and {sw} cannot both be .true."
                ));
            }
        }
        RspStartMode::Create
    } else if job_bool(report, "load_saved_model") {
        let Some(raw_file) = job_value(report, "load_model_filename") else {
            return Ok(None);
        };
        let trimmed = unquote(raw_file);
        if trimmed.is_empty() {
            return Ok(None);
        }
        let path = inlist_dir.map_or_else(
            || PathBuf::from(trimmed),
            |dir| {
                resolve_mod_file(dir, trimmed)
                    .unwrap_or_else(|| dir.join(trimmed))
            },
        );
        if !spyres_next_rsp::mod_io::is_rsp_mod_file(&path) {
            return Ok(None);
        }
        for sw in [
            "create_merger_model",
            "create_pre_main_sequence_model",
            "create_initial_model",
            "create_rsp2_model",
        ] {
            if job_bool(report, sw) {
                return Err(format!(
                    "&star_job load_saved_model (RSP) and {sw} cannot both be \
                     .true."
                ));
            }
        }
        RspStartMode::Load(path)
    } else {
        return Ok(None);
    };
    validate_common_start_gates("RSP start", report)?;

    let mut params = RspParams::mesa_defaults();
    let mut sources = RspParamSources::default();
    let get_f64 = |name: &str| parse_opt_f64(report, "controls", name);
    let get_i64 = |name: &str| parse_opt_i64(report, "controls", name);
    let get_bool = |name: &str| parse_opt_bool(report, "controls", name);
    let src = |group: &str, name: &str| report_source(report, group, name);
    let ctrl_src = |name: &str| src("controls", name);

    let (net_name, net_source) = if job_bool(report, "change_net")
        || job_bool(report, "change_initial_net")
    {
        match job_value(report, "new_net_name")
            .map(unquote)
            .filter(|s| !s.is_empty())
        {
            Some(n) => (n.to_owned(), RspValueSource::Inlist),
            None => {
                return Err(
                    "&star_job change_net/change_initial_net requires \
                     new_net_name"
                        .to_owned(),
                );
            }
        }
    } else {
        // Default network for `create_RSP_model` (`star/private/rsp.f90:85`).
        ("o18_and_ne22.net".to_owned(), RspValueSource::MesaDefault)
    };
    sources.net_name = net_source;

    if let Some(v) = get_f64("rsp_mass")? {
        params.mass = v;
        sources.mass = ctrl_src("rsp_mass");
    }
    if let Some(v) = get_f64("rsp_teff")? {
        params.teff = v;
        sources.teff = ctrl_src("rsp_teff");
    }
    if let Some(v) = get_f64("rsp_l")? {
        params.lum = v;
        sources.lum = ctrl_src("rsp_l");
    }
    if let Some(v) = get_f64("rsp_x")? {
        params.x = v;
        sources.x = ctrl_src("rsp_x");
    }
    if let Some(v) = get_f64("rsp_z")? {
        params.z = v;
        sources.z = ctrl_src("rsp_z");
    }
    if let Some(v) = parse_opt_f64(report, "kap", "zbase")? {
        params.zbase = v;
        sources.zbase = src("kap", "zbase");
    }
    if let Some(v) = parse_opt_i64(report, "star_job", "initial_zfracs")? {
        params.initial_zfracs = usize::try_from(v).map_err(|_| {
            format!("&star_job initial_zfracs = {v} must be positive")
        })?;
        sources.initial_zfracs = src("star_job", "initial_zfracs");
    }
    if src("star_job", "initial_he3") == RspValueSource::Inlist {
        if let Some(v) = parse_opt_f64(report, "star_job", "initial_he3")? {
            params.initial_he3 = v;
            sources.initial_he3 = RspValueSource::Inlist;
        }
    } else if let Some(v) = get_f64("initial_he3")? {
        params.initial_he3 = v;
        sources.initial_he3 = ctrl_src("initial_he3");
    }
    if let Some(v) = get_bool("initial_dump_missing_heaviest")? {
        params.initial_dump_missing_heaviest = v;
        sources.initial_dump_missing_heaviest =
            ctrl_src("initial_dump_missing_heaviest");
    }
    if let Some(raw) = report_value(report, "kap", "kap_file_prefix") {
        let s = unquote(raw);
        params.kap_option = spyres_next_micro::KapOption::from_prefix(s)
            .map_err(|e| format!("&kap kap_file_prefix = {s:?}: {e}"))?;
        sources.kap_option = src("kap", "kap_file_prefix");
    }
    if let Some(raw) = report_value(report, "kap", "kap_co_prefix") {
        let s = unquote(raw);
        params.kap_co_option =
            spyres_next_micro::KapCoOption::from_prefix(s)
                .map_err(|e| format!("&kap kap_co_prefix = {s:?}: {e}"))?;
        sources.kap_co_option = src("kap", "kap_co_prefix");
    }
    if let Some(raw) = report_value(report, "kap", "kap_lowt_prefix") {
        let s = unquote(raw);
        params.kap_low_t_option =
            spyres_next_micro::KapLowTOption::from_prefix(s)
                .map_err(|e| format!("&kap kap_lowT_prefix = {s:?}: {e}"))?;
        sources.kap_low_t_option = src("kap", "kap_lowt_prefix");
    }

    if let Some(v) = get_i64("rsp_nz")? {
        params.nz = usize::try_from(v)
            .map_err(|_| format!("&controls RSP_nz = {v} must be positive"))?;
        sources.nz = ctrl_src("rsp_nz");
    }
    if let Some(v) = get_i64("rsp_nz_outer")? {
        params.nz_outer = usize::try_from(v).map_err(|_| {
            format!("&controls RSP_nz_outer = {v} must be positive")
        })?;
        sources.nz_outer = ctrl_src("rsp_nz_outer");
    }
    if let Some(v) = get_f64("rsp_t_anchor")? {
        params.t_anchor = v;
        sources.t_anchor = ctrl_src("rsp_t_anchor");
    }
    if let Some(v) = get_f64("rsp_t_inner")? {
        params.t_inner = v;
        sources.t_inner = ctrl_src("rsp_t_inner");
    }
    if let Some(v) = get_f64("rsp_dq_1_factor")? {
        params.dq_1_factor = v;
        sources.dq_1_factor = ctrl_src("rsp_dq_1_factor");
    }
    if let Some(v) = get_i64("rsp_max_outer_dm_tries")? {
        params.max_outer_dm_tries = usize::try_from(v).unwrap_or(100);
        sources.max_outer_dm_tries = ctrl_src("rsp_max_outer_dm_tries");
    }
    if let Some(v) = get_i64("rsp_max_inner_scale_tries")? {
        params.max_inner_scale_tries = usize::try_from(v).unwrap_or(100);
        sources.max_inner_scale_tries = ctrl_src("rsp_max_inner_scale_tries");
    }
    if let Some(v) = get_f64("rsp_t_anchor_tolerance")? {
        params.t_anchor_tolerance = v;
        sources.t_anchor_tolerance = ctrl_src("rsp_t_anchor_tolerance");
    }
    if let Some(v) = get_f64("rsp_t_inner_tolerance")? {
        params.t_inner_tolerance = v;
        sources.t_inner_tolerance = ctrl_src("rsp_t_inner_tolerance");
    }
    if let Some(v) = get_bool("rsp_relax_initial_model")? {
        params.relax_initial_model = v;
        sources.relax_initial_model = ctrl_src("rsp_relax_initial_model");
    }
    if let Some(v) = get_bool("rsp_relax_alfap_before_alfat")? {
        params.relax_alfap_before_alfat = v;
        sources.relax_alfap_before_alfat =
            ctrl_src("rsp_relax_alfap_before_alfat");
    }
    if let Some(v) = get_i64("rsp_relax_max_tries")? {
        params.relax_max_tries = usize::try_from(v).unwrap_or(1000);
        sources.relax_max_tries = ctrl_src("rsp_relax_max_tries");
    }
    if let Some(v) = get_f64("rsp_relax_dm_tolerance")? {
        params.relax_dm_tolerance = v;
        sources.relax_dm_tolerance = ctrl_src("rsp_relax_dm_tolerance");
    }
    if let Some(v) = get_bool("rsp_relax_adjust_inner_mass_distribution")? {
        params.relax_adjust_inner_mass_distribution = v;
        sources.relax_adjust_inner_mass_distribution =
            ctrl_src("rsp_relax_adjust_inner_mass_distribution");
    }

    if let Some(v) = get_f64("rsp_alfa")? {
        params.turb.alfa = v;
        sources.turb.alfa = ctrl_src("rsp_alfa");
    }
    if let Some(v) = get_f64("rsp_alfac")? {
        params.turb.alfac = v;
        sources.turb.alfac = ctrl_src("rsp_alfac");
    }
    if let Some(v) = get_f64("rsp_alfas")? {
        params.turb.alfas = v;
        sources.turb.alfas = ctrl_src("rsp_alfas");
    }
    if let Some(v) = get_f64("rsp_alfad")? {
        params.turb.alfad = v;
        sources.turb.alfad = ctrl_src("rsp_alfad");
    }
    if let Some(v) = get_f64("rsp_alfap")? {
        params.turb.alfap = v;
        sources.turb.alfap = ctrl_src("rsp_alfap");
    }
    if let Some(v) = get_f64("rsp_alfat")? {
        params.turb.alfat = v;
        sources.turb.alfat = ctrl_src("rsp_alfat");
    }
    if let Some(v) = get_f64("rsp_alfam")? {
        params.turb.alfam = v;
        sources.turb.alfam = ctrl_src("rsp_alfam");
    }
    if let Some(v) = get_f64("rsp_gammar")? {
        params.turb.gammar = v;
        sources.turb.gammar = ctrl_src("rsp_gammar");
    }
    if let Some(v) = get_f64("rsp_cq")? {
        params.turb.cq = v;
        sources.turb.cq = ctrl_src("rsp_cq");
    }
    if let Some(v) = get_f64("rsp_zsh")? {
        params.turb.zsh = v;
        sources.turb.zsh = ctrl_src("rsp_zsh");
    }
    if let Some(v) = get_f64("rsp_efl0")? {
        params.turb.efl0 = v;
        sources.turb.efl0 = ctrl_src("rsp_efl0");
    }
    if let Some(v) = get_f64("rsp_theta")? {
        params.turb.theta = v;
        sources.turb.theta = ctrl_src("rsp_theta");
    }
    if let Some(v) = get_f64("rsp_thetat")? {
        params.turb.thetat = v;
        sources.turb.thetat = ctrl_src("rsp_thetat");
    }
    if let Some(v) = get_f64("rsp_thetae")? {
        params.turb.thetae = v;
        sources.turb.thetae = ctrl_src("rsp_thetae");
    }
    if let Some(v) = get_f64("rsp_thetaq")? {
        params.turb.thetaq = v;
        sources.turb.thetaq = ctrl_src("rsp_thetaq");
    }
    if let Some(v) = get_f64("rsp_thetau")? {
        params.turb.thetau = v;
        sources.turb.thetau = ctrl_src("rsp_thetau");
    }
    if let Some(v) = get_f64("rsp_wtr")? {
        params.turb.wtr = v;
        sources.turb.wtr = ctrl_src("rsp_wtr");
    }
    if let Some(v) = get_f64("rsp_wtc")? {
        params.turb.wtc = v;
        sources.turb.wtc = ctrl_src("rsp_wtc");
    }
    if let Some(v) = get_f64("rsp_wtt")? {
        params.turb.wtt = v;
        sources.turb.wtt = ctrl_src("rsp_wtt");
    }
    if let Some(v) = get_f64("rsp_gam")? {
        params.turb.gam = v;
        sources.turb.gam = ctrl_src("rsp_gam");
    }
    if let Some(v) = get_f64("rsp_nz_div_ibotom")? {
        params.turb.nz_div_ibotom = v;
        sources.turb.nz_div_ibotom = ctrl_src("rsp_nz_div_ibotom");
    }
    if let Some(v) = get_f64("rsp_min_tau_for_turbulent_flux")? {
        params.turb.min_tau_for_turbulent_flux = v;
        sources.turb.min_tau_for_turbulent_flux =
            ctrl_src("rsp_min_tau_for_turbulent_flux");
    }

    if let Some(v) = get_f64("rsp_kick_vsurf_km_per_sec")? {
        params.kick_vsurf_km_per_sec = v;
        sources.kick_vsurf_km_per_sec = ctrl_src("rsp_kick_vsurf_km_per_sec");
    }
    if let Some(v) = get_f64("rsp_fraction_1st_overtone")? {
        params.fraction_1st_overtone = v;
        sources.fraction_1st_overtone = ctrl_src("rsp_fraction_1st_overtone");
    }
    if let Some(v) = get_f64("rsp_fraction_2nd_overtone")? {
        params.fraction_2nd_overtone = v;
        sources.fraction_2nd_overtone = ctrl_src("rsp_fraction_2nd_overtone");
    }
    if let Some(v) = get_f64("rsp_avel")? {
        if v != 0.0 {
            return Err(format!(
                "rsp_avel = {v} is not yet wired in spyres-next-rsp (only default 0.0 supported)"
            ));
        }
        params.avel = v;
        sources.avel = ctrl_src("rsp_avel");
    }
    if let Some(v) = get_f64("rsp_arnd")? {
        if v != 0.0 {
            return Err(format!(
                "rsp_arnd = {v} is not yet wired in spyres-next-rsp (only default 0.0 supported)"
            ));
        }
        params.arnd = v;
        sources.arnd = ctrl_src("rsp_arnd");
    }
    if let Some(v) = get_i64("rsp_nmodes")? {
        params.nmodes = usize::try_from(v).unwrap_or(3);
        sources.nmodes = ctrl_src("rsp_nmodes");
    }
    if let Some(v) = get_i64("rsp_mode_for_setting_periodlin")? {
        params.mode_for_setting_periodlin = usize::try_from(v).unwrap_or(1);
        sources.mode_for_setting_periodlin =
            ctrl_src("rsp_mode_for_setting_periodlin");
    }
    if let Some(v) = get_f64("rsp_default_periodlin")? {
        if v != 34_560.0 {
            return Err(format!(
                "rsp_default_periodlin = {v} is not yet wired in spyres-next-rsp (only default 34560.0 supported)"
            ));
        }
        params.default_periodlin = v;
        sources.default_periodlin = ctrl_src("rsp_default_periodlin");
    }
    if let Some(v) = get_i64("rsp_target_steps_per_cycle")? {
        params.target_steps_per_cycle = usize::try_from(v).unwrap_or(600);
        sources.target_steps_per_cycle = ctrl_src("rsp_target_steps_per_cycle");
    }
    if let Some(v) = get_f64("rsp_initial_dt_factor")? {
        params.initial_dt_factor = v;
        sources.initial_dt_factor = ctrl_src("rsp_initial_dt_factor");
    }
    if let Some(v) = get_f64("rsp_v_div_cs_threshold_for_dt_limit")? {
        params.v_div_cs_threshold_for_dt_limit = v;
        sources.v_div_cs_threshold_for_dt_limit =
            ctrl_src("rsp_v_div_cs_threshold_for_dt_limit");
    }
    if let Some(v) = get_f64("rsp_max_dt_times_min_dr_div_cs")? {
        params.max_dt_times_min_dr_div_cs = v;
        sources.max_dt_times_min_dr_div_cs =
            ctrl_src("rsp_max_dt_times_min_dr_div_cs");
    }
    if let Some(v) = get_f64("rsp_max_dt_times_min_rad_diff_time")? {
        if v.is_nan() || v > 0.0 {
            return Err(format!(
                "rsp_max_dt_times_min_rad_diff_time = {v} is not yet wired in spyres-next-rsp (only disabled <= 0.0 supported)"
            ));
        }
        params.max_dt_times_min_rad_diff_time = v;
        sources.max_dt_times_min_rad_diff_time =
            ctrl_src("rsp_max_dt_times_min_rad_diff_time");
    }
    if let Some(v) = get_f64("rsp_max_dt")? {
        params.max_dt = v;
        sources.max_dt = ctrl_src("rsp_max_dt");
    }
    if let Some(v) = get_f64("max_timestep_factor")? {
        params.max_timestep_factor = v;
        sources.max_timestep_factor = ctrl_src("max_timestep_factor");
    }
    if let Some(v) = get_bool("rsp_use_prad_for_psurf")? {
        params.use_prad_for_psurf = v;
        sources.use_prad_for_psurf = ctrl_src("rsp_use_prad_for_psurf");
    }
    if let Some(v) = get_bool("rsp_use_atm_grey_with_kap_for_psurf")? {
        params.use_atm_grey_with_kap_for_psurf = v;
        sources.use_atm_grey_with_kap_for_psurf =
            ctrl_src("rsp_use_atm_grey_with_kap_for_psurf");
    }
    if let Some(v) = get_f64("rsp_tau_surf_for_atm_grey_with_kap")? {
        params.tau_surf_for_atm_grey_with_kap = v;
        sources.tau_surf_for_atm_grey_with_kap =
            ctrl_src("rsp_tau_surf_for_atm_grey_with_kap");
    }
    if let Some(v) = get_bool("rsp_fixed_psurf")? {
        params.fixed_psurf = v;
        sources.fixed_psurf = ctrl_src("rsp_fixed_psurf");
    }
    if let Some(v) = get_f64("rsp_psurf")? {
        params.psurf = v;
        sources.psurf = ctrl_src("rsp_psurf");
    }
    if let Some(v) = get_f64("rsp_set_psurf_to_multiple_of_initial_p1")? {
        params.set_psurf_to_multiple_of_initial_p1 = v;
        sources.set_psurf_to_multiple_of_initial_p1 =
            ctrl_src("rsp_set_psurf_to_multiple_of_initial_p1");
    }
    if let Some(v) = get_f64("rsp_surface_tau")? {
        params.surface_tau = v;
        sources.surface_tau = ctrl_src("rsp_surface_tau");
    }
    if let Some(v) = get_f64("rsp_tol_max_corr")? {
        params.tol_max_corr = v;
        sources.tol_max_corr = ctrl_src("rsp_tol_max_corr");
    }
    if let Some(v) = get_i64("rsp_max_iters_per_try")? {
        params.max_iters_per_try = usize::try_from(v).unwrap_or(100);
        sources.max_iters_per_try = ctrl_src("rsp_max_iters_per_try");
    }
    if let Some(v) = get_i64("rsp_max_retries_per_step")? {
        params.max_retries_per_step = usize::try_from(v).unwrap_or(50);
        sources.max_retries_per_step = ctrl_src("rsp_max_retries_per_step");
    }
    if let Some(v) = get_bool("rsp_do_check_omega")? {
        params.do_check_omega = v;
        sources.do_check_omega = ctrl_src("rsp_do_check_omega");
    }
    if let Some(v) = get_f64("rsp_kap_density_factor")? {
        params.kap_density_factor = v;
        sources.kap_density_factor = ctrl_src("rsp_kap_density_factor");
    }
    if let Some(v) = get_f64("rsp_opacity_factor")? {
        params.opacity_factor = v;
        sources.opacity_factor = ctrl_src("rsp_opacity_factor");
    }
    if let Some(v) = get_f64("rsp_min_logt_for_opacity_factor_off")? {
        params.min_logt_for_opacity_factor_off = v;
        sources.min_logt_for_opacity_factor_off =
            ctrl_src("rsp_min_logt_for_opacity_factor_off");
    }
    if let Some(v) = get_f64("rsp_min_logt_for_opacity_factor_on")? {
        params.min_logt_for_opacity_factor_on = v;
        sources.min_logt_for_opacity_factor_on =
            ctrl_src("rsp_min_logt_for_opacity_factor_on");
    }
    if let Some(v) = get_f64("rsp_max_logt_for_opacity_factor_on")? {
        params.max_logt_for_opacity_factor_on = v;
        sources.max_logt_for_opacity_factor_on =
            ctrl_src("rsp_max_logt_for_opacity_factor_on");
    }
    if let Some(v) = get_f64("rsp_max_logt_for_opacity_factor_off")? {
        params.max_logt_for_opacity_factor_off = v;
        sources.max_logt_for_opacity_factor_off =
            ctrl_src("rsp_max_logt_for_opacity_factor_off");
    }
    if let Some(v) = get_f64("rsp_grekm_avg_abs_frac_new")? {
        params.grekm_avg_abs_frac_new = v;
        sources.grekm_avg_abs_frac_new = ctrl_src("rsp_grekm_avg_abs_frac_new");
    }
    if let Some(v) = get_f64("rsp_min_deltar_for_periods")? {
        params.min_deltar_for_periods = v;
        sources.min_deltar_for_periods = ctrl_src("rsp_min_deltar_for_periods");
    }
    if let Some(v) = get_i64("rsp_max_num_periods")? {
        params.max_num_periods =
            (v > 0).then(|| usize::try_from(v).unwrap_or(0));
        sources.max_num_periods = ctrl_src("rsp_max_num_periods");
    }

    let custom_build = get_bool("use_other_rsp_build_model")?.unwrap_or(false);
    if matches!(start_mode, RspStartMode::Create) {
        if !(params.mass.is_finite() && params.mass > 0.0) {
            return Err(
                "&controls RSP_mass must be set and > 0 for create_RSP_model"
                    .to_owned(),
            );
        }
        if !custom_build && !(params.teff.is_finite() && params.teff > 0.0) {
            return Err(
                "&controls RSP_Teff must be set and > 0 for create_RSP_model"
                    .to_owned(),
            );
        }
        if !custom_build && !(params.lum.is_finite() && params.lum > 0.0) {
            return Err(
                "&controls RSP_L must be set and > 0 for create_RSP_model"
                    .to_owned(),
            );
        }
        if !(params.x.is_finite() && (0.0..=1.0).contains(&params.x)) {
            return Err(
                "&controls RSP_X must be set in [0, 1] for create_RSP_model"
                    .to_owned(),
            );
        }
        if !(params.z.is_finite() && (0.0..=1.0).contains(&params.z)) {
            return Err(
                "&controls RSP_Z must be set in [0, 1] for create_RSP_model"
                    .to_owned(),
            );
        }
        if !(params.zbase.is_finite() && params.zbase >= 0.0) {
            return Err("&kap Zbase must be set and >= 0 for create_RSP_model"
                .to_owned());
        }
    }

    assert_rsp_param_sources_exhaustive(&params, &sources);

    let max_model_number = get_i64("max_model_number")?
        .and_then(|v| (v > 0).then(|| u64::try_from(v).unwrap_or(0)))
        .unwrap_or(0);
    let history_interval = get_i64("history_interval")?
        .and_then(|v| (v > 0).then(|| usize::try_from(v).unwrap_or(1)))
        .unwrap_or(1);
    let save_model_when_terminate =
        job_bool(report, "save_model_when_terminate");
    let save_model_filename = job_value(report, "save_model_filename")
        .map(|s| unquote(s).to_owned())
        .filter(|s| !s.is_empty() && s != "undefined");
    if save_model_when_terminate && save_model_filename.is_none() {
        return Err("save_model_when_terminate = .true. requires a defined \
             save_model_filename"
            .to_owned());
    }

    let reset_age_yr = if job_bool(report, "set_initial_age") {
        Some(parse_required_f64(report, "initial_age")?)
    } else {
        None
    };
    let reset_model_number = if job_bool(report, "set_initial_model_number") {
        let raw =
            job_value(report, "initial_model_number").ok_or_else(|| {
                "&star_job set_initial_model_number = .true. requires \
                 initial_model_number"
                    .to_owned()
            })?;
        Some(raw.trim().parse::<u64>().map_err(|e| {
            format!(
                "&star_job initial_model_number = {raw:?} is not a valid u64 \
                 ({e})"
            )
        })?)
    } else {
        None
    };
    let reset_cum_e_err =
        if job_bool(report, "set_initial_cumulative_energy_error") {
            Some(parse_required_f64(report, "new_cumulative_energy_error")?)
        } else {
            None
        };

    let use_pc = parse_opt_bool(report, "eos", "use_pc")?.unwrap_or(false);
    let use_skye = parse_opt_bool(report, "eos", "use_skye")?.unwrap_or(true);

    let stop_periods = get_i64("x_integer_ctrl(1)")?
        .and_then(|v| (v > 0).then(|| usize::try_from(v).unwrap_or(0)));
    let target_period_days = get_f64("x_ctrl(1)")?.filter(|v| *v > 0.0);

    Ok(Some(RspSpec {
        start_mode,
        net_name,
        params,
        sources,
        use_pc,
        use_skye,
        reset_age_yr,
        reset_model_number,
        reset_cum_e_err,
        max_model_number,
        history_interval,
        save_model_when_terminate,
        save_model_filename,
        stop_periods,
        target_period_days,
    }))
}

fn report_source(report: &Report, group: &str, name: &str) -> RspValueSource {
    if report.lines.iter().any(|l| {
        l.group == group
            && l.name == name
            && l.source != "default"
            && !l.value.is_empty()
            && l.value != "(unset)"
    }) {
        RspValueSource::Inlist
    } else {
        RspValueSource::MesaDefault
    }
}

fn report_value<'a>(
    report: &'a Report,
    group: &str,
    name: &str,
) -> Option<&'a str> {
    report
        .lines
        .iter()
        .find(|l| l.group == group && l.name == name)
        .map(|l| l.value.as_str())
        .filter(|v| !v.is_empty() && *v != "(unset)")
}

fn unquote(s: &str) -> &str {
    s.trim().trim_matches('\'').trim_matches('"')
}

/// The start switches of `do_load1_star`
/// (`star/job/run_star_support.f90:1621-1702`) in the order MESA tests
/// them, each with the `STAR_START` word that builds it here, or `None`
/// for a start the engine does not build.
const MESA_START_ORDER: &[(&str, Option<&str>, &str)] = &[
    ("load_saved_photo", None, "1624-1628"),
    ("load_saved_model", Some("mod"), "1629-1649"),
    ("create_merger_model", None, "1650-1652"),
    ("create_pre_main_sequence_model", Some("prems"), "1653-1668"),
    // RSP starts (`create_rsp_model`, or `load_saved_model` on an RSP
    // file) never reach this table: the run takes them first
    // ([`parse_rsp_start`], `#2407`).
    ("create_rsp_model", None, "1669-1672"),
    ("create_rsp2_model", None, "1673-1676"),
    ("create_initial_model", Some("initial_model"), "1677-1697"),
];

/// The start of a case run without `STAR_START`: the case's own start
/// switch in MESA's order (`do_load1_star`, `run_star_support.f90:
/// 1621-1702`), or MESA's ZAMS model when it sets none (`:1698-1700`).
/// Returns the `STAR_START` word and why it was chosen, for `run.txt`.
///
/// # Errors
/// A case that sets two start switches (MESA stops for some pairs,
/// `:1630-1645, 1655-1660, 1679-1684`, and takes the first of the
/// others), and a start the engine does not build, which runs only from
/// the frozen engine's capture (`STAR_START=capture`).
pub fn default_start(
    report: &Report,
) -> Result<(&'static str, String), String> {
    let set: Vec<_> = MESA_START_ORDER
        .iter()
        .filter(|(n, _, _)| job_bool(report, n))
        .collect();
    match set.as_slice() {
        [] => Ok((
            "zams",
            "no load or create switch: MESA's ZAMS model \
             (star_load_zams, run_star_support.f90:1698-1700)"
                .to_owned(),
        )),
        [(name, Some(word), lines)] => Ok((
            word,
            format!("&star_job {name} = .true. (run_star_support.f90:{lines})"),
        )),
        [(name, None, lines)] => Err(format!(
            "the case starts with &star_job {name} = .true. \
             (run_star_support.f90:{lines}), which the engine does not \
             build; STAR_START=capture runs it from the frozen engine's \
             capture"
        )),
        more => Err(format!(
            "the case asks for {} starts: {}; MESA takes one of them",
            more.len(),
            more.iter()
                .map(|(n, _, _)| format!("&star_job {n} = .true."))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// The start the case asks for: the first switch it sets (with the model
/// file it loads), or MESA's default ZAMS model.
#[must_use]
pub fn case_start(report: &Report) -> String {
    let on = |n: &str| job_value(report, n) == Some(".true.");
    match START_SWITCHES.iter().find(|n| on(n)) {
        Some(&"load_saved_model") => format!(
            "&star_job load_saved_model = .true. ({})",
            job_value(report, "load_model_filename").unwrap_or("?")
        ),
        Some(n) => format!("&star_job {n} = .true."),
        None => {
            "MESA's default ZAMS model (no load or create switch)".to_owned()
        }
    }
}

/// The part's first model, the model number after the start model's:
/// `initial_model_number` under `set_initial_model_number`
/// (`run_star_support.f90`), else the saved model's `model_number`
/// (`read_model.f90:284`) for `load_saved_model`, else 0, which every
/// other start keeps from `set_starting_star_data` (`init.f90:676`); then
/// plus one. `model_path` gives the file of `load_model_filename` when
/// it exists; `None` when it cannot be told (a saved model that is not
/// there, such as one an earlier part writes).
#[must_use]
pub fn part_first_model(
    report: &Report,
    model_path: &dyn Fn(&str) -> Option<std::path::PathBuf>,
) -> Option<u64> {
    let on = |n: &str| job_value(report, n) == Some(".true.");
    let start = if on("set_initial_model_number") {
        job_value(report, "initial_model_number")?
            .parse::<u64>()
            .ok()?
    } else if on("load_saved_model") {
        let file = job_value(report, "load_model_filename")?
            .trim_matches('\'')
            .trim();
        let model = std::fs::read_to_string(model_path(file)?).ok()?;
        model.lines().take(400).find_map(|l| {
            let mut w = l.split_whitespace();
            (w.next() == Some("model_number"))
                .then(|| w.next()?.parse::<u64>().ok())
                .flatten()
        })?
    } else {
        0
    };
    Some(start + 1)
}

/// The capture window `[request] window` and models `first_model` to
/// `last_model` of a manifest, for the run record.
#[must_use]
pub fn capture_window(manifest: &str) -> String {
    let f = |k: &str| {
        manifest_value(manifest, "request", k).unwrap_or_else(|| "?".into())
    };
    format!(
        "window {} (models {} to {})",
        f("window"),
        f("first_model"),
        f("last_model")
    )
}

/// The test-suite name of the case whose header inlist is `header`:
/// `case_name` when given (`STAR_CASE_NAME`, for a copy of the case's
/// files), else the name of the header's directory.
#[must_use]
pub fn case_name(header: &Path, case_name: Option<&str>) -> String {
    case_name.map_or_else(
        || {
            header
                .parent()
                .and_then(Path::file_name)
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        },
        str::to_owned,
    )
}

/// Checks the capture in `capture_dir` for the case whose header inlist is
/// `header` ([`capture_start`]): the case is the header's directory name,
/// or `case_name` when the case files are a copy (`STAR_CASE_NAME`), and
/// a capture that begins after the part's first model is taken only with
/// `start_late` (`STAR_START_LATE`). Returns the run record's line.
///
/// # Errors
/// A capture of another case or part, an incomplete manifest, or a late
/// capture without `start_late`, naming the case's start.
pub fn check_capture(
    header: &Path,
    case_name: Option<&str>,
    start_late: bool,
    capture_dir: &Path,
    report: &Report,
) -> Result<String, String> {
    let start = case_start(report);
    let case = self::case_name(header, case_name);
    let part = header
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let manifest = capture_dir.join("manifest.toml");
    let text = std::fs::read_to_string(&manifest).map_err(|e| {
        format!(
            "{start}: the engine starts only from the frozen engine's capture of this case, and {} cannot be read ({e})",
            manifest.display()
        )
    })?;
    let part_first = header.parent().and_then(|d| {
        part_first_model(report, &|f: &str| {
            Some(d.join(f)).filter(|p| p.is_file())
        })
    });
    // A capture of a part that evolves rotation (`[case] rotation`) starts
    // a rotating star, which the engine does not evolve (rotation plan S0).
    if manifest_value(&text, "case", "rotation").as_deref() == Some("true") {
        return Err(format!(
            "{start}: the capture {} says the part evolves rotation ([case] rotation = true); the engine does not evolve rotation and will not drop it [{}; not allowable]",
            capture_dir.display(),
            super::rotation::START_KEY
        ));
    }
    let verdict = capture_start(&text, "star", &case, &part, part_first);
    let what = format!(
        "started from a saved state, the capture {} of star/{case} part {part}, {}; it {verdict}; the case asks for {start}",
        capture_dir.display(),
        capture_window(&text)
    );
    match verdict {
        CaptureStart::Start { .. } => Ok(what),
        CaptureStart::Late { .. } if start_late => {
            Ok(format!("{what} (STAR_START_LATE)"))
        }
        CaptureStart::Late { .. } => Err(format!(
            "{what}: a late start needs STAR_START_LATE=1"
        )),
        CaptureStart::WrongCase { .. } | CaptureStart::Incomplete(_) => {
            Err(format!(
                "{what}: the engine starts only from the frozen engine's capture of this case and part (set STAR_CASE_NAME when the case files are a copy)"
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intake::{Class, Line};

    #[test]
    fn the_start_model_relaxes_run_with_tau_factor_one_as_mesa_sets_it_after() {
        use spyres_next_star::surface::{
            Surface, TTau, TTauOpacity, TTauRelation,
        };
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.surface = Surface::TTau(TTau {
            relation: TTauRelation::Eddington,
            tau_base: TTauRelation::Eddington.tau_base(),
            opacity: TTauOpacity::Fixed,
            pextra_factor: 0.0,
            tau_factor: 2e-4,
            surface_no_mixing: false,
        });
        let tau = |c: &StarConfig| match &c.surface {
            Surface::TTau(t) => t.tau_factor,
            _ => f64::NAN,
        };
        assert_eq!(tau(&creation_config(&cfg)), 1.0);
        assert_eq!(tau(&relax_config(&cfg)), 2e-4);
    }

    #[test]
    fn a_start_up_relax_runs_backward_euler_whatever_the_runs_time_scheme() {
        use spyres_next_star::physics::TimeScheme;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.time_scheme = TimeScheme::Bdf2;
        let r = relax_config(&cfg);
        assert_eq!(r.time_scheme, TimeScheme::BackwardEuler);
        let mut back = r.clone();
        back.time_scheme = TimeScheme::Bdf2;
        assert_eq!(format!("{back:?}"), format!("{cfg:?}"));
    }

    fn manifest(case: &str, part: &str, first: u64, extra: &str) -> String {
        format!(
            "schema = \"spyres-capture/1\"\n[engine]\nname = \"mesa-26.4.1\"\n\
             [case]\nsuite = \"star\"\ncase = \"{case}\"\npart = 1\n\
             part_inlist = \"{part}\"\n{extra}[request]\nwindow = \"w\"\n\
             first_model = {first}\nlast_model = {}\n",
            first + 1
        )
    }

    #[test]
    fn a_capture_at_the_parts_first_model_is_a_start() {
        let m = manifest("c1", "inlist_a_header", 393, "");
        let got = capture_start(&m, "star", "c1", "inlist_a_header", Some(393));
        assert_eq!(got, CaptureStart::Start { first_model: 393 });
    }

    #[test]
    fn a_later_capture_is_late_relative_to_the_parts_own_first_model() {
        let m = manifest("c1", "inlist_a_header", 90, "");
        let got = capture_start(&m, "star", "c1", "inlist_a_header", Some(1));
        assert_eq!(
            got,
            CaptureStart::Late {
                first_model: 90,
                part_first_model: Some(1)
            }
        );
        // Unknown part start: late, with no model to compare.
        let got = capture_start(&m, "star", "c1", "inlist_a_header", None);
        assert_eq!(
            got,
            CaptureStart::Late {
                first_model: 90,
                part_first_model: None
            }
        );
        // The manifest's own part_first_model wins over the caller's.
        let m =
            manifest("c1", "inlist_a_header", 90, "part_first_model = 90\n");
        let got = capture_start(&m, "star", "c1", "inlist_a_header", Some(1));
        assert_eq!(got, CaptureStart::Start { first_model: 90 });
    }

    #[test]
    fn another_case_part_or_suite_is_wrong_and_missing_fields_incomplete() {
        let m = manifest("c1", "inlist_a_header", 1, "");
        let wrong = |s, c, p| {
            matches!(
                capture_start(&m, s, c, p, Some(1)),
                CaptureStart::WrongCase { .. }
            )
        };
        assert!(wrong("star", "c2", "inlist_a_header"));
        assert!(wrong("star", "c1", "inlist_b_header"));
        assert!(wrong("binary", "c1", "inlist_a_header"));
        let m = "[case]\ncase = \"c1\"\npart_inlist = \"inlist_a_header\"\n";
        assert!(matches!(
            capture_start(m, "star", "c1", "inlist_a_header", Some(1)),
            CaptureStart::Incomplete(_)
        ));
        let m = "[case]\nsuite = \"star\"\ncase = \"c1\"\n\
                 part_inlist = \"inlist_a_header (copy)\"\n";
        assert!(matches!(
            capture_start(m, "star", "c1", "inlist_a_header", Some(1)),
            CaptureStart::Incomplete(w) if w.contains("first_model")
        ));
        // Earlier than the part can start: inconsistent.
        let m = manifest("c1", "inlist_a_header", 3, "");
        assert!(matches!(
            capture_start(&m, "star", "c1", "inlist_a_header", Some(10)),
            CaptureStart::Incomplete(_)
        ));
    }

    #[test]
    fn a_first_model_outside_the_request_section_is_not_read() {
        let m = "[case]\nsuite = \"star\"\ncase = \"c1\"\n\
                 part_inlist = \"h\"\nfirst_model = 1\n";
        assert!(matches!(
            capture_start(m, "star", "c1", "h", Some(1)),
            CaptureStart::Incomplete(_)
        ));
    }

    fn report(lines: &[(&str, &str)]) -> Report {
        Report {
            header: "h".into(),
            lines: lines
                .iter()
                .map(|(n, v)| Line {
                    group: "star_job",
                    name: (*n).to_owned(),
                    value: (*v).to_owned(),
                    source: "inlist:1".to_owned(),
                    class: Class::Inert("test"),
                })
                .collect(),
            allowed: Vec::new(),
            absent: Vec::new(),
            replacements: Vec::new(),
            warnings: Vec::new(),
            live_dangerously: false,
        }
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir()
            .join(format!("spyres-start-test-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&d).expect("dir");
        d
    }

    fn at(d: &Path) -> impl Fn(&str) -> Option<std::path::PathBuf> + '_ {
        move |f| Some(d.join(f)).filter(|p| p.is_file())
    }

    #[test]
    fn the_parts_first_model_follows_the_start_model() {
        let d = scratch("mod");
        std::fs::write(
            d.join("m.mod"),
            "! header\n      model_number                             392\n",
        )
        .expect("mod");
        let load = [
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
        ];
        assert_eq!(part_first_model(&report(&load), &at(&d)), Some(393));
        let set = [
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("set_initial_model_number", ".true."),
            ("initial_model_number", "0"),
        ];
        assert_eq!(part_first_model(&report(&set), &at(&d)), Some(1));
        let pre = [("create_pre_main_sequence_model", ".true.")];
        assert_eq!(part_first_model(&report(&pre), &at(&d)), Some(1));
        // A saved model that is not there: not known.
        let gone = [
            ("load_saved_model", ".true."),
            ("load_model_filename", "'x.mod'"),
        ];
        assert_eq!(part_first_model(&report(&gone), &at(&d)), None);
        // MESA's default ZAMS model keeps model number 0.
        assert_eq!(part_first_model(&report(&[]), &at(&d)), Some(1));
    }

    #[test]
    fn check_capture_refuses_late_without_the_switch_and_names_the_start() {
        let d = scratch("late");
        std::fs::write(
            d.join("manifest.toml"),
            manifest("c1", "inlist_a_header", 90, ""),
        )
        .expect("manifest");
        let r = report(&[("create_pre_main_sequence_model", ".true.")]);
        let h = Path::new("/x/c1/inlist_a_header");
        let e = check_capture(h, None, false, &d, &r).unwrap_err();
        assert!(e.contains("STAR_START_LATE"), "{e}");
        assert!(e.contains("create_pre_main_sequence_model"), "{e}");
        let ok = check_capture(h, None, true, &d, &r).expect("late allowed");
        assert!(ok.contains("model 90") && ok.contains("window w"), "{ok}");
        // A copy named by STAR_CASE_NAME is still checked for lateness.
        let h = Path::new("/x/copy/inlist_a_header");
        assert!(check_capture(h, None, true, &d, &r).is_err());
        assert!(check_capture(h, Some("c1"), false, &d, &r).is_err());
        assert!(check_capture(h, Some("c1"), true, &d, &r).is_ok());
        let e = check_capture(h, Some("c1"), true, &scratch("none"), &r)
            .unwrap_err();
        assert!(e.contains("cannot be read"), "{e}");
    }

    #[test]
    fn a_capture_of_a_part_that_evolves_rotation_is_refused_by_name() {
        let d = scratch("rot");
        let r = report(&[("load_saved_model", ".true.")]);
        let h = Path::new("/x/c1/inlist_a_header");
        for (flag, refused) in [("true", true), ("false", false)] {
            std::fs::write(
                d.join("manifest.toml"),
                manifest(
                    "c1",
                    "inlist_a_header",
                    1,
                    &format!("rotation = {flag}\npart_first_model = 1\n"),
                ),
            )
            .expect("manifest");
            let got = check_capture(h, None, false, &d, &r);
            assert_eq!(got.is_err(), refused, "rotation = {flag}: {got:?}");
            if let Err(e) = got {
                assert!(
                    e.contains(crate::intake::rotation::START_KEY)
                        && e.contains("not allowable"),
                    "{e}"
                );
            }
        }
    }

    #[test]
    fn parse_saved_mod_fails_closed_on_bad_filename_age_and_model() {
        let h = Path::new("/x/c1/inlist_a_header");
        let base = [
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
        ];
        assert_eq!(
            parse_saved_mod(
                h,
                &report(&[
                    ("load_saved_model", ".false."),
                    ("years_for_initial_dt", "-1"),
                    ("seconds_for_initial_dt", "-1"),
                ])
            )
            .unwrap(),
            None
        );
        let ok = parse_saved_mod(
            h,
            &report(&[
                ("load_saved_model", ".true."),
                ("load_model_filename", "'m.mod'"),
                ("set_initial_dt", ".false."),
                ("limit_initial_dt", ".false."),
                ("years_for_initial_dt", "-1"),
                ("seconds_for_initial_dt", "-1"),
            ]),
        )
        .unwrap()
        .expect("saved mod");
        assert_eq!(ok.overrides.set_initial_dt_yr, None);
        assert_eq!(ok.overrides.set_initial_dt_sec, None);

        let check_err = |extra: &[(&str, &str)], needle: &str| {
            let mut lines = base.to_vec();
            lines.extend_from_slice(extra);
            let err = parse_saved_mod(h, &report(&lines)).unwrap_err();
            assert!(
                err.contains(needle),
                "expected '{needle}' in error '{err}' for {extra:?}"
            );
        };
        let err = parse_saved_mod(
            h,
            &report(&[
                ("load_saved_model", ".true."),
                ("load_model_filename", "'   '"),
            ]),
        )
        .unwrap_err();
        assert!(err.contains("load_model_filename"), "{err}");
        let err =
            parse_saved_mod(h, &report(&[("load_saved_model", ".true.")]))
                .unwrap_err();
        assert!(err.contains("load_model_filename"), "{err}");
        check_err(&[("set_initial_age", ".true.")], "initial_age");
        check_err(
            &[("set_initial_age", ".true."), ("initial_age", "abc")],
            "initial_age",
        );
        check_err(
            &[("set_initial_age", ".true."), ("initial_age", "NaN")],
            "initial_age",
        );
        check_err(
            &[("set_initial_model_number", ".true.")],
            "initial_model_number",
        );
        check_err(
            &[
                ("set_initial_model_number", ".true."),
                ("initial_model_number", "-5"),
            ],
            "initial_model_number",
        );
    }

    #[test]
    fn parse_saved_mod_fails_closed_on_bad_dt_energy_and_retries() {
        let h = Path::new("/x/c1/inlist_a_header");
        let base = [
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
        ];
        let check_err = |extra: &[(&str, &str)], needle: &str| {
            let mut lines = base.to_vec();
            lines.extend_from_slice(extra);
            let err = parse_saved_mod(h, &report(&lines)).unwrap_err();
            assert!(
                err.contains(needle),
                "expected '{needle}' in error '{err}' for {extra:?}"
            );
        };
        check_err(
            &[
                ("set_initial_dt", ".true."),
                ("years_for_initial_dt", "-1"),
                ("seconds_for_initial_dt", "-1"),
            ],
            "set_initial_dt",
        );
        check_err(
            &[
                ("limit_initial_dt", ".true."),
                ("years_for_initial_dt", "0"),
                ("seconds_for_initial_dt", "-1"),
            ],
            "limit_initial_dt",
        );
        check_err(
            &[
                ("set_initial_dt", ".true."),
                ("years_for_initial_dt", "inf"),
            ],
            "years_for_initial_dt",
        );
        check_err(
            &[
                ("limit_initial_dt", ".true."),
                ("seconds_for_initial_dt", "bad"),
            ],
            "seconds_for_initial_dt",
        );
        check_err(
            &[("set_initial_cumulative_energy_error", ".true.")],
            "new_cumulative_energy_error",
        );
        check_err(
            &[
                ("set_initial_cumulative_energy_error", ".true."),
                ("new_cumulative_energy_error", "NaN"),
            ],
            "new_cumulative_energy_error",
        );
        check_err(
            &[("set_initial_number_retries", ".true.")],
            "initial_number_retries",
        );
        check_err(
            &[
                ("set_initial_number_retries", ".true."),
                ("initial_number_retries", "-1"),
            ],
            "initial_number_retries",
        );
        check_err(
            &[
                ("set_initial_number_retries", ".true."),
                ("initial_number_retries", "notint"),
            ],
            "initial_number_retries",
        );
        let mut ok_lines = base.to_vec();
        ok_lines.extend_from_slice(&[
            ("set_initial_age", ".true."),
            ("initial_age", "1.5d2"),
            ("set_initial_dt", ".true."),
            ("years_for_initial_dt", "2.0D3"),
            ("set_initial_number_retries", ".true."),
            ("initial_number_retries", "0"),
        ]);
        let parsed =
            parse_saved_mod(h, &report(&ok_lines)).unwrap().expect("ok");
        assert_eq!(parsed.overrides.set_initial_age_yr, Some(150.0));
        assert_eq!(parsed.overrides.set_initial_dt_yr, Some(2000.0));
        assert_eq!(parsed.overrides.set_initial_number_retries, Some(0));
    }

    #[test]
    fn relax_initial_mass_scale_reads_new_mass_and_takes_mesa_defaults_for_the_step(
    ) {
        let dir = std::env::temp_dir().join(format!(
            "spyres-relax-mass-scale-intake-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("m.mod"), "dummy").unwrap();
        let h = &dir.join("inlist_header");
        let base = [
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_initial_mass_scale", ".true."),
            ("new_mass", "1.00d0"),
        ];
        let r = report(&base);
        let spec = parse_saved_mod(h, &r).unwrap().expect("spec");
        // `star_job.defaults:1030-1031`.
        assert_eq!(
            spec.relax_mass_scale,
            Some(RelaxMassScaleSpec {
                new_mass: 1.0,
                dlgm_per_step: 1e-3,
                change_mass_years_for_dt: 1.0,
                rho_from_volume: true,
            })
        );
        assert!(spec.relax_mass.is_none());
        validate_saved_mod_start(&r, Some(&spec), false)
            .expect("allowed on mod");
        let mut set = base.to_vec();
        set.extend([
            ("dlgm_per_step", "2d-3"),
            ("change_mass_years_for_dt", "1d-2"),
        ]);
        let spec = parse_saved_mod(h, &report(&set)).unwrap().expect("spec");
        let ms = spec.relax_mass_scale.expect("scale");
        assert_eq!(
            (ms.dlgm_per_step, ms.change_mass_years_for_dt),
            (2e-3, 1e-2)
        );
        // Without `new_mass` the request is refused by name.
        let e = parse_saved_mod(h, &report(&base[..3])).unwrap_err();
        assert!(e.contains("new_mass"), "{e}");
        let _ = std::fs::remove_file(dir.join("m.mod"));
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn relax_mass_scale_relax_z_and_relax_y_parse_on_saved_mod() {
        let dir = std::env::temp_dir()
            .join(format!("spyres-relax-zy-intake-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("m.mod"), "dummy").unwrap();
        let h = &dir.join("inlist_header");
        let base = [
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_mass_scale", ".true."),
            ("new_mass", "5.0d0"),
            ("relax_z", ".true."),
            ("new_z", "1d-4"),
            ("relax_y", ".true."),
            ("new_y", "0.4d0"),
        ];
        let r = report(&base);
        let spec = parse_saved_mod(h, &r).unwrap().expect("spec");
        assert!(spec.relax_mass_scale.is_some());
        assert_eq!(spec.relax_z.expect("z").new_z, 1.0e-4);
        assert_eq!(spec.relax_y.expect("y").new_y, 0.4);
        validate_saved_mod_start(&r, Some(&spec), false)
            .expect("allowed on mod");
        let _ = std::fs::remove_file(dir.join("m.mod"));
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn parse_saved_mod_handles_relax_mass_and_remove_h_env() {
        let dir = std::env::temp_dir()
            .join(format!("spyres-relax-mass-intake-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mod_path = dir.join("m.mod");
        std::fs::write(&mod_path, "dummy").unwrap();
        let h = &dir.join("inlist_header");

        let he_wd = report(&[
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_initial_mass", ".true."),
            ("new_mass", "0.15"),
            ("lg_max_abs_mdot", "-7"),
        ]);
        let spec = parse_saved_mod(h, &he_wd).unwrap().expect("he_wd");
        let rm = spec.relax_mass.expect("relax_mass");
        assert_eq!(rm.new_mass, Some(0.15));
        assert_eq!(rm.remove_h_env_extra, None);
        assert_eq!(rm.lg_max_abs_mdot, -7.0);
        assert!(rm.accrete_same_as_surface);
        validate_saved_mod_start(&he_wd, Some(&spec), false)
            .expect("allowed on mod");

        let mut no_same = report(&[
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_initial_mass", ".true."),
            ("new_mass", "1.5"),
        ]);
        no_same.lines.push(Line {
            group: "controls",
            name: "accrete_same_as_surface".to_owned(),
            value: ".false.".to_owned(),
            source: "inlist:1".to_owned(),
            class: Class::Refused {
                key: "accrete_same_as_surface".to_owned(),
                why: "test".to_owned(),
            },
        });
        let rm_acc = parse_saved_mod(h, &no_same)
            .unwrap()
            .expect("acc")
            .relax_mass
            .expect("relax_mass");
        assert!(!rm_acc.accrete_same_as_surface);
        let err = check_relax_mass_accretion(&rm_acc, 1.0, 1.5).unwrap_err();
        assert!(err.contains("accrete_same_as_surface"), "{err}");
        check_relax_mass_accretion(&rm_acc, 1.0, 0.5)
            .expect("mass loss allowed");
        check_relax_mass_accretion(&rm, 1.0, 1.5)
            .expect("accrete_same_as_surface = true allowed");

        let sdb = report(&[
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_initial_mass_to_remove_h_env", ".true."),
            ("extra_mass_retained_by_remove_h_env", "5d-3"),
            ("lg_max_abs_mdot", "-1"),
        ]);
        let spec2 = parse_saved_mod(h, &sdb).unwrap().expect("sdb");
        let rm2 = spec2.relax_mass.expect("relax_mass");
        assert_eq!(rm2.new_mass, None);
        assert_eq!(rm2.remove_h_env_extra, Some(5e-3));
        assert_eq!(rm2.lg_max_abs_mdot, -1.0);
        validate_saved_mod_start(&sdb, Some(&spec2), false)
            .expect("allowed on mod");

        let bad_missing = report(&[
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_initial_mass", ".true."),
        ]);
        assert!(parse_saved_mod(h, &bad_missing)
            .unwrap_err()
            .contains("new_mass"));

        let bad_both = report(&[
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_initial_mass", ".true."),
            ("new_mass", "0.2"),
            ("relax_initial_mass_to_remove_h_env", ".true."),
        ]);
        assert!(parse_saved_mod(h, &bad_both).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_saved_mod_handles_relax_mass_alias() {
        let dir = std::env::temp_dir()
            .join(format!("spyres-relax-mass-alias-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("m.mod"), "dummy").unwrap();
        let h = &dir.join("inlist_header");

        let ok = report(&[
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_mass", ".true."),
            ("new_mass", "0.301"),
        ]);
        let spec = parse_saved_mod(h, &ok).unwrap().expect("saved mod");
        let rm = spec.relax_mass.expect("relax_mass alias");
        assert_eq!(rm.new_mass, Some(0.301));
        assert_eq!(rm.remove_h_env_extra, None);
        assert_eq!(rm.lg_max_abs_mdot, -100.0);
        validate_saved_mod_start(&ok, Some(&spec), false)
            .expect("relax_mass allowed on mod");

        let bad_missing = report(&[
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_mass", ".true."),
        ]);
        assert!(parse_saved_mod(h, &bad_missing)
            .unwrap_err()
            .contains("new_mass"));

        let bad_both = report(&[
            ("load_saved_model", ".true."),
            ("load_model_filename", "'m.mod'"),
            ("relax_mass", ".true."),
            ("new_mass", "0.301"),
            ("relax_initial_mass_to_remove_h_env", ".true."),
        ]);
        assert!(parse_saved_mod(h, &bad_both).is_err());

        let zams = zams_report(&[("relax_mass", ".true.")], &[]);
        let mut zams_active = zams;
        zams_active.lines[0].class = Class::Honoured("test".to_owned());
        let err = validate_common_start_gates("STAR_START=zams", &zams_active)
            .unwrap_err();
        assert!(err.contains("relax_mass"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn zams_report(job: &[(&str, &str)], controls: &[(&str, &str)]) -> Report {
        let mut lines: Vec<Line> = job
            .iter()
            .map(|(n, v)| Line {
                group: "star_job",
                name: (*n).to_owned(),
                value: (*v).to_owned(),
                source: "inlist:1".to_owned(),
                class: Class::Inert("test"),
            })
            .collect();
        lines.extend(controls.iter().map(|(n, v)| Line {
            group: "controls",
            name: (*n).to_owned(),
            value: (*v).to_owned(),
            source: "inlist:1".to_owned(),
            class: Class::Inert("test"),
        }));
        Report {
            header: "h".into(),
            lines,
            allowed: Vec::new(),
            absent: Vec::new(),
            replacements: Vec::new(),
            warnings: Vec::new(),
            live_dangerously: false,
        }
    }

    #[test]
    fn parse_and_validate_zams_start_handles_ok_and_refusals() {
        let d = scratch("zams-start");
        let case_dir = d.join("case");
        let mesa_dir = d.join("mesa");
        let zams_dir = mesa_dir.join("data/star_data/zams_models");
        std::fs::create_dir_all(&case_dir).expect("case dir");
        std::fs::create_dir_all(&zams_dir).expect("zams dir");
        let zams_file = zams_dir.join("zams_z2m2_y28.data");
        std::fs::write(&zams_file, "placeholder").expect("zams file");
        let header = case_dir.join("inlist_header");

        let base_ctrl = [
            ("zams_filename", "'zams_z2m2_y28.data'"),
            ("initial_mass", "1.0d0"),
            ("initial_z", "2.0D-2"),
            ("initial_y", "-1"),
        ];
        // Ok via MESA_DIR fallback.
        let r_ok = zams_report(&[], &base_ctrl);
        let req = parse_zams_start_request(&r_ok)
            .expect("parse ok")
            .expect("default zams");
        let spec = validate_zams_start(&header, &r_ok, Some(&req), &mesa_dir)
            .expect("validate ok");
        assert_eq!(spec.path, zams_file);
        assert_eq!(spec.spec.initial_mass, 1.0);
        assert_eq!(spec.spec.initial_z, 0.02);
        assert_eq!(spec.spec.initial_y, -1.0);

        // Case-local zams_filename takes precedence.
        let local_zams = case_dir.join("zams_z2m2_y28.data");
        std::fs::write(&local_zams, "local").expect("local");
        let spec_local = validate_zams_start(&header, &r_ok, None, &mesa_dir)
            .expect("validate local");
        assert_eq!(spec_local.path, local_zams);

        // Explicit start switches return Ok(None) from parse and Err from validate.
        for sw in [
            "load_saved_model",
            "create_pre_main_sequence_model",
            "create_initial_model",
        ] {
            let r_sw = zams_report(&[(sw, ".true.")], &base_ctrl);
            assert_eq!(parse_zams_start_request(&r_sw).unwrap(), None);
            let e = validate_zams_start(&header, &r_sw, None, &mesa_dir)
                .unwrap_err();
            assert!(e.contains(sw), "expected {sw} in '{e}'");
        }

        // Active (non-inert) relax_initial_mass and change_initial_z fail closed.
        let mut r_relax =
            zams_report(&[("relax_initial_mass", ".true.")], &base_ctrl);
        r_relax.lines[0].class = Class::Refused {
            key: "relax_initial_mass".to_owned(),
            why: "active relaxation".to_owned(),
        };
        let e = validate_zams_start(&header, &r_relax, None, &mesa_dir)
            .unwrap_err();
        assert!(e.contains("relax_initial_mass"), "{e}");
        // InertByCase near_zams_relax_* is allowed (same gate as STAR_START=mod).
        let mut r_inert = zams_report(
            &[("near_zams_relax_omega_div_omega_crit", ".true.")],
            &base_ctrl,
        );
        r_inert.lines[0].class = Class::InertByCase("zero target".to_owned());
        assert!(validate_zams_start(&header, &r_inert, None, &mesa_dir).is_ok());
        let r_cz = zams_report(&[("change_initial_z", ".true.")], &base_ctrl);
        let e =
            validate_zams_start(&header, &r_cz, None, &mesa_dir).unwrap_err();
        assert!(e.contains("change_initial_z"), "{e}");

        // Missing or non-finite required controls fail closed by name.
        for (drop_name, bad_val) in [
            ("zams_filename", "''"),
            ("initial_mass", "NaN"),
            ("initial_z", "bad"),
            ("initial_y", "inf"),
        ] {
            let ctrls: Vec<(&str, &str)> = base_ctrl
                .iter()
                .map(
                    |&(k, v)| {
                        if k == drop_name {
                            (k, bad_val)
                        } else {
                            (k, v)
                        }
                    },
                )
                .collect();
            let e = parse_zams_start_request(&zams_report(&[], &ctrls))
                .unwrap_err();
            assert!(e.contains(drop_name), "expected {drop_name} in '{e}'");
        }

        // Missing catalog file names zams_filename and searched paths.
        let r_miss = zams_report(
            &[],
            &[
                ("zams_filename", "'missing.data'"),
                ("initial_mass", "1.0"),
                ("initial_z", "0.02"),
                ("initial_y", "0.28"),
            ],
        );
        let e =
            validate_zams_start(&header, &r_miss, None, &mesa_dir).unwrap_err();
        assert!(e.contains("missing.data") && e.contains("MESA_DIR"), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn set_new_abundances_overrides_parse_non_defaults_and_reject_inverted() {
        let r = zams_report(
            &[("adjust_abundances_for_new_isos", ".false.")],
            &[
                ("lgt_lo_for_set_new_abundances", "4.9D+0"),
                ("lgt_hi_for_set_new_abundances", "5.6D+0"),
            ],
        );
        let ov = parse_start_overrides(&r).expect("valid overrides");
        assert_eq!(ov.adjust_abundances_for_new_isos, Some(false));
        assert_eq!(ov.lgt_lo_for_set_new_abundances, Some(4.9));
        assert_eq!(ov.lgt_hi_for_set_new_abundances, Some(5.6));

        let r_inv = zams_report(
            &[],
            &[
                ("lgt_lo_for_set_new_abundances", "5.6"),
                ("lgt_hi_for_set_new_abundances", "5.5"),
            ],
        );
        let err = parse_start_overrides(&r_inv).unwrap_err();
        assert!(err.contains("lgt_lo") || err.contains("lgT_lo"), "{err}");

        let r_bad_bool =
            zams_report(&[("adjust_abundances_for_new_isos", "maybe")], &[]);
        assert!(parse_start_overrides(&r_bad_bool).is_err());
    }

    #[test]
    fn remove_center_overrides_parse_and_validate() {
        let r = zams_report(
            &[
                ("remove_initial_center_by_temperature", "2d6"),
                ("remove_center_adjust_l_center", ".false."),
                ("remove_center_set_zero_v_center", ".true."),
            ],
            &[],
        );
        let ov = parse_start_overrides(&r).expect("valid overrides");
        assert_eq!(ov.remove_initial_center_by_temperature, Some(2.0e6));
        assert_eq!(ov.remove_center_adjust_l_center, Some(false));
        assert_eq!(ov.remove_center_set_zero_v_center, Some(true));

        let r_zero =
            zams_report(&[("remove_initial_center_by_temperature", "0")], &[]);
        let ov_zero = parse_start_overrides(&r_zero).expect("zero inert");
        assert_eq!(ov_zero.remove_initial_center_by_temperature, None);

        let r_neg = zams_report(
            &[("remove_initial_center_by_temperature", "-1d5")],
            &[],
        );
        assert!(parse_start_overrides(&r_neg).is_err());

        let r_bad_bool =
            zams_report(&[("remove_center_adjust_l_center", "nope")], &[]);
        assert!(parse_start_overrides(&r_bad_bool).is_err());
    }

    #[test]
    fn pre_ms_intake_maps_target_cases_and_refuses_unsupported() {
        let make_report = |job: &[(&str, &str)],
                           ctrl: &[(&str, &str)],
                           eos: &[(&str, &str)]| {
            let mut lines = Vec::new();
            for &(k, v) in job {
                lines.push(Line {
                    group: "star_job",
                    name: k.to_owned(),
                    value: v.to_owned(),
                    source: "inlist".to_owned(),
                    class: Class::Honoured("test".to_owned()),
                });
            }
            for &(k, v) in ctrl {
                lines.push(Line {
                    group: "controls",
                    name: k.to_owned(),
                    value: v.to_owned(),
                    source: "inlist".to_owned(),
                    class: Class::Honoured("test".to_owned()),
                });
            }
            for &(k, v) in eos {
                lines.push(Line {
                    group: "eos",
                    name: k.to_owned(),
                    value: v.to_owned(),
                    source: "inlist".to_owned(),
                    class: Class::Honoured("test".to_owned()),
                });
            }
            Report {
                header: PathBuf::from("inlist"),
                lines,
                allowed: Vec::new(),
                absent: Vec::new(),
                replacements: Vec::new(),
                warnings: Vec::new(),
                live_dangerously: false,
            }
        };

        // Inactive when create_pre_main_sequence_model is unset.
        let cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert!(
            parse_pre_ms_start_request(&make_report(&[], &[], &[]), &cfg)
                .unwrap()
                .is_none()
        );

        // 1. custom_colors (7 Msun, Z=0.02, relax_num_steps=10, rad_core=false)
        let r_cc = make_report(
            &[
                ("create_pre_main_sequence_model", ".true."),
                ("pre_ms_relax_num_steps", "10"),
                ("pre_ms_relax_to_start_radiative_core", ".false."),
            ],
            &[
                ("initial_mass", "7.0d0"),
                ("initial_z", "0.02d0"),
                ("initial_y", "-1"),
            ],
            &[],
        );
        let spec_cc = validate_pre_ms_start(&r_cc, &cfg).unwrap();
        assert_eq!(spec_cc.initial_mass, 7.0);
        assert_eq!(spec_cc.initial_z, 0.02);
        assert_eq!(spec_cc.initial_y, -1.0);
        assert_eq!(spec_cc.pre_ms_relax_num_steps, 10);
        assert!(!spec_cc.pre_ms_relax_to_start_radiative_core);
        assert_eq!(spec_cc.kap_cfg.zbase, 0.02);
        assert_eq!(spec_cc.net_name, "basic.net");

        // 2. make_zams (4 Msun, Z=0.01)
        let cfg_mz = StarConfig::new("basic.net", 0.01, 2.0);
        let r_mz = make_report(
            &[("create_pre_main_sequence_model", ".true.")],
            &[
                ("initial_mass", "4"),
                ("initial_z", "0.01d0"),
                ("initial_y", "-1"),
                ("mlt_option", "'Cox'"),
                ("use_ledoux_criterion", ".true."),
                ("mixing_length_alpha", "1.8"),
            ],
            &[],
        );
        let spec_mz = validate_pre_ms_start(&r_mz, &cfg_mz).unwrap();
        assert_eq!(spec_mz.initial_mass, 4.0);
        assert_eq!(spec_mz.initial_z, 0.01);
        assert_eq!(spec_mz.pre_ms_relax_num_steps, 300);
        assert!(spec_mz.pre_ms_relax_to_start_radiative_core);
        assert_eq!(spec_mz.mlt_option, MltOption::Cox);
        assert!(spec_mz.use_ledoux_criterion);
        assert_eq!(spec_mz.mixing_length_alpha, 1.8);
        assert_eq!(spec_mz.kap_cfg.zbase, 0.01);

        // 3. make_zams_low_mass (0.085 Msun, Z=0.014) + change_net
        let cfg_lm = StarConfig::new("basic.net", 0.014, 2.0);
        let r_lm = make_report(
            &[
                ("create_pre_main_sequence_model", ".true."),
                ("change_net", ".true."),
                ("new_net_name", "'o18_and_ne22.net'"),
                ("pre_ms_t_c", "2.5d5"),
                ("pre_ms_d_log10_p", "0.005d0"),
            ],
            &[
                ("initial_mass", "0.085d0"),
                ("initial_z", "0.014d0"),
                ("initial_y", "-1"),
            ],
            &[],
        );
        let spec_lm = validate_pre_ms_start(&r_lm, &cfg_lm).unwrap();
        assert_eq!(spec_lm.initial_mass, 0.085);
        assert_eq!(spec_lm.initial_z, 0.014);
        assert_eq!(spec_lm.pre_ms_t_c, 2.5e5);
        assert_eq!(spec_lm.pre_ms_d_log10_p, 0.005);
        assert_eq!(spec_lm.net_name, "o18_and_ne22.net");
        assert!(spec_lm.overrides.net_change);

        // Refuses custom initial_zfracs = 0.
        let r_zf = make_report(
            &[
                ("create_pre_main_sequence_model", ".true."),
                ("initial_zfracs", "0"),
            ],
            &[
                ("initial_mass", "1.0"),
                ("initial_z", "0.02"),
                ("initial_y", "-1"),
            ],
            &[],
        );
        let e = validate_pre_ms_start(&r_zf, &cfg).unwrap_err();
        assert!(e.contains("initial_zfracs"), "{e}");

        // Refuses a non-default &eos control it does not map.
        let r_eos = make_report(
            &[("create_pre_main_sequence_model", ".true.")],
            &[
                ("initial_mass", "1.0"),
                ("initial_z", "0.02"),
                ("initial_y", "-1"),
            ],
            &[("use_pc", ".true.")],
        );
        let e = validate_pre_ms_start(&r_eos, &cfg).unwrap_err();
        assert!(e.contains("use_pc"), "{e}");

        // The blend's component switches reach the build through the
        // run's EOS controls; use_PC at MESA's .false. is accepted.
        let r_eos_on = make_report(
            &[("create_pre_main_sequence_model", ".true.")],
            &[
                ("initial_mass", "1.0"),
                ("initial_z", "0.02"),
                ("initial_y", "-1"),
            ],
            &[
                ("use_skye", ".false."),
                ("use_freeeos", ".false."),
                ("use_pc", ".false."),
            ],
        );
        let mut cfg_eos = cfg.clone();
        cfg_eos.eos_components.skye = false;
        cfg_eos.eos_components.free_eos = false;
        let spec_eos = validate_pre_ms_start(&r_eos_on, &cfg_eos).unwrap();
        assert!(!spec_eos.eos_cfg.use_skye && !spec_eos.eos_cfg.use_free_eos);
        assert!(spec_eos.eos_cfg.use_opal_scvh && !spec_eos.eos_cfg.use_pc);

        // Refuses unsupported MLT option.
        let r_mlt = make_report(
            &[("create_pre_main_sequence_model", ".true.")],
            &[
                ("initial_mass", "1.0"),
                ("initial_z", "0.02"),
                ("initial_y", "-1"),
                ("mlt_option", "'bogus'"),
            ],
            &[],
        );
        let e = validate_pre_ms_start(&r_mlt, &cfg).unwrap_err();
        assert!(e.contains("mlt_option"), "{e}");

        // Extra-inlist include directives in &eos are accepted, while real
        // non-default &eos controls alongside them remain refused.
        let r_eos_inc = make_report(
            &[("create_pre_main_sequence_model", ".true.")],
            &[
                ("initial_mass", "4.0"),
                ("initial_z", "0.01"),
                ("initial_y", "-1"),
            ],
            &[
                ("read_extra_eos_inlist(1)", ".true."),
                ("extra_eos_inlist_name(1)", "'inlist_zams'"),
            ],
        );
        let spec_inc = validate_pre_ms_start(&r_eos_inc, &cfg_mz).unwrap();
        assert_eq!(spec_inc.kap_cfg.zbase, 0.01);
        assert_eq!(cfg_mz.kap.zbase, -1.0);

        let r_eos_inc_bad = make_report(
            &[("create_pre_main_sequence_model", ".true.")],
            &[
                ("initial_mass", "4.0"),
                ("initial_z", "0.01"),
                ("initial_y", "-1"),
            ],
            &[
                ("read_extra_eos_inlist(1)", ".true."),
                ("extra_eos_inlist_name(1)", "'inlist_zams'"),
                ("use_pc", ".true."),
            ],
        );
        let e = validate_pre_ms_start(&r_eos_inc_bad, &cfg_mz).unwrap_err();
        assert!(e.contains("use_pc"), "{e}");
    }

    #[test]
    fn uniform_composition_overrides_parse_and_validate() {
        let r = zams_report(
            &[
                ("set_uniform_initial_composition", ".true."),
                ("initial_h1", "0.75"),
                ("initial_h2", "0"),
                ("initial_he3", "0"),
                ("initial_he4", "0.25"),
                ("initial_zfracs", "3"),
            ],
            &[],
        );
        let ov = parse_start_overrides(&r).expect("valid overrides");
        let uc = ov.uniform_comp.expect("uniform_comp set");
        assert_eq!(uc.h1, 0.75);
        assert_eq!(uc.h2, 0.0);
        assert_eq!(uc.he3, 0.0);
        assert_eq!(uc.he4, 0.25);
        assert_eq!(uc.initial_zfracs, 3);
        assert!(
            uc.dump_missing_metals_into_heaviest,
            "MESA star_job.defaults sets dump_missing_metals_into_heaviest = .true."
        );

        let r_dump_false = zams_report(
            &[
                ("set_uniform_initial_composition", ".true."),
                ("initial_h1", "0.72"),
                ("initial_h2", "0"),
                ("initial_he3", "0"),
                ("initial_he4", "0.27"),
                ("dump_missing_metals_into_heaviest", ".false."),
            ],
            &[],
        );
        assert!(
            !parse_start_overrides(&r_dump_false)
                .expect("valid")
                .uniform_comp
                .expect("uc")
                .dump_missing_metals_into_heaviest
        );

        let r_over = zams_report(
            &[
                ("set_uniform_initial_composition", ".true."),
                ("initial_h1", "0.8"),
                ("initial_h2", "0"),
                ("initial_he3", "0"),
                ("initial_he4", "0.3"),
            ],
            &[],
        );
        assert!(parse_start_overrides(&r_over).is_err());

        let r_miss =
            zams_report(&[("set_uniform_initial_composition", ".true.")], &[]);
        assert!(parse_start_overrides(&r_miss).is_err());

        let r_z0 = zams_report(
            &[
                ("set_uniform_initial_composition", ".true."),
                ("initial_h1", "0.72"),
                ("initial_h2", "0"),
                ("initial_he3", "0"),
                ("initial_he4", "0.27"),
                ("initial_zfracs", "0"),
            ],
            &[],
        );
        let e = parse_start_overrides(&r_z0).unwrap_err();
        assert!(e.contains("initial_zfracs"), "{e}");

        let r_zbad = zams_report(
            &[
                ("set_uniform_initial_composition", ".true."),
                ("initial_h1", "0.72"),
                ("initial_h2", "0"),
                ("initial_he3", "0"),
                ("initial_he4", "0.27"),
                ("initial_zfracs", "99"),
            ],
            &[],
        );
        assert!(parse_start_overrides(&r_zbad).is_err());
    }

    #[test]
    fn parse_initial_profile_relaxes_defaults_and_refusals() {
        let dir = std::env::temp_dir()
            .join(format!("spyres-profile-relax-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let c_file = dir.join("comp.dat");
        let j_file = dir.join("j.dat");
        let s_file = dir.join("s.dat");
        std::fs::write(&c_file, "1 1\n0.5 1.0\n").unwrap();
        std::fs::write(&j_file, "1\n0.5 1.0e17\n").unwrap();
        std::fs::write(&s_file, "1\n0.5 1.0e9\n").unwrap();

        let r_ok = zams_report(
            &[
                ("relax_initial_composition", ".true."),
                ("relax_composition_filename", "'comp.dat'"),
                ("relax_initial_angular_momentum", ".true."),
                ("relax_angular_momentum_filename", "'j.dat'"),
                ("relax_initial_entropy", ".true."),
                ("relax_entropy_filename", "'s.dat'"),
            ],
            &[],
        );
        let pr = parse_initial_profile_relaxes(&dir, &r_ok).unwrap();
        let rc = pr.composition.expect("composition");
        assert_eq!(rc.num_steps, 100);
        assert_eq!(rc.timescale_s, -1.0);
        let rj = pr.angular_momentum.expect("angular_momentum");
        assert_eq!(rj.timescale_yr, 1.0e-10);
        assert_eq!(rj.max_dt_yr, 1.0e-9);
        assert_eq!(rj.num_timescales, 1000.0);
        assert_eq!(rj.max_steps, 1000);
        assert!(rj.constant_omega_center);
        let re = pr.entropy.expect("entropy");
        assert_eq!(re.timescale_yr, 1.0e-9);
        assert_eq!(re.max_dt_yr, 1.0e-9);
        assert_eq!(re.num_timescales, 100.0);
        assert_eq!(re.max_steps, 1000);

        let r_miss = zams_report(
            &[
                ("relax_initial_entropy", ".true."),
                ("relax_entropy_filename", "'missing.dat'"),
            ],
            &[],
        );
        assert!(parse_initial_profile_relaxes(&dir, &r_miss)
            .unwrap_err()
            .contains("missing.dat"));

        let r_bad_tau = zams_report(
            &[
                ("relax_initial_angular_momentum", ".true."),
                ("relax_angular_momentum_filename", "'j.dat'"),
                ("timescale_for_relax_angular_momentum", "-1d-9"),
            ],
            &[],
        );
        assert!(parse_initial_profile_relaxes(&dir, &r_bad_tau)
            .unwrap_err()
            .contains("timescale_for_relax_angular_momentum"));

        let r_bad_steps = zams_report(
            &[
                ("relax_initial_composition", ".true."),
                ("relax_composition_filename", "'comp.dat'"),
                ("timescale_for_relax_composition", "-1d0"),
                ("num_steps_to_relax_composition", "0"),
            ],
            &[],
        );
        assert!(parse_initial_profile_relaxes(&dir, &r_bad_steps)
            .unwrap_err()
            .contains("num_steps_to_relax_composition"));

        let _ = std::fs::remove_file(&c_file);
        let _ = std::fs::remove_file(&j_file);
        let _ = std::fs::remove_file(&s_file);
        let _ = std::fs::remove_dir(&dir);
    }
}
