// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate live `from_file` asteroseismic driver (`#1472`).
//!
//! Reads `inlist_astero_search_controls` and `filename_for_parameters` via
//! `spyres-astero`, reads the star header inlist via
//! `spyres-next-lab::intake`, evolves each trial from a clean cloned
//! [`StarConfig`] and fresh starting model (`#1457(c)`), computes
//! `GyreModel120` -> `NextGyre::freqs`, evaluates `chi2` via
//! `spyres-astero`, writes `from_file_results.data`, and logs both the case's
//! own stop & check AND best `chi2`/parameters vs a MESA reference row
//! (`#1457(b)`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spyres_astero::eval::mode_scan::{
    apply_surface_corr, match_osc_results_with_alt, scan_bounds_from_targets,
};
use spyres_astero::eval::sample::AsteroSampleResult;
use spyres_astero::eval::surface_corr::{
    eval_combined_corr, eval_cubic_corr, eval_power_law_corr, eval_sonoi_corr,
    interpolate_l0_inertia, try_eval_kjeldsen_corr,
};
use spyres_astero::inlist::controls::{AsteroParamSet, AsteroSearchControls};
use spyres_astero::pulse::gyre_support::OscResult;
use spyres_astero::search::sample_io::save_sample_results_to_file;
use spyres_math::{pow, pow3, powm1};
use spyres_next_eos::FastEos;
use spyres_next_lab::intake::extras::extras_digest;
use spyres_next_lab::intake::levels::{
    append_intake_lines, declare_command_for, emit_intake_warnings_stderr,
    format_declaration_line, judge_replacements_for_header,
    load_case_replacement_declaration, policy_from_env, scan_extra_groups,
    Policy,
};
use spyres_next_lab::intake::start::build_and_relax_pre_ms;
use spyres_next_lab::intake::CaseConfig;
use spyres_next_num::Exact;
use spyres_next_star::consts::{M_SUN, YEAR};
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, StarHooks, StepAction,
};
use spyres_next_star::init_mod::{load_mod_file, read_mod_net_name};
use spyres_next_star::init_zams::load_zams_file;
use spyres_next_star::ledoux_term::composition_term;
use spyres_next_star::mlt::Convection;
use spyres_next_star::run::{
    evolve_hooked, render_history, HistoryRow, Micro, StepRecord,
};
use spyres_next_star::species::Species;
use spyres_next_star::write_mod::{write_mod_file, ModMeta, PrevModelFooter};
use spyres_next_star::StarConfig;

use crate::adapter::{
    parse_search_controls, read_parameter_table, AsteroObservables,
    CleanTrialRunner, ObservableOptions,
};
use crate::adipls::NextAdipls;
use crate::gyre::{build_gyre_model_for_star, GyreModel120, NextGyre};
use crate::sample::{
    compare_best_against_mesa, eval_next_astero_sample_with_nu_max_sun,
    eval_radial_chi2, MesaReferenceBest, SearchComparison,
};
use crate::search::{
    build_scan_grid_params, run_newuoa_search, run_simplex_search,
};

/// Execution mode associated with a verified `run_star_extras.f90` file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AsteroExtrasMode {
    /// Standard parameter search / `from_file` / `use_first_values`.
    Search,
    /// Single-star `astero_just_call_my_extras_check_model` checking radial
    /// mode `(l=0, order_to_match)` against `x_ctrl(1)` periodically and at
    /// end of run.
    ModeCheck {
        /// Radial order `n_pg` matched at end of run.
        order_to_match: i32,
        /// Accepted-step interval between periodic `l=0` checks.
        check_interval: u64,
        /// Allowed relative frequency error `|actual - expected| / expected`.
        rel_tol: f64,
    },
    /// Single-star `astero_just_call_my_extras_check_model` running an
    /// `l = 0..3` ADIPLS scan at end of run and verifying all 5 surface
    /// correction schemes against the reference `targets.inc` parameters.
    SurfaceEffects,
}

/// Declaration of one verified asteroseismology `src/run_star_extras.f90`
/// matched by `extras_digest` SHA-256 (0 extra history/profile columns).
#[derive(Debug, Clone, Copy)]
pub struct AsteroExtrasDeclaration {
    /// Lowercase hex SHA-256 digest returned by `intake::extras::extras_digest`.
    pub extras_sha256: &'static str,
    /// Parameter names handled by the file's `set_param` subroutine.
    pub set_params: &'static [&'static str],
    /// Constraint names handled directly by `set_constraint_value` (others
    /// fall back to history output).
    pub constraints: &'static [&'static str],
    /// Execution mode implemented by the matched extras file.
    pub mode: AsteroExtrasMode,
    /// Optional open interval `(lo, hi)` checked against `best_chi2` at end of
    /// a search run (`lo < best_chi2 < hi`).
    pub chi2_bounds: Option<(f64, f64)>,
}

static KNOWN_EXTRAS_DECLARATIONS: &[AsteroExtrasDeclaration] = &[
    // Standard 5-parameter astero extras (0 extra history/profile columns).
    AsteroExtrasDeclaration {
        extras_sha256:
            "c4d5d154311b758a3108f477d5891ec3d29674e40ead8592f55422a1b152a41d",
        set_params: &[
            "initial_mass",
            "initial_y",
            "initial_feh",
            "alpha",
            "f_ov",
        ],
        constraints: &["M_H", "surface_Z_div_X", "surface_He", "Rcz"],
        mode: AsteroExtrasMode::Search,
        chi2_bounds: Some((1.0, 15.0)),
    },
    // Extended 8-parameter astero extras (0 extra history/profile columns or
    // header items).
    AsteroExtrasDeclaration {
        extras_sha256:
            "fc363aee17b4ce771bf11603bf732ed09ca378fab648fa9475d10da6b5ca7776",
        set_params: &[
            "initial_mass",
            "initial_y",
            "initial_feh",
            "alpha",
            "f_ov",
            "semiconv",
            "thermohal",
            "diffusion",
        ],
        constraints: &["M_H", "surface_Z_div_X", "surface_He", "Rcz"],
        mode: AsteroExtrasMode::Search,
        chi2_bounds: None,
    },
    // Single-star GYRE mode-check extras (`l=0`, `n=4`, `x_ctrl(1)`, 3% tol,
    // periodic check every 50 steps; 0 extra history/profile columns).
    AsteroExtrasDeclaration {
        extras_sha256:
            "0618c3b92bb7422b8d4d5073a406acad3aef8ac55f396dfee201f1b11e614edb",
        set_params: &[],
        constraints: &[],
        mode: AsteroExtrasMode::ModeCheck {
            order_to_match: 4,
            check_interval: 50,
            rel_tol: 0.03,
        },
        chi2_bounds: None,
    },
    // Single-star ADIPLS mode-check extras (`l=0`, `n=4`, `x_ctrl(1)`, 3% tol,
    // periodic check every 50 steps; `my_other_adipls_mode_info` is print-only;
    // 0 extra history/profile columns).
    AsteroExtrasDeclaration {
        extras_sha256:
            "00b15d157800eedfcfe6c8bfb5ec0d4239de08e5a1d64f10a0731d795ffe9a72",
        set_params: &[],
        constraints: &[],
        mode: AsteroExtrasMode::ModeCheck {
            order_to_match: 4,
            check_interval: 50,
            rel_tol: 0.03,
        },
        chi2_bounds: None,
    },
    // Single-star surface-effects extras (`run_star_extras.f90` + `targets.inc`,
    // `l=0..3` ADIPLS scan at end of run, 5 correction fits; 0 extra columns).
    AsteroExtrasDeclaration {
        extras_sha256:
            "3818451b7d491bc17be3334e7a3774be3669233bdcfcfc1590628433ab8d783c",
        set_params: &[],
        constraints: &[],
        mode: AsteroExtrasMode::SurfaceEffects,
        chi2_bounds: None,
    },
    // Standard 5-parameter astero extras with `mv` output-file moves in
    // `extras_after_evolve` (0 extra history/profile columns or header items;
    // `extras_check_model` and `extras_finish_step` return `keep_going`).
    AsteroExtrasDeclaration {
        extras_sha256:
            "62069bb8748a502139525815096ef8189b0c9cc92b2f08fc597e6f4e5ba1805c",
        set_params: &[
            "initial_mass",
            "initial_y",
            "initial_feh",
            "alpha",
            "f_ov",
        ],
        constraints: &["M_H", "surface_Z_div_X", "surface_He", "Rcz"],
        mode: AsteroExtrasMode::Search,
        chi2_bounds: None,
    },
    // Standard 5-parameter astero extras with `mv` output-file moves in
    // `extras_after_evolve` (0 extra history/profile columns or header items;
    // `extras_check_model` and `extras_finish_step` return `keep_going`).
    AsteroExtrasDeclaration {
        extras_sha256:
            "05706e295ac22c31be4d92c69c0e3b1d682c67a9b5c78b6fa5a45992a58757ce",
        set_params: &[
            "initial_mass",
            "initial_y",
            "initial_feh",
            "alpha",
            "f_ov",
        ],
        constraints: &["M_H", "surface_Z_div_X", "surface_He", "Rcz"],
        mode: AsteroExtrasMode::Search,
        chi2_bounds: None,
    },
    // Standard 5-parameter astero extras calling only
    // `test_suite_after_evolve` (0 extra history/profile columns;
    // `extras_check_model` and `extras_finish_step` return `keep_going`).
    AsteroExtrasDeclaration {
        extras_sha256:
            "70ce40a20def4b67b22491b417585222f05cd8ac102ab95619e8033925051b3e",
        set_params: &[
            "initial_mass",
            "initial_y",
            "initial_feh",
            "alpha",
            "f_ov",
        ],
        constraints: &["M_H", "surface_Z_div_X", "surface_He", "Rcz"],
        mode: AsteroExtrasMode::Search,
        chi2_bounds: None,
    },
];

/// Verifies `case_dir`'s `src/run_star_extras.f90` (plus local `.inc` files)
/// against [`KNOWN_EXTRAS_DECLARATIONS`].
///
/// # Errors
/// Returns an error string when the extras file cannot be read or its SHA-256
/// digest is not recognized.
pub fn verify_astero_extras(
    case_dir: &std::path::Path,
) -> Result<&'static AsteroExtrasDeclaration, String> {
    let got = extras_digest(case_dir)?;
    KNOWN_EXTRAS_DECLARATIONS
        .iter()
        .find(|d| d.extras_sha256 == got)
        .ok_or_else(|| {
            format!(
                "unsupported run_star_extras.f90 sha256 '{got}' in {}",
                case_dir.display()
            )
        })
}

/// Validates that every named parameter in `ctrl` is accepted by both the
/// matched extras file's `set_param` and [`crate::search::try_set_param_by_name`].
///
/// # Errors
/// Returns an error string on any unmapped parameter name.
pub fn validate_param_names(
    ctrl: &AsteroSearchControls,
    allowed: &[&str],
) -> Result<(), String> {
    let (names, _) = crate::controls_ext::extract_params(ctrl);
    let mut probe = ctrl.first_params();
    for raw in &names {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        let low = name.to_ascii_lowercase();
        if !allowed.iter().any(|a| a.eq_ignore_ascii_case(&low)) {
            return Err(format!(
                "unsupported parameter '{name}' for this run_star_extras.f90 \
                 set_param"
            ));
        }
        crate::search::try_set_param_by_name(&mut probe, name, 0.0)?;
    }
    Ok(())
}

/// Builds warning lines for included constraint slots with positive `sigma`
/// and a blank `constraint_name`, matching MESA's `0.0` default value.
fn unnamed_constraint_warnings(ctrl: &AsteroSearchControls) -> Vec<String> {
    let (names, items) = crate::controls_ext::extract_constraints(ctrl);
    let mut warnings = Vec::new();
    for (i, c) in items.iter().enumerate() {
        if c.include && c.sigma > 0.0 && names[i].trim().is_empty() {
            warnings.push(format!(
                "constraint {} has a target but no name: its value is taken \
                 as 0, as MESA does",
                i + 1
            ));
        }
    }
    warnings
}

static MODE_CHECK_CONTROLS: &[ControlDecl] = &[ControlDecl {
    name: "x_ctrl(1)",
    usage: ControlUse::Hook("target radial-mode frequency (uHz)"),
    reads: "src/run_star_extras.f90",
}];

fn hook_declaration_for(extras_decl: &AsteroExtrasDeclaration) -> Declaration {
    let controls = match extras_decl.mode {
        AsteroExtrasMode::ModeCheck { .. } => MODE_CHECK_CONTROLS,
        AsteroExtrasMode::Search | AsteroExtrasMode::SurfaceEffects => &[],
    };
    Declaration {
        extras_sha256: extras_decl.extras_sha256,
        controls,
        not_written: &[],
        redo_or_retry: &[],
        redo: &[],
        other_hooks: &[],
    }
}

fn allow_missing_from_env() -> Vec<String> {
    std::env::var("STAR_ALLOW_MISSING")
        .ok()
        .map(|v| {
            v.split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Fixed intake and stderr line documenting that star fits do not enable the
/// core-edge scheme.
const CORE_EDGE_NOTE: &str = "core edge: where it applies (unified defaults)";

/// Exact [`StarConfig`] and driver capability flags handed to one astero
/// trial star.
#[derive(Debug, Clone)]
pub struct AsteroTrialConfigPrep {
    /// Trial configuration produced by `apply_param_set_to_config`.
    pub cfg: StarConfig,
    /// Whether the astero driver populates and follows `auto_extend_net`.
    pub extend_net_wired: bool,
}

/// Applies `params` and `ctrl` onto `case.config` using the exact path the
/// astero driver runs for each trial, without building microphysics or
/// evolving the star.
#[must_use]
pub fn prepare_astero_trial_config(
    case: &CaseConfig,
    params: &AsteroParamSet,
    ctrl: &AsteroSearchControls,
) -> AsteroTrialConfigPrep {
    AsteroTrialConfigPrep {
        cfg: crate::adapter::apply_param_set_to_config(
            &case.config,
            params,
            ctrl,
        ),
        extend_net_wired: true,
    }
}

fn resolve_header_path(opts: &AsteroRunOptions) -> PathBuf {
    if opts.header_inlist.is_absolute() {
        opts.header_inlist.clone()
    } else {
        opts.case_dir.join(&opts.header_inlist)
    }
}

/// Checks `&astero_search_controls` (and any `&binary_*` group) across
/// `case_dir/inlist_astero_search_controls`, `case_dir/inlist`, and `header`
/// (including `read_extra_*_inlist` chains) against `policy` and any
/// generated per-case replacement declaration.
///
/// # Errors
/// Returns formatted `ERROR [CFG_REPLACEMENT_*]` lines when any un-bypassed
/// replacement or stale declaration error is present.
pub fn check_astero_intake(
    case_dir: &Path,
    header: &Path,
    policy: &Policy,
) -> Result<Vec<String>, String> {
    let decl = load_case_replacement_declaration(header)?;
    let search_inlist = case_dir.join("inlist_astero_search_controls");
    let main_inlist = case_dir.join("inlist");
    let mut files: Vec<PathBuf> = Vec::with_capacity(3);
    for cand in [search_inlist, main_inlist, header.to_path_buf()] {
        if cand.is_file() && !files.iter().any(|p| p == &cand) {
            files.push(cand);
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut warnings = Vec::new();
    let mut errors = Vec::new();
    for file in &files {
        let header_name = file
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        let mut unique_findings = Vec::new();
        for f in scan_extra_groups(file) {
            let key = (
                f.group,
                f.name.clone(),
                f.old_loc.clone(),
                f.new_loc.clone(),
            );
            if seen.insert(key) {
                unique_findings.push(f);
            }
        }
        let (w, e) = judge_replacements_for_header(
            header_name,
            &unique_findings,
            policy,
            decl.as_ref(),
        );
        warnings.extend(w);
        errors.extend(e);
    }
    if !errors.is_empty() {
        let cmd = declare_command_for(header);
        return Err(format!(
            "undeclared replacement(s) (run `{cmd}`, accept finding_id, or pass STAR_LIVE_DANGEROUSLY=1):\n{}",
            errors.join("\n")
        ));
    }
    Ok(warnings)
}

/// Formats and writes `out_dir/run.txt` for an astero run, including any
/// `live_dangerously` banner and intake `WARNING` lines.
///
/// # Errors
/// Propagates directory creation or file write errors.
#[allow(clippy::too_many_arguments)]
pub fn write_astero_run_txt(
    out_dir: &Path,
    search_type: &str,
    trials: usize,
    total_steps: u64,
    total_retries: u64,
    stop_summary: &str,
    output_path: &Path,
    policy: &Policy,
    warnings: &[String],
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating out dir: {e}"))?;
    let mut txt = String::new();
    let _ = writeln!(txt, "mode: astero ({search_type})");
    let _ = writeln!(txt, "trials: {trials}");
    let _ = writeln!(txt, "total_steps: {total_steps}");
    let _ = writeln!(txt, "total_retries: {total_retries}");
    let _ = writeln!(txt, "stops: {stop_summary}");
    let _ = writeln!(txt, "output: {}", output_path.display());
    append_intake_lines(&mut txt, policy, warnings);
    let path = out_dir.join("run.txt");
    std::fs::write(&path, &txt)
        .map_err(|e| format!("failed writing {}: {e}", path.display()))?;
    Ok(path)
}

fn append_astero_decl_line(run_txt: &Path, header: &Path) {
    if let Ok(Some(decl)) = load_case_replacement_declaration(header) {
        if let Ok(mut txt) = std::fs::read_to_string(run_txt) {
            let _ = writeln!(txt, "{}", format_declaration_line(&decl));
            let _ = std::fs::write(run_txt, txt);
        }
    }
}

fn append_astero_star_switches_line(
    run_txt: &Path,
    line: &str,
) -> Result<(), String> {
    let mut txt = std::fs::read_to_string(run_txt)
        .map_err(|e| format!("reading {}: {e}", run_txt.display()))?;
    let _ = writeln!(txt, "{line}");
    std::fs::write(run_txt, txt)
        .map_err(|e| format!("writing {}: {e}", run_txt.display()))?;
    Ok(())
}

fn format_astero_star_switches(
    cfg: &StarConfig,
    core_edge_use: Option<&str>,
    accuracy_report: Option<&spyres_next_star::accuracy::AccuracyReport>,
) -> String {
    spyres_next_lab::star_run::format_unified_star_run_txt_lines(
        spyres_next_lab::star_run::StarRunnerKind::Astero,
        cfg,
        core_edge_use,
        accuracy_report,
    )
    .join("\n")
}

fn append_astero_star_switches(
    run_txt: &Path,
    cfg: &StarConfig,
    core_edge_use: Option<&str>,
    accuracy_report: Option<&spyres_next_star::accuracy::AccuracyReport>,
) -> Result<(), String> {
    let line = format_astero_star_switches(cfg, core_edge_use, accuracy_report);
    append_astero_star_switches_line(run_txt, &line)
}

/// Returns every requested `&astero_search_controls` output or trace flag that
/// `spyres-next-astero` does not write (`#2432`), so `run.txt` names them
/// explicitly instead of leaving them silently inactive.
#[must_use]
pub fn astero_not_written_outputs(
    ctrl: &AsteroSearchControls,
) -> Vec<&'static str> {
    let mut out = Vec::new();
    let flags: [(&'static str, bool); 16] = [
        (
            "write_best_model_data_for_each_sample",
            ctrl.write_best_model_data_for_each_sample,
        ),
        (
            "write_fgong_for_each_model",
            ctrl.write_fgong_for_each_model,
        ),
        (
            "write_fgong_for_best_model",
            ctrl.write_fgong_for_best_model,
        ),
        ("write_gyre_for_each_model", ctrl.write_gyre_for_each_model),
        ("write_gyre_for_best_model", ctrl.write_gyre_for_best_model),
        (
            "write_profile_for_best_model",
            ctrl.write_profile_for_best_model,
        ),
        ("save_model_for_best_model", ctrl.save_model_for_best_model),
        (
            "save_next_best_at_higher_frequency",
            ctrl.save_next_best_at_higher_frequency,
        ),
        (
            "save_next_best_at_lower_frequency",
            ctrl.save_next_best_at_lower_frequency,
        ),
        ("trace_limits", ctrl.trace_limits),
        (
            "trace_time_in_oscillation_code",
            ctrl.trace_time_in_oscillation_code,
        ),
        (
            "trace_chi2_seismo_delta_nu_info",
            ctrl.trace_chi2_seismo_delta_nu_info,
        ),
        (
            "trace_chi2_seismo_nu_max_info",
            ctrl.trace_chi2_seismo_nu_max_info,
        ),
        (
            "trace_chi2_seismo_ratios_info",
            ctrl.trace_chi2_seismo_ratios_info,
        ),
        (
            "trace_chi2_seismo_frequencies_info",
            ctrl.trace_chi2_seismo_frequencies_info,
        ),
        ("trace_chi2_spectro_info", ctrl.trace_chi2_spectro_info),
    ];
    let any_file_out = flags[..7].iter().any(|(_, on)| *on);
    let dir = ctrl.astero_results_directory.trim();
    if !dir.is_empty() && (any_file_out || !dir.eq_ignore_ascii_case("outputs"))
    {
        out.push("astero_results_directory");
    }
    for (name, on) in flags {
        if on {
            out.push(name);
        }
    }
    out
}

/// Formats the `run.txt` line naming requested `&astero_search_controls`
/// output/trace flags that are not written (`#2432`).
#[must_use]
pub fn format_astero_not_written_outputs(
    ctrl: &AsteroSearchControls,
) -> String {
    let keys = astero_not_written_outputs(ctrl);
    if keys.is_empty() {
        "astero_not_written_outputs: none".to_owned()
    } else {
        format!(
            "astero_not_written_outputs: {} (not written)",
            keys.join(", ")
        )
    }
}

/// Appends [`format_astero_not_written_outputs`] to `run_txt`.
///
/// # Errors
/// Propagates file read/write errors on `run_txt`.
pub fn append_astero_not_written_outputs(
    run_txt: &Path,
    ctrl: &AsteroSearchControls,
) -> Result<(), String> {
    append_astero_star_switches_line(
        run_txt,
        &format_astero_not_written_outputs(ctrl),
    )
}

fn read_and_judge_star_config(
    opts: &AsteroRunOptions,
    ctrl: &AsteroSearchControls,
    extras_decl: &'static AsteroExtrasDeclaration,
    policy: &Policy,
) -> Result<
    (
        CaseConfig,
        Vec<String>,
        spyres_next_lab::star_run::AppliedStarDefaults,
    ),
    String,
> {
    let owned = spyres_next_lab::star_run::process_star_env_pairs()?;
    let pairs: Vec<(&str, &str)> = owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    read_and_judge_star_config_with_pairs(
        opts,
        ctrl,
        extras_decl,
        policy,
        &pairs,
    )
}

fn reload_end_micro_if_extended(
    cfg: &StarConfig,
    micro: &Micro,
    species: &Species,
    fast_eos: &Arc<FastEos>,
    net_changes: &[spyres_next_star::extend_net::NetChange],
) -> Result<(StarConfig, Micro, Species, Arc<FastEos>), String> {
    let Some(last) = net_changes.last() else {
        return Ok((
            cfg.clone(),
            micro.clone(),
            species.clone(),
            Arc::clone(fast_eos),
        ));
    };
    let mut end_cfg = cfg.clone();
    end_cfg.set_network(&last.to);
    let end_micro = Micro::new(&end_cfg)
        .map_err(|e| format!("extended micro init: {e}"))?;
    let end_species = (*end_micro.net.species).clone();
    let end_fast_eos = Arc::new(
        FastEos::with_config(
            end_micro.eos.chem_id().to_vec(),
            *end_micro.eos.eos_config(),
        )
        .map_err(|e| format!("extended FastEos init: {e}"))?,
    );
    Ok((end_cfg, end_micro, end_species, end_fast_eos))
}

fn read_and_judge_star_config_with_pairs(
    opts: &AsteroRunOptions,
    ctrl: &AsteroSearchControls,
    extras_decl: &'static AsteroExtrasDeclaration,
    policy: &Policy,
    pairs: &[(&str, &str)],
) -> Result<
    (
        CaseConfig,
        Vec<String>,
        spyres_next_lab::star_run::AppliedStarDefaults,
    ),
    String,
> {
    let allow: Vec<String> = allow_missing_from_env()
        .into_iter()
        .filter(|s| !s.to_ascii_uppercase().starts_with("CFG_"))
        .collect();
    let header = resolve_header_path(opts);
    let mut case_cfg = CaseConfig::read(&header, &opts.mesa_dir)
        .map_err(|e| format!("failed reading star inlists: {e}"))?;
    let has_extras_line = case_cfg.report.lines.iter().any(|l| {
        l.group == "extras" && l.name == spyres_next_lab::intake::extras::LINE
    });
    if has_extras_line {
        case_cfg
            .apply_declaration(&hook_declaration_for(extras_decl))
            .map_err(|e| format!("failed applying extras declaration: {e}"))?;
    }
    let _ = write_astero_intake_with_star_report(
        &opts.out_dir,
        ctrl,
        extras_decl.extras_sha256,
        &case_cfg.report.full(),
    )?;
    eprintln!("star intake: {}", case_cfg.report.summary());
    eprintln!("{CORE_EDGE_NOTE}");
    let mut judged = case_cfg
        .judge_with_policy(&allow, policy)
        .map_err(|e| format!("star intake refused controls: {e}"))?;
    let mut cfg = judged.config.clone();
    let applied = spyres_next_lab::star_run::apply_unified_star_defaults_pairs(
        Some(&mut judged),
        pairs,
        &mut cfg,
        spyres_next_lab::star_run::StarRunnerKind::Astero,
        true,
    )
    .map_err(|e| format!("astero unified star defaults: {e}"))?;
    let init_z = report_value(&judged, "controls", "initial_z")
        .and_then(parse_fortran_real)
        .unwrap_or(cfg.zbase);
    cfg.extend_net = judged
        .extend_net(init_z)
        .map_err(|e| format!("astero auto_extend_net: {e}"))?;
    judged.config = cfg;
    let warnings = judged.report.warnings.clone();
    Ok((judged, warnings, applied))
}

/// Writes `out_dir/intake.txt` documenting the matched extras digest and all
/// un-written `&astero_search_controls` output and trace keys once as
/// `"not written"`.
///
/// # Errors
/// Propagates directory creation or file write errors.
pub fn write_astero_intake(
    out_dir: &std::path::Path,
    ctrl: &AsteroSearchControls,
    extras_sha: &str,
) -> Result<PathBuf, String> {
    write_astero_intake_with_star_report(out_dir, ctrl, extras_sha, "")
}

/// Writes `out_dir/intake.txt` including the full star-inlist classification
/// report from [`CaseConfig::report`] alongside the astero extras digest,
/// un-written astero output/trace keys, and unnamed-constraint warnings.
///
/// # Errors
/// Propagates directory creation or file write errors.
pub fn write_astero_intake_with_star_report(
    out_dir: &std::path::Path,
    ctrl: &AsteroSearchControls,
    extras_sha: &str,
    star_report: &str,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating out dir: {e}"))?;
    let path = out_dir.join("intake.txt");
    let mut buf = String::new();
    if !star_report.is_empty() {
        buf.push_str(star_report);
        if !star_report.ends_with('\n') {
            buf.push('\n');
        }
        buf.push_str("\n# astero intake\n");
    }
    buf.push_str(&format!("extras_sha256: {extras_sha}\n"));
    buf.push_str(&format!("{CORE_EDGE_NOTE}\n"));
    let not_written = [
        "astero_results_directory",
        "write_best_model_data_for_each_sample",
        "sample_results_prefix",
        "sample_results_postfix",
        "num_digits",
        "model_num_digits",
        "write_fgong_for_each_model",
        "fgong_prefix",
        "fgong_postfix",
        "write_fgong_for_best_model",
        "best_model_fgong_filename",
        "write_gyre_for_each_model",
        "gyre_prefix",
        "gyre_postfix",
        "write_gyre_for_best_model",
        "best_model_gyre_filename",
        "write_profile_for_best_model",
        "best_model_profile_filename",
        "save_model_for_best_model",
        "best_model_save_model_filename",
        "save_next_best_at_higher_frequency",
        "save_next_best_at_lower_frequency",
        "last_model_save_info_filename",
        "save_controls_filename",
        "save_mode_filename",
        "el_to_save",
        "em_to_save",
        "order_to_save",
        "trace_limits",
        "trace_time_in_oscillation_code",
        "trace_chi2_seismo_delta_nu_info",
        "trace_chi2_seismo_nu_max_info",
        "trace_chi2_seismo_ratios_info",
        "trace_chi2_seismo_frequencies_info",
        "trace_chi2_spectro_info",
    ];
    for key in not_written {
        buf.push_str(&format!("{key}: not written\n"));
    }
    for msg in unnamed_constraint_warnings(ctrl) {
        eprintln!("{msg}");
        buf.push_str(&format!("{msg}\n"));
    }
    std::fs::write(&path, buf)
        .map_err(|e| format!("failed writing {}: {e}", path.display()))?;
    Ok(path)
}

static EMPTY_DECL: Declaration = Declaration {
    extras_sha256: "",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// Result of evaluating the `astero` age, pre-screen, and `chi2` stopping
/// limits on one step.
#[derive(Debug, Clone, PartialEq)]
pub enum StepCheckOutcome {
    /// Continue evolving; model was skipped by age/`Lnuc/L`/pre-screen limits.
    Skip,
    /// Continue evolving after updating `best_sample` with `sample_chi2`.
    KeepGoing {
        /// Evaluated sample `chi2`.
        sample_chi2: f64,
    },
    /// Terminate the trial track cleanly (e.g. `"xtra1"`).
    Terminate {
        /// Termination code / reason string.
        reason: String,
    },
}

/// Specification for matching one expected oscillation mode frequency at the
/// end of a run (equivalent to `get_gyre_frequency_info` /
/// `get_adipls_frequency_info` checks driven by `x_ctrl(1)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreqCheckSpec {
    /// Spherical degree `l` to match.
    pub el: i32,
    /// Radial order `n_pg` to match.
    pub order: i32,
    /// Expected cyclic frequency (`uHz`).
    pub expected_freq_uhz: f64,
    /// Allowed relative tolerance `|actual - expected| < expected * rel_tol`.
    pub rel_tol: f64,
}

/// Outcome of [`verify_expected_mode`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreqCheckResult {
    /// Whether the target mode was found within `spec.rel_tol`.
    pub ok: bool,
    /// Actual cyclic frequency (`uHz`) when the mode order was found.
    pub actual_freq_uhz: Option<f64>,
    /// Expected cyclic frequency (`uHz`).
    pub expected_freq_uhz: f64,
    /// Relative error `|actual - expected| / expected` when found.
    pub rel_err: Option<f64>,
}

/// Checks whether `modes` contains `(spec.el, spec.order)` within
/// `spec.rel_tol` of `spec.expected_freq_uhz`.
#[must_use]
pub fn verify_expected_mode(
    modes: &[spyres_astero::pulse::gyre_support::OscResult],
    spec: &FreqCheckSpec,
) -> FreqCheckResult {
    for m in modes {
        if m.el == spec.el && m.order == spec.order {
            let rel_err = (m.cyclic_freq - spec.expected_freq_uhz).abs()
                / spec.expected_freq_uhz.max(1.0e-99);
            return FreqCheckResult {
                ok: spec.expected_freq_uhz > 0.0
                    && (m.cyclic_freq - spec.expected_freq_uhz).abs()
                        < spec.expected_freq_uhz * spec.rel_tol,
                actual_freq_uhz: Some(m.cyclic_freq),
                expected_freq_uhz: spec.expected_freq_uhz,
                rel_err: Some(rel_err),
            };
        }
    }
    FreqCheckResult {
        ok: false,
        actual_freq_uhz: None,
        expected_freq_uhz: spec.expected_freq_uhz,
        rel_err: None,
    }
}

/// Per-trial options for [`run_from_file_case`].
#[derive(Debug, Clone)]
pub struct AsteroRunOptions {
    /// Directory containing `inlist_astero_search_controls`, `gyre.in`,
    /// `parameters.txt`, and the star inlists.
    pub case_dir: PathBuf,
    /// Header inlist filename relative to `case_dir` (or absolute path).
    pub header_inlist: PathBuf,
    /// MESA installation / test-inputs directory for defaults & `GYRE_DIR`.
    pub mesa_dir: PathBuf,
    /// Output directory where `from_file_results.data` is written.
    pub out_dir: PathBuf,
    /// Maximum evolution steps per trial star.
    pub max_steps_per_trial: u64,
    /// Optional MESA reference best-fit row for `#1457(b)` comparison logging.
    pub mesa_ref: Option<MesaReferenceBest>,
    /// Override `min_magnitude_brunt_B` (MESA default `0.0`).
    pub min_magnitude_brunt_b: f64,
    /// Override `brunt_N2_coefficient` (MESA default `1.0`).
    pub brunt_n2_coefficient: f64,
    /// Optional surface `tau` tuple `(tau_factor, tau_base)`.
    pub tau: (f64, f64),
    /// Optional expected-mode frequency check run at the end of a trial.
    pub freq_check: Option<FreqCheckSpec>,
}

/// Summary returned by [`run_from_file_case`].
#[derive(Debug, Clone)]
pub struct AsteroRunReport {
    /// Best sample recorded for each evaluated parameter row.
    pub samples: Vec<AsteroSampleResult>,
    /// Dual acceptance summary (`#1457(b)`).
    pub comparison: SearchComparison,
    /// Sum of accepted evolution steps across all trials.
    pub total_steps: u64,
    /// Sum of failed/retried solves across all trials.
    pub total_retries: u64,
    /// Accepted steps per trial.
    pub per_trial_steps: Vec<u64>,
    /// Retries per trial.
    pub per_trial_retries: Vec<u64>,
    /// Termination reason per trial.
    pub per_trial_stops: Vec<String>,
    /// Written sample results table path.
    pub output_path: PathBuf,
    /// Outcome of optional expected-mode check (`--check-freq-*`).
    pub freq_check_result: Option<FreqCheckResult>,
}

/// Updates `best_chi2`, `consecutive_too_big`, and `next_max_dt_yr` for one
/// evaluated seismic sample, honoring `chi2_radial_limit` before updating
/// best-sample state and counting `check_too_many_bad` (`extras_support.f90:
/// 323-339, 485-503`) once a best sample has been recorded.
#[must_use]
pub fn evaluate_sample_with_radial_limit(
    ctrl: &AsteroSearchControls,
    age_yr: f64,
    sample_chi2: f64,
    sample_chi2_radial: f64,
    best_chi2: &mut f64,
    consecutive_too_big: &mut usize,
    next_max_dt_yr: &mut Option<f64>,
) -> StepCheckOutcome {
    // `extras_support.f90:590-596`: radial-limit skip applies only when at
    // least one non-radial mode (`l = 1, 2, 3`) is requested.
    let has_non_radial = ctrl.nl[1] > 0 || ctrl.nl[2] > 0 || ctrl.nl[3] > 0;
    if has_non_radial
        && ctrl.chi2_radial_limit > 0.0
        && sample_chi2_radial > ctrl.chi2_radial_limit
    {
        *next_max_dt_yr = (ctrl.max_yrs_dt_when_warm > 0.0)
            .then_some(ctrl.max_yrs_dt_when_warm)
            .or_else(|| {
                (ctrl.max_yrs_dt_when_cold > 0.0)
                    .then_some(ctrl.max_yrs_dt_when_cold)
            });
        if *best_chi2 < 1.0e90 {
            *consecutive_too_big += 1;
            if ctrl.limit_num_chi2_too_big > 0
                && *consecutive_too_big > ctrl.limit_num_chi2_too_big
            {
                return StepCheckOutcome::Terminate {
                    reason: "xtra1".to_owned(),
                };
            }
        } else {
            *consecutive_too_big = 0;
        }
        return StepCheckOutcome::Skip;
    }
    *next_max_dt_yr =
        astero_max_years_for_timestep(ctrl, true, Some(sample_chi2));
    evaluate_search_limits(
        ctrl,
        age_yr,
        sample_chi2,
        best_chi2,
        consecutive_too_big,
    )
}

/// Computes MESA's `max_years_for_timestep` cap for the next step from
/// `astero_search_controls` (`astero/private/extras_support.f90:149, 300,
/// 313, 447-480`): starts from `max_yrs_dt_when_cold`, applies
/// `max_yrs_dt_when_warm` then `max_yrs_dt_when_hot` when inside the
/// spectroscopic and `delta_nu` box, and applies the tightest matching
/// `max_yrs_dt_chi2_{small,smaller,smallest}_limit` when `last_chi2` is given.
#[must_use]
pub fn astero_max_years_for_timestep(
    ctrl: &AsteroSearchControls,
    in_warm_hot_box: bool,
    last_chi2: Option<f64>,
) -> Option<f64> {
    let mut cap =
        (ctrl.max_yrs_dt_when_cold > 0.0).then_some(ctrl.max_yrs_dt_when_cold);
    if in_warm_hot_box {
        if ctrl.max_yrs_dt_when_warm > 0.0 {
            cap = Some(ctrl.max_yrs_dt_when_warm);
        }
        if ctrl.max_yrs_dt_when_hot > 0.0 {
            cap = Some(ctrl.max_yrs_dt_when_hot);
        }
    }
    if let Some(chi2) = last_chi2 {
        if chi2 <= ctrl.chi2_limit_for_smallest_timesteps
            && ctrl.max_yrs_dt_chi2_smallest_limit > 0.0
        {
            cap = Some(ctrl.max_yrs_dt_chi2_smallest_limit);
        } else if chi2 <= ctrl.chi2_limit_for_smaller_timesteps
            && ctrl.max_yrs_dt_chi2_smaller_limit > 0.0
        {
            cap = Some(ctrl.max_yrs_dt_chi2_smaller_limit);
        } else if chi2 <= ctrl.chi2_limit_for_small_timesteps
            && ctrl.max_yrs_dt_chi2_small_limit > 0.0
        {
            cap = Some(ctrl.max_yrs_dt_chi2_small_limit);
        }
    }
    cap
}

/// Checks MESA's hard `delta_nu` and spectroscopic constraint sigma-limit
/// terminations (`astero/private/extras_support.f90:627-656`).
#[must_use]
pub fn check_sigmas_limits(
    ctrl: &AsteroSearchControls,
    obs: &AsteroObservables,
    constraint_values: &[f64],
) -> Option<String> {
    let c_dnu = ctrl.sigmas_coeff_for_delta_nu_limit;
    if c_dnu != 0.0 && ctrl.delta_nu_sigma > 0.0 && ctrl.delta_nu > 0.0 {
        let limit = ctrl.delta_nu + ctrl.delta_nu_sigma * c_dnu;
        if (c_dnu > 0.0 && obs.delta_nu_uhz > limit)
            || (c_dnu < 0.0 && obs.delta_nu_uhz < limit)
        {
            return Some("delta_nu_limit".to_owned());
        }
    }
    let (_, indexed_constraints) =
        crate::controls_ext::extract_constraints(ctrl);
    for (i, c) in indexed_constraints.iter().enumerate() {
        if c.sigmas_coeff != 0.0 && c.sigma > 0.0 {
            if let Some(&val) = constraint_values.get(i) {
                if val.is_finite() {
                    let limit = c.target + c.sigma * c.sigmas_coeff;
                    if (c.sigmas_coeff > 0.0 && val > limit)
                        || (c.sigmas_coeff < 0.0 && val < limit)
                    {
                        return Some(format!("constraint_limit({})", i + 1));
                    }
                }
            }
        }
    }
    None
}

/// Validates that no unsupported `&astero_search_controls` key is set to a
/// non-default value that `spyres-next-astero` would otherwise ignore.
///
/// # Errors
/// Returns a descriptive error naming the unsupported control key.
pub fn validate_supported_controls(
    ctrl: &AsteroSearchControls,
) -> Result<(), String> {
    if ctrl.eval_chi2_at_target_age_only
        && (ctrl.num_smaller_steps_before_age_target == 0
            || ctrl.dt_for_smaller_steps_before_age_target <= 0.0
            || !ctrl.age_target.is_finite()
            || ctrl.age_target <= 0.0)
    {
        return Err("eval_chi2_at_target_age_only requires finite positive \
             age_target, num_smaller_steps_before_age_target, and \
             dt_for_smaller_steps_before_age_target"
            .to_owned());
    }
    if ctrl.include_age_in_chi2_spectro
        && ctrl.num_smaller_steps_before_age_target > 0
        && ctrl.dt_for_smaller_steps_before_age_target > 0.0
    {
        return Err("unsupported astero_search_controls key: \
             dt_for_smaller_steps_before_age_target / \
             num_smaller_steps_before_age_target"
            .to_owned());
    }
    if ctrl.restart_scan_grid_from_file {
        return Err("unsupported astero_search_controls key: \
             restart_scan_grid_from_file = .true."
            .to_owned());
    }
    if ctrl.restart_simplex_from_file {
        return Err("unsupported astero_search_controls key: \
             restart_simplex_from_file = .true."
            .to_owned());
    }
    if ctrl.gyre_non_ad {
        return Err(
            "unsupported astero_search_controls key: gyre_non_ad = .true."
                .to_owned(),
        );
    }
    let search_type = ctrl.search_type.trim().to_ascii_lowercase();
    if search_type == "simplex" {
        if ctrl.simplex_alpha != 1.0 {
            return Err(
                "unsupported astero_search_controls key: simplex_alpha != 1.0"
                    .to_owned(),
            );
        }
        if ctrl.simplex_beta != 2.0 {
            return Err(
                "unsupported astero_search_controls key: simplex_beta != 2.0"
                    .to_owned(),
            );
        }
        if ctrl.simplex_gamma != 0.5 {
            return Err(
                "unsupported astero_search_controls key: simplex_gamma != 0.5"
                    .to_owned(),
            );
        }
        if ctrl.simplex_delta != 0.5 {
            return Err(
                "unsupported astero_search_controls key: simplex_delta != 0.5"
                    .to_owned(),
            );
        }
        if ctrl.simplex_itermax == 0 {
            return Err("invalid astero_search_controls key: \
                 simplex_itermax must be >= 1"
                .to_owned());
        }
        if i32::try_from(ctrl.simplex_itermax).is_err() {
            return Err(format!(
                "invalid astero_search_controls key: simplex_itermax = {} \
                 does not fit i32",
                ctrl.simplex_itermax
            ));
        }
    }
    if search_type != "use_first_values" {
        if ctrl.avg_age_sigma_limit < 9999.0 {
            return Err("unsupported astero_search_controls key: \
                 avg_age_sigma_limit < 9999"
                .to_owned());
        }
        if ctrl.avg_model_number_sigma_limit < 9999.0 {
            return Err("unsupported astero_search_controls key: \
                 avg_model_number_sigma_limit < 9999"
                .to_owned());
        }
        if ctrl.min_num_samples_for_avg != 2
            && ctrl.min_num_samples_for_avg < 9999
        {
            return Err(format!(
                "unsupported astero_search_controls key: \
                 min_num_samples_for_avg = {} (only MESA default 2 or \
                 disabled >= 9999 is supported)",
                ctrl.min_num_samples_for_avg
            ));
        }
        if ctrl.max_num_samples_for_avg != 10
            && ctrl.max_num_samples_for_avg < 9999
        {
            return Err(format!(
                "unsupported astero_search_controls key: \
                 max_num_samples_for_avg = {} (only MESA default 10 or \
                 disabled >= 9999 is supported)",
                ctrl.max_num_samples_for_avg
            ));
        }
    }
    if ctrl.save_info_for_last_model {
        return Err("unsupported astero_search_controls key: \
             save_info_for_last_model = .true."
            .to_owned());
    }
    if ctrl.save_controls {
        return Err(
            "unsupported astero_search_controls key: save_controls = .true."
                .to_owned(),
        );
    }
    if ctrl.save_mode_model_number > 0 {
        return Err("unsupported astero_search_controls key: \
             save_mode_model_number > 0"
            .to_owned());
    }
    if ctrl.max_num_gyre_points > 1 {
        return Err("unsupported astero_search_controls key: \
             max_num_gyre_points > 1"
            .to_owned());
    }
    Ok(())
}

/// Revises `max_years_for_timestep` when approaching `age_target`
/// (`extras_support.f90:90-137`).
#[must_use]
pub fn age_target_max_dt_yr(
    ctrl: &AsteroSearchControls,
    age_yr: f64,
    prev_max_yr: f64,
) -> Option<f64> {
    if age_yr >= ctrl.age_target
        || prev_max_yr <= 0.0
        || !prev_max_yr.is_finite()
        || ctrl.num_smaller_steps_before_age_target == 0
        || ctrl.dt_for_smaller_steps_before_age_target <= 0.0
    {
        return None;
    }
    let remaining_yr = ctrl.age_target - age_yr;
    if remaining_yr <= prev_max_yr {
        return Some(remaining_yr);
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (remaining_yr / prev_max_yr + 1.0e-6).floor() as usize;
    if n <= ctrl.num_smaller_steps_before_age_target {
        let dt_small = ctrl.dt_for_smaller_steps_before_age_target;
        let i = (remaining_yr / dt_small + 1.0e-6).floor();
        let mut next = if (i + 1.0e-9) * dt_small < remaining_yr {
            remaining_yr / (i + 1.0)
        } else {
            remaining_yr / i.max(1.0)
        };
        // `reduction_factor_for_max_timestep = 0.98` (controls.defaults:1024).
        let min_max = prev_max_yr * 0.98;
        if next < min_max {
            next = min_max;
        }
        return Some(next);
    }
    None
}

/// Evaluates `astero`'s pure age, `chi2_search_limit1/2`, and
/// `limit_num_chi2_too_big` stopping rules (isolated for unit testing).
#[must_use]
pub fn evaluate_search_limits(
    ctrl: &AsteroSearchControls,
    age_yr: f64,
    sample_chi2: f64,
    best_chi2: &mut f64,
    consecutive_too_big: &mut usize,
) -> StepCheckOutcome {
    if ctrl.include_age_in_chi2_spectro
        && ctrl
            .max_age_for_chi2
            .is_some_and(|mx| mx > 0.0 && age_yr >= mx)
    {
        return StepCheckOutcome::Terminate {
            reason: "max_age_for_chi2".to_owned(),
        };
    }
    if sample_chi2 < *best_chi2 {
        *best_chi2 = sample_chi2;
        *consecutive_too_big = 0;
        return StepCheckOutcome::KeepGoing { sample_chi2 };
    }
    if *best_chi2 <= ctrl.chi2_search_limit1
        && sample_chi2 >= ctrl.chi2_search_limit2
    {
        return StepCheckOutcome::Terminate {
            reason: "xtra1".to_owned(),
        };
    }
    if *best_chi2 < 1.0e90
        && ctrl.chi2_relative_increase_limit > 0.0
        && sample_chi2 > ctrl.chi2_relative_increase_limit * *best_chi2
    {
        *consecutive_too_big += 1;
        if ctrl.limit_num_chi2_too_big > 0
            && *consecutive_too_big >= ctrl.limit_num_chi2_too_big
        {
            return StepCheckOutcome::Terminate {
                reason: "xtra1".to_owned(),
            };
        }
    } else {
        *consecutive_too_big = 0;
    }
    StepCheckOutcome::KeepGoing { sample_chi2 }
}

/// Pulsation solver backend dispatched by `ctrl.oscillation_code`.
#[allow(clippy::large_enum_variant)]
pub enum OscillationBackend {
    /// Pure GYRE 8.1 solver (`spyres-next-gyre`).
    Gyre(NextGyre),
    /// Pure ADIPLS solver (`spyres-adipls`).
    Adipls(NextAdipls),
}

impl OscillationBackend {
    /// Initializes the backend selected by `ctrl.oscillation_code`.
    ///
    /// # Errors
    /// Returns an error string for unsupported codes or init failures.
    pub fn init(
        case_dir: &std::path::Path,
        ctrl: &AsteroSearchControls,
        mesa_dir: &str,
    ) -> Result<Self, String> {
        match ctrl.oscillation_code.trim().to_ascii_lowercase().as_str() {
            "gyre" => Ok(Self::Gyre(NextGyre::init(case_dir, ctrl, mesa_dir)?)),
            "adipls" => Ok(Self::Adipls(NextAdipls::init(case_dir, ctrl)?)),
            other => Err(format!(
                "unsupported oscillation_code '{other}' in spyres-next-astero \
                 (supported: 'gyre', 'adipls')"
            )),
        }
    }

    /// Computes mode frequencies for `l = 0` first, and skips invoking the
    /// oscillation solver for `l = 1, 2, 3` when `chi2_radial` exceeds
    /// `ctrl.chi2_radial_limit` (`extras_support.f90:588-595`).
    ///
    /// # Errors
    /// Propagates backend model-load or solver errors.
    #[allow(clippy::too_many_arguments)]
    pub fn freqs_with_radial_gate(
        &mut self,
        gm: &GyreModel120,
        ctrl: &AsteroSearchControls,
        delta_nu_uhz: f64,
        nu_max_uhz: f64,
        nu_max_sun: f64,
        surf_dnu_obs: f64,
        surf_numax_obs: f64,
    ) -> Result<[Vec<spyres_astero::pulse::gyre_support::OscResult>; 4], String>
    {
        let mut out: [Vec<spyres_astero::pulse::gyre_support::OscResult>; 4] =
            Default::default();
        let m_star_g = gm.global_data[0];
        let r_phot_cm = gm.global_data[1];
        match self {
            Self::Gyre(g) => g.set_model(gm)?,
            Self::Adipls(a) => a.set_model(gm)?,
        }
        let solve_one = |backend: &mut Self,
                         l: usize|
         -> Result<
            Vec<spyres_astero::pulse::gyre_support::OscResult>,
            String,
        > {
            let el = i32::try_from(l)
                .map_err(|_| format!("invalid degree l={l}"))?;
            match backend {
                Self::Gyre(g) => g.get_modes(el),
                Self::Adipls(a) => {
                    let (nu1, nu2) = scan_bounds_from_targets(
                        &ctrl.freq_target[l],
                        ctrl.nu_lower_factor,
                        ctrl.nu_upper_factor,
                        delta_nu_uhz,
                    );
                    let iscan = (ctrl.iscan_factor[l] * ctrl.nl[l] as f64)
                        .round()
                        .max(10.0) as i32;
                    a.get_modes_for_el(
                        el,
                        nu1,
                        nu2,
                        iscan,
                        delta_nu_uhz,
                        r_phot_cm,
                        m_star_g,
                    )
                }
            }
        };
        if ctrl.nl[0] > 0 {
            out[0] = solve_one(self, 0)?;
            if ctrl.chi2_radial_limit > 0.0
                && ctrl.nl[1] + ctrl.nl[2] + ctrl.nl[3] > 0
            {
                if let Some(m0) =
                    match_osc_results_with_alt(&ctrl.freq_target[0], &out[0], 0)
                {
                    let n0 = m0.freqs.len();
                    let mut dnu_tmp = delta_nu_uhz;
                    let sc0 = apply_surface_corr(
                        ctrl,
                        &m0.freqs,
                        &m0.inertias,
                        &ctrl.freq_target[0][..n0],
                        &ctrl.freq_sigma[0][..n0],
                        &m0.freqs,
                        &m0.inertias,
                        surf_dnu_obs,
                        surf_numax_obs,
                        nu_max_uhz,
                        nu_max_sun,
                        &mut dnu_tmp,
                    )
                    .map_err(|e| e.to_string())?;
                    if eval_radial_chi2(ctrl, &sc0.corrected)
                        > ctrl.chi2_radial_limit
                    {
                        return Ok(out);
                    }
                } else {
                    return Ok(out);
                }
            }
        }
        for l in 1..4 {
            if ctrl.nl[l] > 0 {
                out[l] = solve_one(self, l)?;
            }
        }
        Ok(out)
    }

    /// Computes mode frequencies for all degrees with `ctrl.nl[l] > 0`.
    ///
    /// # Errors
    /// Propagates backend model-load or solver errors.
    pub fn freqs(
        &mut self,
        gm: &GyreModel120,
        ctrl: &AsteroSearchControls,
        delta_nu_uhz: f64,
    ) -> Result<[Vec<spyres_astero::pulse::gyre_support::OscResult>; 4], String>
    {
        match self {
            Self::Gyre(g) => g.freqs(gm, ctrl.nl),
            Self::Adipls(a) => a.freqs(gm, ctrl, delta_nu_uhz),
        }
    }
    /// Computes mode frequencies for a single degree `el` (used by
    /// expected-mode end-of-run checks even when `ctrl.nl` is all zeros).
    ///
    /// # Errors
    /// Propagates backend model-load or solver errors.
    pub fn freqs_for_el(
        &mut self,
        gm: &GyreModel120,
        el: i32,
        ctrl: &AsteroSearchControls,
        delta_nu_uhz: f64,
    ) -> Result<Vec<spyres_astero::pulse::gyre_support::OscResult>, String>
    {
        match self {
            Self::Gyre(g) => {
                g.set_model(gm)?;
                g.get_modes(el)
            }
            Self::Adipls(a) => {
                a.set_model(gm)?;
                let m_star_g = gm.global_data[0];
                let r_phot_cm = gm.global_data[1];
                let (nu1, nu2) =
                    spyres_astero::eval::mode_scan::scan_bounds_from_targets(
                        &[],
                        ctrl.nu_lower_factor,
                        ctrl.nu_upper_factor,
                        delta_nu_uhz,
                    );
                a.get_modes_for_el(
                    el,
                    nu1,
                    nu2,
                    200,
                    delta_nu_uhz,
                    r_phot_cm,
                    m_star_g,
                )
            }
        }
    }
}

/// Per-trial [`StarHooks`] implementing `astero`'s step-level pre-screen,
/// `GyreModel120` -> [`OscillationBackend::freqs`] evaluation, `best_sample`
/// tracking, and `xtra1` / `max_age_for_chi2` stopping rules.
pub struct AsteroStepHooks {
    ctrl: AsteroSearchControls,
    params: AsteroParamSet,
    sample_number: usize,
    conv: Convection,
    obs_opts: ObservableOptions,
    fast_eos: Arc<FastEos>,
    brunt_b_smoothing: spyres_next_star::ledoux::Smoothing,
    min_magnitude_brunt_b: f64,
    brunt_n2_coefficient: f64,
    backend: OscillationBackend,
    best_chi2: f64,
    consecutive_too_big: usize,
    next_max_dt_yr: Option<f64>,
    revised_max_dt_yr: Option<f64>,
    star_max_years_for_timestep: Option<f64>,
    prev_trace_age_yr: Option<f64>,
    trace: bool,
    /// Best sample seen during this trial track (if any).
    pub best_sample: Option<AsteroSampleResult>,
    /// Number of full pulsation evaluations performed on this trial.
    pub gyre_evals: usize,
    /// Last stop reason requested by the hook (if any).
    pub stop_reason: Option<String>,
}

impl AsteroStepHooks {
    /// Builds a fresh hook instance for one isolated trial star (`#1457(c)`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctrl: AsteroSearchControls,
        params: AsteroParamSet,
        sample_number: usize,
        conv: Convection,
        obs_opts: ObservableOptions,
        fast_eos: Arc<FastEos>,
        brunt_b_smoothing: spyres_next_star::ledoux::Smoothing,
        min_magnitude_brunt_b: f64,
        brunt_n2_coefficient: f64,
        backend: OscillationBackend,
    ) -> Self {
        let initial_cap = if ctrl.eval_chi2_at_target_age_only {
            None
        } else {
            astero_max_years_for_timestep(&ctrl, false, None)
        };
        let trace = std::env::var("ASTERO_TRACE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            ctrl,
            params,
            sample_number,
            conv,
            obs_opts,
            fast_eos,
            brunt_b_smoothing,
            min_magnitude_brunt_b,
            brunt_n2_coefficient,
            backend,
            best_chi2: 1.0e99,
            consecutive_too_big: 0,
            next_max_dt_yr: initial_cap,
            revised_max_dt_yr: None,
            star_max_years_for_timestep: None,
            prev_trace_age_yr: None,
            trace,
            best_sample: None,
            gyre_evals: 0,
            stop_reason: None,
        }
    }

    /// Sets `&controls max_years_for_timestep` so
    /// `eval_chi2_at_target_age_only` reduces from the star control rather
    /// than `max_yrs_dt_when_cold` (`extras_support.f90:92-148`).
    #[must_use]
    pub fn with_star_max_years_for_timestep(mut self, max_yr: f64) -> Self {
        self.star_max_years_for_timestep =
            (max_yr > 0.0 && max_yr.is_finite()).then_some(max_yr);
        self
    }

    fn spectro_prescreen_ok(
        &self,
        obs: &AsteroObservables,
        vals: &[f64],
    ) -> bool {
        let mut sum = 0.0_f64;
        let mut n = 0_usize;
        if self.ctrl.include_age_in_chi2_spectro && self.ctrl.age_sigma > 0.0 {
            let d = (obs.age_yr - self.ctrl.age_target) / self.ctrl.age_sigma;
            sum += d * d;
            n += 1;
        }
        let (_, indexed_constraints) =
            crate::controls_ext::extract_constraints(&self.ctrl);
        for (i, c) in indexed_constraints.iter().enumerate() {
            if c.include && c.sigma > 0.0 {
                let d = (vals[i] - c.target) / c.sigma;
                sum += d * d;
                n += 1;
            }
        }
        if n == 0 {
            return true;
        }
        let chi2_sp = if self.ctrl.weights.normalize_chi2_spectro {
            sum / (n as f64)
        } else {
            sum
        };
        self.ctrl.chi2_spectroscopic_limit <= 0.0
            || chi2_sp <= self.ctrl.chi2_spectroscopic_limit
    }

    fn delta_nu_prescreen_ok(&self, obs: &AsteroObservables) -> bool {
        if self.ctrl.delta_nu_sigma <= 0.0
            || self.ctrl.chi2_delta_nu_limit <= 0.0
        {
            return true;
        }
        let d =
            (obs.delta_nu_uhz - self.ctrl.delta_nu) / self.ctrl.delta_nu_sigma;
        d * d <= self.ctrl.chi2_delta_nu_limit
    }
}

impl StarHooks for AsteroStepHooks {
    fn declaration(&self) -> &Declaration {
        &EMPTY_DECL
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let age_yr = view.state.age / YEAR;
        // `extras_support.f90:80-148`: `max_yrs_dt_when_cold` applies only in
        // the `else` branch of `if (checking_age)`.
        if self.ctrl.eval_chi2_at_target_age_only {
            self.next_max_dt_yr = self.revised_max_dt_yr;
            if age_yr < self.ctrl.age_target {
                let cur_max_yr = self
                    .revised_max_dt_yr
                    .or(self.star_max_years_for_timestep)
                    .unwrap_or(self.ctrl.max_yrs_dt_when_cold);
                if let Some(rev) =
                    age_target_max_dt_yr(&self.ctrl, age_yr, cur_max_yr)
                {
                    self.revised_max_dt_yr = Some(rev);
                    self.next_max_dt_yr = Some(rev);
                }
                return Ok(StepAction::Continue);
            }
        } else {
            self.next_max_dt_yr =
                astero_max_years_for_timestep(&self.ctrl, false, None);
        }
        let at_age_target = self.ctrl.eval_chi2_at_target_age_only
            && age_yr >= self.ctrl.age_target;
        if self.ctrl.include_age_in_chi2_spectro
            && self
                .ctrl
                .max_age_for_chi2
                .is_some_and(|mx| mx > 0.0 && age_yr >= mx)
        {
            let reason = "max_age_for_chi2".to_owned();
            self.stop_reason = Some(reason.clone());
            return Ok(StepAction::Terminate(reason));
        }
        if !at_age_target && age_yr < self.ctrl.min_age_limit {
            return Ok(StepAction::Continue);
        }
        if !at_age_target
            && self.ctrl.include_age_in_chi2_spectro
            && self
                .ctrl
                .min_age_for_chi2
                .is_some_and(|mn| mn > 0.0 && age_yr < mn)
        {
            return Ok(StepAction::Continue);
        }
        let l_surf = view.state.lum.first().copied().unwrap_or(0.0);
        if !at_age_target && l_surf > 0.0 && self.ctrl.lnuc_div_l_limit > 0.0 {
            let l_nuc: f64 = view
                .state
                .dm
                .iter()
                .zip(view.net.eps_nuc.val.iter())
                .map(|(dm, eps)| dm * eps)
                .sum();
            if l_nuc / l_surf < self.ctrl.lnuc_div_l_limit {
                return Ok(StepAction::Continue);
            }
        }

        let obs = AsteroObservables::from_state(
            view.state,
            view.derived,
            view.species,
            None,
            &self.obs_opts,
        );
        let constraint_vals = obs.fill_constraints(&self.ctrl)?;
        if let Some(reason) =
            check_sigmas_limits(&self.ctrl, &obs, &constraint_vals)
        {
            self.stop_reason = Some(reason.clone());
            return Ok(StepAction::Terminate(reason));
        }
        if !at_age_target
            && (!self.spectro_prescreen_ok(&obs, &constraint_vals)
                || !self.delta_nu_prescreen_ok(&obs))
        {
            return Ok(StepAction::Continue);
        }
        // Match `extras_support.f90:299-313`: raise/set warm/hot cap right
        // after spectroscopic and delta_nu prescreens pass.
        self.next_max_dt_yr =
            astero_max_years_for_timestep(&self.ctrl, true, None);

        let t_eval = std::time::Instant::now();
        let brunt_b = composition_term::<Exact>(
            view.state,
            view.derived,
            &self.fast_eos,
            self.brunt_b_smoothing,
        )?;
        let r_phot_cm = obs.radius_rsun * spyres_next_star::consts::R_SUN;
        let (gm, mix_class) = build_gyre_model_for_star(
            view.state,
            view.derived,
            view.net,
            self.conv,
            &brunt_b,
            r_phot_cm,
            self.ctrl.add_atmosphere,
            self.ctrl.keep_surface_point,
            self.ctrl.add_center_point,
            self.min_magnitude_brunt_b,
            self.brunt_n2_coefficient,
        )?;
        let obs_with_rcz = AsteroObservables::from_state(
            view.state,
            view.derived,
            view.species,
            Some(&mix_class),
            &self.obs_opts,
        );
        let is_kjeldsen = self
            .ctrl
            .correction_scheme
            .trim()
            .eq_ignore_ascii_case("kjeldsen");
        #[allow(clippy::if_same_then_else)]
        let surf_dnu_obs = if is_kjeldsen {
            self.ctrl.delta_nu
        } else if self.ctrl.delta_nu > 0.0 {
            self.ctrl.delta_nu
        } else {
            obs_with_rcz.delta_nu_uhz
        };
        #[allow(clippy::if_same_then_else)]
        let surf_numax_obs = if is_kjeldsen {
            self.ctrl.nu_max
        } else if self.ctrl.nu_max > 0.0 {
            self.ctrl.nu_max
        } else {
            obs_with_rcz.nu_max_uhz
        };
        let modes = self.backend.freqs_with_radial_gate(
            &gm,
            &self.ctrl,
            obs_with_rcz.delta_nu_uhz,
            obs_with_rcz.nu_max_uhz,
            self.obs_opts.nu_max_sun,
            surf_dnu_obs,
            surf_numax_obs,
        )?;
        self.gyre_evals += 1;

        let model_num = usize::try_from(view.state.model_number).unwrap_or(0);
        let sample = eval_next_astero_sample_with_nu_max_sun(
            &obs_with_rcz,
            &self.ctrl,
            self.params,
            self.sample_number,
            model_num,
            &modes,
            self.obs_opts.nu_max_sun,
        )?;
        check_sample_chi2_finite(
            &sample,
            &self.ctrl,
            &obs_with_rcz,
            &constraint_vals,
        )?;
        let eval_ms = t_eval.elapsed().as_secs_f64() * 1.0e3;
        let prev_best = self.best_chi2;
        let sample_chi2 = sample.chi2;
        let sample_chi2_radial = sample.chi2_radial;
        let sample_chi2_seismo = sample.chi2_seismo;
        let outcome = evaluate_sample_with_radial_limit(
            &self.ctrl,
            age_yr,
            sample_chi2,
            sample_chi2_radial,
            &mut self.best_chi2,
            &mut self.consecutive_too_big,
            &mut self.next_max_dt_yr,
        );
        if self.trace {
            let step_dt_yr = self
                .prev_trace_age_yr
                .map_or(f64::NAN, |prev| age_yr - prev);
            self.prev_trace_age_yr = Some(age_yr);
            eprintln!(
                "ASTERO_TRACE trial={} m={} age_yr={:.6e} step_dt_yr={:.6e} \
                 next_dt_yr={:.6e} max_dt_yr={:.6e} chi2={:.6} \
                 chi2_seismo={:.6} eval_ms={:.2}",
                self.sample_number,
                model_num,
                age_yr,
                step_dt_yr,
                view.state.dt / YEAR,
                self.next_max_dt_yr.unwrap_or(f64::NAN),
                sample_chi2,
                sample_chi2_seismo,
                eval_ms,
            );
        }
        if matches!(outcome, StepCheckOutcome::Skip) {
            if at_age_target {
                let reason = "age_target".to_owned();
                self.stop_reason = Some(reason.clone());
                return Ok(StepAction::Terminate(reason));
            }
            return Ok(StepAction::Continue);
        }
        if sample_chi2 < prev_best || self.best_sample.is_none() {
            self.best_sample = Some(sample);
        }
        if at_age_target {
            let reason = "age_target".to_owned();
            self.stop_reason = Some(reason.clone());
            return Ok(StepAction::Terminate(reason));
        }
        match outcome {
            StepCheckOutcome::Terminate { reason } => {
                self.stop_reason = Some(reason.clone());
                Ok(StepAction::Terminate(reason))
            }
            StepCheckOutcome::Skip | StepCheckOutcome::KeepGoing { .. } => {
                Ok(StepAction::Continue)
            }
        }
    }

    fn edit_step(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<spyres_next_star::hooks::StepEdit, String> {
        // Only emit `max_dt` when the next step actually exceeds the cap,
        // avoiding redundant snapshot/restore/refresh on under-cap steps.
        let max_dt = self
            .next_max_dt_yr
            .filter(|y| *y > 0.0 && y.is_finite())
            .map(|y| y * YEAR)
            .filter(|&cap| view.state.dt > cap);
        Ok(spyres_next_star::hooks::StepEdit {
            max_dt,
            ..spyres_next_star::hooks::StepEdit::default()
        })
    }
}

/// Validates that evaluated `chi2_seismo`, `chi2_spectro`, and total `chi2`
/// are finite, naming the offending component and term on failure.
///
/// # Errors
/// Returns an error string prefixed with `"non-finite chi2"` naming the
/// non-finite term(s).
pub fn check_sample_chi2_finite(
    sample: &AsteroSampleResult,
    ctrl: &AsteroSearchControls,
    obs: &AsteroObservables,
    constraint_vals: &[f64],
) -> Result<(), String> {
    if sample.chi2_spectro.is_finite()
        && sample.chi2_seismo.is_finite()
        && sample.chi2.is_finite()
    {
        return Ok(());
    }
    let mut bad = Vec::new();
    if !sample.chi2_spectro.is_finite() {
        let mut terms = Vec::new();
        if ctrl.include_age_in_chi2_spectro
            && (!obs.age_yr.is_finite()
                || !ctrl.age_target.is_finite()
                || !ctrl.age_sigma.is_finite()
                || ctrl.age_sigma <= 0.0)
        {
            terms.push("age".to_owned());
        }
        let (names, items) = crate::controls_ext::extract_constraints(ctrl);
        for (i, c) in items.iter().enumerate() {
            if c.include {
                let v = constraint_vals.get(i).copied().unwrap_or(f64::NAN);
                if !v.is_finite()
                    || !c.target.is_finite()
                    || !c.sigma.is_finite()
                    || c.sigma <= 0.0
                {
                    let label = names[i].trim();
                    if label.is_empty() {
                        terms.push(format!("constraint({})", i + 1));
                    } else {
                        terms.push(label.to_owned());
                    }
                }
            }
        }
        if terms.is_empty() {
            bad.push(format!("chi2_spectro={}", sample.chi2_spectro));
        } else {
            bad.push(format!(
                "chi2_spectro={} (terms: {})",
                sample.chi2_spectro,
                terms.join(", ")
            ));
        }
    }
    if !sample.chi2_seismo.is_finite() {
        let mut terms = Vec::new();
        if !sample.chi2_radial.is_finite() {
            terms.push("chi2_radial");
        }
        if !sample.chi2_r010.is_finite() {
            terms.push("chi2_r010");
        }
        if !sample.chi2_r02.is_finite() {
            terms.push("chi2_r02");
        }
        if !obs.delta_nu_uhz.is_finite() {
            terms.push("delta_nu");
        }
        if !obs.nu_max_uhz.is_finite() {
            terms.push("nu_max");
        }
        if terms.is_empty() {
            bad.push(format!("chi2_seismo={}", sample.chi2_seismo));
        } else {
            bad.push(format!(
                "chi2_seismo={} (terms: {})",
                sample.chi2_seismo,
                terms.join(", ")
            ));
        }
    }
    if bad.is_empty() {
        bad.push(format!("chi2={}", sample.chi2));
    }
    Err(format!("non-finite chi2: {}", bad.join("; ")))
}

/// Returns whether a per-trial stop reason is an expected search termination
/// (as opposed to an unexpected solver error or timeout).
///
/// In MESA `26.4.1`, `eval1` (`astero/private/astero_run_support.f90:224-250`)
/// accepts any `run1_star` return with `ierr == 0` without rejecting
/// `t_max_age`; search runs continue cleanly after a trial hits `max_age`.
#[must_use]
pub fn is_allowed_trial_stop(stop: &str) -> bool {
    matches!(
        stop,
        "xtra1" | "max_age_for_chi2" | "age_target" | "max_age"
    ) || stop.starts_with("max_age:")
}

/// Target parameters from `src/targets.inc` for the surface-effects check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceEffectsTargets {
    /// Cubic term target (`a3`).
    pub a3: f64,
    /// Combined inverse-frequency term target (`b1`).
    pub b1: f64,
    /// Combined cubic term target (`b3`).
    pub b3: f64,
    /// Power-law amplitude target (`p0`).
    pub p0: f64,
    /// Power-law exponent target (`p1`).
    pub p1: f64,
    /// Sonoi amplitude target (`s0`).
    pub s0: f64,
    /// Sonoi exponent target (`s1`).
    pub s1: f64,
    /// Kjeldsen radial amplitude target (`a_div_r`).
    pub a_div_r: f64,
}

impl SurfaceEffectsTargets {
    /// Reference targets matching `src/targets.inc`.
    pub const REF: Self = Self {
        a3: -1.979_289_417_129_323_8e-18,
        #[allow(clippy::excessive_precision)]
        b1: -5.125_972_793_567_201_1e-5,
        b3: -1.446_307_489_879_336_1e-18,
        #[allow(clippy::excessive_precision)]
        p0: -6.157_582_281_235_104_2,
        #[allow(clippy::excessive_precision)]
        p1: 4.342_864_640_344_271_4,
        #[allow(clippy::excessive_precision)]
        s0: -4.380_735_022_728_040_1e-3,
        #[allow(clippy::excessive_precision)]
        s1: 7.143_783_592_158_950_3,
        #[allow(clippy::excessive_precision)]
        a_div_r: -4.322_017_649_527_420_1,
    };
}

/// Flattened matched modes for degrees `l = 0..4`.
#[derive(Debug, Clone)]
pub struct MatchedSurfaceModes {
    /// Degree `l` of each entry.
    pub els: Vec<usize>,
    /// Target observed frequencies (`uHz`).
    pub obs: Vec<f64>,
    /// Target observed uncertainties (`uHz`).
    pub sig: Vec<f64>,
    /// Model frequencies (`uHz`).
    pub freq: Vec<f64>,
    /// Model mode inertias.
    pub inertia: Vec<f64>,
    /// Radial (`l = 0`) model frequencies (`uHz`).
    pub l0_freq: Vec<f64>,
    /// Radial (`l = 0`) model inertias.
    pub l0_inertia: Vec<f64>,
    /// Radial (`l = 0`) observed frequencies (`uHz`).
    pub l0_obs: Vec<f64>,
}

/// Parses a Fortran logical literal (`.true.`, `.false.`, `true`, `false`,
/// `t`, `f`).
fn parse_fortran_logical(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        ".true." | "true" | "t" => Some(true),
        ".false." | "false" | "f" => Some(false),
        _ => None,
    }
}

/// Parses a Fortran floating-point literal (`d`/`D` exponent accepted).
fn parse_fortran_real(raw: &str) -> Option<f64> {
    raw.trim()
        .replace(['d', 'D'], "e")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

/// Returns the last reported value for `(group, name)` in `case_cfg.report`.
fn report_value<'a>(
    case_cfg: &'a CaseConfig,
    group: &str,
    name: &str,
) -> Option<&'a str> {
    case_cfg
        .report
        .lines
        .iter()
        .rev()
        .find(|l| l.group == group && l.name.eq_ignore_ascii_case(name))
        .map(|l| l.value.as_str())
}

/// Returns whether `&star_job astero_just_call_my_extras_check_model` is set
/// to `.true.` (last value wins, default `false`).
#[must_use]
pub fn just_call_my_extras_flag(case_cfg: &CaseConfig) -> bool {
    report_value(
        case_cfg,
        "star_job",
        "astero_just_call_my_extras_check_model",
    )
    .and_then(parse_fortran_logical)
    .unwrap_or(false)
}

/// Checks whether `stop_reason` satisfies an optional
/// `&star_job required_termination_code_string`.
#[must_use]
pub fn matches_required_termination(
    stop_reason: &str,
    required: Option<&str>,
) -> bool {
    let Some(raw) = required else {
        return true;
    };
    let req = raw.trim();
    if req.is_empty() {
        return true;
    }
    stop_reason == req
        || stop_reason.starts_with(&format!("{req}:"))
        || stop_reason.starts_with(&format!("{req}("))
}

/// Resolves the step cap while preserving an explicit `max_model_number = 0`
/// (0-step evaluation on a loaded saved model).
#[must_use]
pub const fn resolve_max_steps(opts_max: u64, cfg_max: Option<u64>) -> u64 {
    if opts_max > 0 {
        opts_max
    } else {
        match cfg_max {
            Some(n) => n,
            None => u64::MAX,
        }
    }
}

/// Evaluates the 4 perfect-data surface-correction round-trips (`cubic`,
/// `combined`, `power_law`, `sonoi`) against `targets` with relative tolerance
/// `perfect_tol` (`1e-12`).
///
/// # Errors
/// Returns an error string when no modes are present or any round-trip check
/// fails to match its target within `perfect_tol`.
pub fn eval_surface_corr_perfect_round_trip(
    m: &MatchedSurfaceModes,
    nu_max: f64,
    targets: &SurfaceEffectsTargets,
    perfect_tol: f64,
) -> Result<(), String> {
    let n = m.freq.len();
    if n == 0 || m.l0_freq.is_empty() {
        return Err(
            "surface-effects round-trip requires non-empty modes".to_owned()
        );
    }
    let check_rel = |name: &str, got: f64, want: f64| -> Result<(), String> {
        let rel = got / want - 1.0;
        if rel.is_finite() && rel.abs() < perfect_tol {
            Ok(())
        } else {
            Err(format!(
                "surface-effects perfect check '{name}' failed: \
                 got={got:e} want={want:e} rel={rel:e} tol={perfect_tol:e}"
            ))
        }
    };
    let synth_cubic: Vec<f64> = (0..n)
        .map(|i| m.freq[i] + targets.a3 * pow3(m.freq[i]) / m.inertia[i])
        .collect();
    let (_, a3) =
        eval_cubic_corr(&synth_cubic, &m.sig, &m.freq, &m.inertia, 1.0);
    check_rel("a3", a3, targets.a3)?;

    let synth_comb: Vec<f64> = (0..n)
        .map(|i| {
            m.freq[i]
                + (targets.b1 * powm1(m.freq[i]) + targets.b3 * pow3(m.freq[i]))
                    / m.inertia[i]
        })
        .collect();
    let (_, b3, b1) =
        eval_combined_corr(&synth_comb, &m.sig, &m.freq, &m.inertia, 1.0);
    check_rel("b3", b3, targets.b3)?;
    check_rel("b1", b1, targets.b1)?;

    let q_inv = |i: usize| -> f64 {
        if m.els[i] == 0 {
            1.0
        } else {
            interpolate_l0_inertia(m.freq[i], &m.l0_freq, &m.l0_inertia)
                / m.inertia[i]
        }
    };
    let synth_pl: Vec<f64> = (0..n)
        .map(|i| {
            m.freq[i]
                + targets.p0 * pow(m.freq[i] / nu_max, targets.p1) * q_inv(i)
        })
        .collect();
    let (_, p0, p1) = eval_power_law_corr(
        &synth_pl,
        &m.sig,
        &m.freq,
        &m.inertia,
        &m.l0_freq,
        &m.l0_inertia,
        nu_max,
        1.0,
    );
    check_rel("p0", p0, targets.p0)?;
    check_rel("p1", p1, targets.p1)?;

    let synth_so: Vec<f64> = (0..n)
        .map(|i| {
            m.freq[i]
                + targets.s0
                    * nu_max
                    * (1.0 - 1.0 / (1.0 + pow(m.freq[i] / nu_max, targets.s1)))
                    * q_inv(i)
        })
        .collect();
    let (_, s0, s1) = eval_sonoi_corr(
        &synth_so,
        &m.sig,
        &m.freq,
        &m.inertia,
        &m.l0_freq,
        &m.l0_inertia,
        nu_max,
        1.0,
    );
    check_rel("s0", s0, targets.s0)?;
    check_rel("s1", s1, targets.s1)?;
    Ok(())
}

fn load_single_star_start(
    case_cfg: &CaseConfig,
    header: &std::path::Path,
    mesa_dir: &std::path::Path,
) -> Result<(StarConfig, spyres_next_engine::state::State), String> {
    let mut cfg = case_cfg.config.clone();
    if let Some(spec) = &case_cfg.start_model {
        let mod_net = read_mod_net_name(&spec.path)
            .map_err(|e| format!("read mod net: {e}"))?;
        cfg.set_network(&mod_net);
        let sp = Species::of_net_in_dir(
            &cfg.net_name,
            cfg.special_rates.dir.as_deref(),
        )
        .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
        let mut loaded = load_mod_file(&spec.path, &sp, &spec.overrides)
            .map_err(|e| format!("load saved model: {e}"))?;
        spyres_next_star::init_mod::apply_start_overrides_with_receipts(
            &mut loaded,
            &spec.overrides,
            cfg.receipts.as_ref(),
        );
        return Ok((cfg, loaded.state));
    }
    if let Some(pre_ms_req) = case_cfg.pre_ms_start()? {
        let start_state = build_and_relax_pre_ms(&cfg, &pre_ms_req)?;
        return Ok((cfg, start_state));
    }
    let req = case_cfg.zams_start()?;
    let zspec = spyres_next_lab::intake::start::validate_zams_start(
        header,
        &case_cfg.report,
        req.as_ref(),
        mesa_dir,
    )?;
    let sp = Species::of_net_name(&cfg.net_name)?;
    let mut loaded = load_zams_file(&zspec.path, &sp, &zspec.spec)
        .map_err(|e| format!("ZAMS load: {e}"))?;
    spyres_next_star::init_mod::apply_start_overrides_with_receipts(
        &mut loaded,
        &zspec.spec.overrides,
        cfg.receipts.as_ref(),
    );
    Ok((cfg, loaded.state))
}

#[allow(clippy::too_many_arguments)]
fn build_star_gyre_model(
    state: &spyres_next_engine::state::State,
    derived: &spyres_next_engine::state::Derived,
    net: &spyres_next_engine::micro::NetOut,
    species: &Species,
    cfg: &StarConfig,
    ctrl: &AsteroSearchControls,
    fast_eos: &Arc<FastEos>,
    obs_opts: &ObservableOptions,
    min_magnitude_brunt_b: f64,
    brunt_n2_coefficient: f64,
) -> Result<(GyreModel120, AsteroObservables), String> {
    let obs =
        AsteroObservables::from_state(state, derived, species, None, obs_opts);
    let brunt_b = composition_term::<Exact>(
        state,
        derived,
        fast_eos,
        cfg.brunt_b_smoothing,
    )?;
    let r_phot_cm = obs.radius_rsun * spyres_next_star::consts::R_SUN;
    let (gm, mix_class) = build_gyre_model_for_star(
        state,
        derived,
        net,
        cfg.conv,
        &brunt_b,
        r_phot_cm,
        ctrl.add_atmosphere,
        ctrl.keep_surface_point,
        ctrl.add_center_point,
        min_magnitude_brunt_b,
        brunt_n2_coefficient,
    )?;
    let obs_with_rcz = AsteroObservables::from_state(
        state,
        derived,
        species,
        Some(&mix_class),
        obs_opts,
    );
    Ok((gm, obs_with_rcz))
}

fn solve_radial_modes_single(
    backend: &mut OscillationBackend,
    gm: &GyreModel120,
    delta_nu_uhz: f64,
) -> Result<Vec<OscResult>, String> {
    match backend {
        OscillationBackend::Gyre(g) => {
            g.set_model(gm)?;
            g.get_modes(0)
        }
        OscillationBackend::Adipls(a) => {
            a.set_model(gm)?;
            a.get_modes_for_el(
                0,
                50.0,
                1000.0,
                200,
                delta_nu_uhz,
                gm.global_data[1],
                gm.global_data[0],
            )
        }
    }
}

struct ModeCheckHooks {
    backend: OscillationBackend,
    cfg: StarConfig,
    ctrl: AsteroSearchControls,
    obs_opts: ObservableOptions,
    fast_eos: Arc<FastEos>,
    min_magnitude_brunt_b: f64,
    brunt_n2_coefficient: f64,
    expected_freq_uhz: f64,
    check_interval: u64,
    xa_lower: Option<(String, f64)>,
    stop_reason: Option<String>,
    mode_checks: u64,
}

impl StarHooks for ModeCheckHooks {
    fn declaration(&self) -> &Declaration {
        &EMPTY_DECL
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if let Some((ref sp_name, limit)) = self.xa_lower {
            if let Some(idx) = view.species.index(sp_name) {
                let nz = view.state.n_zones();
                if nz > 0 && view.state.x.get(idx, nz - 1) <= limit {
                    let reason = "xa_central_lower_limit".to_owned();
                    self.stop_reason = Some(reason.clone());
                    return Ok(StepAction::Terminate(reason));
                }
            }
        }
        if self.expected_freq_uhz > 0.0
            && self.check_interval > 0
            && view.state.model_number.is_multiple_of(self.check_interval)
        {
            let (gm, obs) = build_star_gyre_model(
                view.state,
                view.derived,
                view.net,
                view.species,
                &self.cfg,
                &self.ctrl,
                &self.fast_eos,
                &self.obs_opts,
                self.min_magnitude_brunt_b,
                self.brunt_n2_coefficient,
            )?;
            let _ = solve_radial_modes_single(
                &mut self.backend,
                &gm,
                obs.delta_nu_uhz,
            )?;
            self.mode_checks += 1;
        }
        Ok(StepAction::Continue)
    }
}

fn run_surface_corr_checks(
    out_dir: &std::path::Path,
    ctrl: &AsteroSearchControls,
    gm: &GyreModel120,
    obs: &AsteroObservables,
    adipls: &mut NextAdipls,
) -> Result<(bool, PathBuf), String> {
    let raw = adipls.freqs(gm, ctrl, obs.delta_nu_uhz)?;
    let mut matched = MatchedSurfaceModes {
        els: Vec::new(),
        obs: Vec::new(),
        sig: Vec::new(),
        freq: Vec::new(),
        inertia: Vec::new(),
        l0_freq: Vec::new(),
        l0_inertia: Vec::new(),
        l0_obs: Vec::new(),
    };
    let mut buf = format!(
        "{:>5}{:>26}{:>26}{:>26}{:>26}\n",
        "l", "obs", "obs_sigma", "freq", "inertia"
    );
    for (l, raw_l) in raw.iter().enumerate() {
        let nl = ctrl.nl[l];
        if nl == 0 {
            continue;
        }
        let ml = match_osc_results_with_alt(&ctrl.freq_target[l], raw_l, l)
            .ok_or_else(|| {
                format!(
                    "surface-effects failed to match l={l} modes \
                         (expected {nl})"
                )
            })?;
        if ml.freqs.len() != nl {
            return Err(format!(
                "surface-effects matched {} of {nl} l={l} modes",
                ml.freqs.len()
            ));
        }
        for i in 0..nl {
            let f_obs = ctrl.freq_target[l][i];
            let f_sig = ctrl.freq_sigma[l][i];
            let f_mod = ml.freqs[i];
            let inert = ml.inertias[i];
            matched.els.push(l);
            matched.obs.push(f_obs);
            matched.sig.push(f_sig);
            matched.freq.push(f_mod);
            matched.inertia.push(inert);
            if l == 0 {
                matched.l0_freq.push(f_mod);
                matched.l0_inertia.push(inert);
                matched.l0_obs.push(f_obs);
            }
            buf.push_str(&format!(
                "{l:>5}{f_obs:>26.16e}{f_sig:>26.16e}{f_mod:>26.16e}\
                 {inert:>26.16e}\n"
            ));
        }
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed creating out dir: {e}"))?;
    let freqs_path = out_dir.join("freqs.dat");
    std::fs::write(&freqs_path, buf)
        .map_err(|e| format!("failed writing {}: {e}", freqs_path.display()))?;

    let targets = SurfaceEffectsTargets::REF;
    let nu_max = ctrl.nu_max;
    eval_surface_corr_perfect_round_trip(&matched, nu_max, &targets, 1.0e-12)?;

    let nl0 = matched.l0_freq.len();
    if ctrl.l0_n_obs.len() < nl0 {
        return Err(format!(
            "surface-effects requires at least {nl0} l0_n_obs entries, got {}",
            ctrl.l0_n_obs.len()
        ));
    }
    let (_, a_div_r, _) = try_eval_kjeldsen_corr(
        &matched.l0_obs,
        &matched.l0_freq,
        &matched.l0_inertia,
        &ctrl.l0_n_obs[..nl0],
        ctrl.delta_nu,
        &matched.freq,
        &matched.inertia,
        nu_max,
        ctrl.correction_b,
        ctrl.correction_factor,
    )
    .map_err(|e| format!("kjeldsen surface correction: {e}"))?;
    let (_, a3) = eval_cubic_corr(
        &matched.obs,
        &matched.sig,
        &matched.freq,
        &matched.inertia,
        1.0,
    );
    let (_, b3, _) = eval_combined_corr(
        &matched.obs,
        &matched.sig,
        &matched.freq,
        &matched.inertia,
        1.0,
    );
    let (_, p0, _) = eval_power_law_corr(
        &matched.obs,
        &matched.sig,
        &matched.freq,
        &matched.inertia,
        &matched.l0_freq,
        &matched.l0_inertia,
        nu_max,
        1.0,
    );
    let (_, s0, s1) = eval_sonoi_corr(
        &matched.obs,
        &matched.sig,
        &matched.freq,
        &matched.inertia,
        &matched.l0_freq,
        &matched.l0_inertia,
        nu_max,
        1.0,
    );
    let solar_tol = 10.0;
    let kjeldsen_ok = (a_div_r / targets.a_div_r - 1.0).abs() < solar_tol;
    let ok = kjeldsen_ok
        && a3 <= 0.0
        && b3 <= 0.0
        && p0 <= 0.0
        && s0 <= 0.0
        && s1 >= 0.0;
    eprintln!(
        "surface_corr: ok={ok} a_div_r={a_div_r:.6} a3={a3:.6e} \
         b3={b3:.6e} p0={p0:.6} s0={s0:.6e} s1={s1:.6}"
    );
    Ok((ok, freqs_path))
}

fn run_just_call_my_extras_case(
    opts: &AsteroRunOptions,
    ctrl: AsteroSearchControls,
    extras_decl: &'static AsteroExtrasDeclaration,
    policy: &Policy,
    mut intake_warnings: Vec<String>,
) -> Result<AsteroRunReport, String> {
    let header = resolve_header_path(opts);
    let allow: Vec<String> = allow_missing_from_env()
        .into_iter()
        .filter(|s| !s.to_ascii_uppercase().starts_with("CFG_"))
        .collect();
    let mut case_cfg = CaseConfig::read(&header, &opts.mesa_dir)
        .map_err(|e| format!("failed reading star inlists: {e}"))?;
    let hook_decl = hook_declaration_for(extras_decl);
    case_cfg
        .apply_declaration(&hook_decl)
        .map_err(|e| format!("failed applying astero hook declaration: {e}"))?;
    let just_call = just_call_my_extras_flag(&case_cfg);
    let mut star_report = case_cfg.report.full();
    let mut eff_allow = allow;
    if just_call
        && case_cfg
            .report
            .refused_keys()
            .contains("astero_just_call_my_extras_check_model")
    {
        if !star_report.ends_with('\n') && !star_report.is_empty() {
            star_report.push('\n');
        }
        star_report.push_str(
            "# astero_run honours: astero_just_call_my_extras_check_model\n",
        );
        if !eff_allow.iter().any(|k| {
            k.eq_ignore_ascii_case("astero_just_call_my_extras_check_model")
        }) {
            eff_allow.push("astero_just_call_my_extras_check_model".to_owned());
        }
    }
    let intake_path = write_astero_intake_with_star_report(
        &opts.out_dir,
        &ctrl,
        extras_decl.extras_sha256,
        &star_report,
    )?;
    eprintln!("star intake: {}", case_cfg.report.summary());
    eprintln!("{CORE_EDGE_NOTE}");
    if !just_call {
        return Err("matched extras file requires \
             &star_job astero_just_call_my_extras_check_model = .true."
            .to_owned());
    }
    let mut case_cfg = case_cfg
        .judge_with_policy(&eff_allow, policy)
        .map_err(|e| format!("star intake refused controls: {e}"))?;
    intake_warnings.extend(case_cfg.report.warnings.clone());
    emit_intake_warnings_stderr(policy, &intake_warnings);
    let (mut cfg, start_state) =
        load_single_star_start(&case_cfg, &header, &opts.mesa_dir)?;
    let applied =
        spyres_next_lab::star_run::apply_unified_star_defaults_from_process(
            Some(&mut case_cfg),
            &mut cfg,
            spyres_next_lab::star_run::StarRunnerKind::Astero,
            true,
        )
        .map_err(|e| format!("astero unified star defaults: {e}"))?;
    let max_steps = resolve_max_steps(
        opts.max_steps_per_trial,
        case_cfg.stops.max_model_number,
    );
    let mesa_dir_str = opts.mesa_dir.to_string_lossy().into_owned();
    let obs_opts = ObservableOptions {
        tau: opts.tau,
        ..ObservableOptions::default()
    };
    let species = Species::of_net_name(&cfg.net_name)?;
    let micro = Micro::new(&cfg).map_err(|e| format!("micro init: {e}"))?;
    let fast_eos = Arc::new(
        FastEos::with_config(
            micro.eos.chem_id().to_vec(),
            *micro.eos.eos_config(),
        )
        .map_err(|e| format!("FastEos init: {e}"))?,
    );
    let expected_freq_uhz = report_value(&case_cfg, "controls", "x_ctrl(1)")
        .and_then(parse_fortran_real)
        .unwrap_or(0.0);
    let xa_lower = report_value(
        &case_cfg,
        "controls",
        "xa_central_lower_limit_species(1)",
    )
    .zip(
        report_value(&case_cfg, "controls", "xa_central_lower_limit(1)")
            .and_then(parse_fortran_real),
    )
    .map(|(sp, lim)| (sp.trim().trim_matches('\'').to_owned(), lim));

    let required_term =
        report_value(&case_cfg, "star_job", "required_termination_code_string")
            .map(|s| s.trim().trim_matches('\'').to_owned())
            .filter(|s| !s.is_empty());
    let save_model = case_cfg.save_model_spec()?;
    let start_mass_msun: f64 = start_state.dm.iter().sum::<f64>() / M_SUN;
    let init_z = report_value(&case_cfg, "controls", "initial_z")
        .and_then(parse_fortran_real)
        .unwrap_or(cfg.zbase);
    cfg.extend_net = case_cfg.extend_net(init_z)?;

    let mut last_state = start_state.clone();
    let (steps, retries, stop_reason, history_rows, last_step, net_changes) =
        if max_steps == 0 {
            (
                0_u64,
                0_u64,
                "max_model_number".to_owned(),
                Vec::<HistoryRow>::new(),
                None::<StepRecord>,
                Vec::new(),
            )
        } else if let AsteroExtrasMode::ModeCheck { check_interval, .. } =
            extras_decl.mode
        {
            let backend =
                OscillationBackend::init(&opts.case_dir, &ctrl, &mesa_dir_str)?;
            let mut hooks = ModeCheckHooks {
                backend,
                cfg: cfg.clone(),
                ctrl: ctrl.clone(),
                obs_opts,
                fast_eos: Arc::clone(&fast_eos),
                min_magnitude_brunt_b: opts.min_magnitude_brunt_b,
                brunt_n2_coefficient: opts.brunt_n2_coefficient,
                expected_freq_uhz,
                check_interval,
                xa_lower,
                stop_reason: None,
                mode_checks: 0,
            };
            let out = evolve_hooked::<Exact>(
                &cfg,
                start_state,
                0.0,
                max_steps,
                |_, _, s| {
                    last_state = s.clone();
                },
                Some(&mut hooks),
            )
            .map_err(|e| format!("evolve: {e}"))?;
            let stop = hooks.stop_reason.unwrap_or(out.stop);
            (
                u64::try_from(out.steps.len()).unwrap_or(0),
                out.retries.total(),
                stop,
                out.history,
                out.steps.last().cloned(),
                out.net_changes,
            )
        } else {
            let out = evolve_hooked::<Exact>(
                &cfg,
                start_state,
                0.0,
                max_steps,
                |_, _, s| {
                    last_state = s.clone();
                },
                None,
            )
            .map_err(|e| format!("evolve: {e}"))?;
            (
                u64::try_from(out.steps.len()).unwrap_or(0),
                out.retries.total(),
                out.stop,
                out.history,
                out.steps.last().cloned(),
                out.net_changes,
            )
        };

    let (end_cfg, end_micro, end_species, end_fast_eos) =
        reload_end_micro_if_extended(
            &cfg,
            &micro,
            &species,
            &fast_eos,
            &net_changes,
        )?;

    // Write MESA-format LOGS/history.data (includes `center_h1` and
    // `mass_conv_core` columns).
    let logs_dir = opts.out_dir.join("LOGS");
    std::fs::create_dir_all(&logs_dir)
        .map_err(|e| format!("failed creating {}: {e}", logs_dir.display()))?;
    let hist_header = [
        ("net_name", end_cfg.net_name.clone()),
        ("initial_mass", format!("{start_mass_msun:.16e}")),
        ("initial_z", format!("{init_z:.16e}")),
    ];
    let hist_path = logs_dir.join("history.data");
    std::fs::write(&hist_path, render_history(&hist_header, &history_rows))
        .map_err(|e| format!("failed writing {}: {e}", hist_path.display()))?;

    let (derived, net) = end_micro
        .evaluate(&last_state)
        .map_err(|e| format!("final state evaluate: {e}"))?;
    let (gm, obs) = build_star_gyre_model(
        &last_state,
        &derived,
        &net,
        &end_species,
        &end_cfg,
        &ctrl,
        &end_fast_eos,
        &obs_opts,
        opts.min_magnitude_brunt_b,
        opts.brunt_n2_coefficient,
    )?;

    if let Some(sm) = save_model.as_ref() {
        if sm.when_terminate {
            let p = Path::new(&sm.filename);
            let target = if p.is_absolute() {
                p.to_path_buf()
            } else {
                opts.out_dir.join(p)
            };
            let mut meta = ModMeta::new(&cfg.net_name, init_z);
            meta.teff = obs.teff_k;
            meta.num_retries = i64::try_from(retries).unwrap_or(i64::MAX);
            if let Some(rec) = last_step {
                meta.total_energy = rec.total_energy;
                meta.prev = Some(PrevModelFooter {
                    n_shells: last_state.n_zones(),
                    mass_g: last_state.dm.iter().sum(),
                    dt_s: rec.dt,
                    dt_next_s: last_state.dt,
                });
            }
            write_mod_file(&target, &last_state, &end_species, &meta)
                .map_err(|e| format!("save_model_when_terminate: {e}"))?;
            eprintln!("save_model_when_terminate: wrote {}", target.display());
        }
    }

    let req_ok =
        matches_required_termination(&stop_reason, required_term.as_deref());
    let (case_stop_ok, output_path, freq_check_result) = match extras_decl.mode
    {
        AsteroExtrasMode::ModeCheck {
            order_to_match,
            rel_tol,
            ..
        } => {
            let mut backend =
                OscillationBackend::init(&opts.case_dir, &ctrl, &mesa_dir_str)?;
            let modes =
                solve_radial_modes_single(&mut backend, &gm, obs.delta_nu_uhz)?;
            let fc = opts.freq_check.or_else(|| {
                (expected_freq_uhz > 0.0).then_some(FreqCheckSpec {
                    el: 0,
                    order: order_to_match,
                    expected_freq_uhz,
                    rel_tol,
                })
            });
            let fc_res = fc.map(|spec| verify_expected_mode(&modes, &spec));
            let stop_ok = req_ok
                && (stop_reason == "xa_central_lower_limit"
                    || stop_reason == "max_model_number"
                    || required_term.is_some());
            (stop_ok, intake_path, fc_res)
        }
        AsteroExtrasMode::SurfaceEffects => {
            let mut adipls = NextAdipls::init(&opts.case_dir, &ctrl)?;
            let (ok, freqs_path) = run_surface_corr_checks(
                &opts.out_dir,
                &ctrl,
                &gm,
                &obs,
                &mut adipls,
            )?;
            (ok && req_ok, freqs_path, None)
        }
        AsteroExtrasMode::Search => unreachable!(),
    };

    let comparison = SearchComparison {
        case_stop_ok,
        stop_reason: stop_reason.clone(),
        best_chi2: f64::NAN,
        best_chi2_seismo: f64::NAN,
        best_chi2_spectro: f64::NAN,
        best_params: ctrl.first_params(),
        best_age_yr: last_state.age / YEAR,
        mesa_ref: opts.mesa_ref,
    };
    let run_txt = write_astero_run_txt(
        &opts.out_dir,
        "just_call_my_extras",
        1,
        steps,
        retries,
        &stop_reason,
        &output_path,
        policy,
        &intake_warnings,
    )?;
    append_astero_star_switches(
        &run_txt,
        &cfg,
        applied.core_edge_use.as_deref(),
        applied.accuracy_report.as_ref(),
    )?;
    for c in &net_changes {
        append_astero_line(
            &run_txt,
            &spyres_next_star::run::format_net_change(c),
        );
    }
    let case_name = opts
        .case_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("astero");
    let own_line = match extras_decl.mode {
        AsteroExtrasMode::ModeCheck { rel_tol, .. } => {
            if let Some(ref fc) = freq_check_result {
                let ok = fc.ok;
                let verdict = if ok { "good" } else { "bad" };
                format!(
                    "own_check {case_name} {verdict} \
                     actual_uhz={:e},expected_uhz={:e} rel_tol={rel_tol:e}",
                    fc.actual_freq_uhz.unwrap_or(f64::NAN),
                    fc.expected_freq_uhz
                )
            } else {
                format!("own_check {case_name} none - no_expected_freq")
            }
        }
        AsteroExtrasMode::SurfaceEffects => {
            let verdict = if case_stop_ok { "good" } else { "bad" };
            format!(
                "own_check {case_name} {verdict} check_okay={case_stop_ok} -"
            )
        }
        AsteroExtrasMode::Search => unreachable!(),
    };
    println!("{own_line}");
    append_astero_line(&run_txt, &own_line);
    append_astero_decl_line(&run_txt, &resolve_header_path(opts));
    append_astero_not_written_outputs(&run_txt, &ctrl)?;
    emit_intake_warnings_stderr(policy, &intake_warnings);
    Ok(AsteroRunReport {
        samples: Vec::new(),
        comparison,
        total_steps: steps,
        total_retries: retries,
        per_trial_steps: vec![steps],
        per_trial_retries: vec![retries],
        per_trial_stops: vec![stop_reason],
        output_path,
        freq_check_result,
    })
}

/// Formats the canonical `own_check` line for an asteroseismology search run
/// against optional declared open interval `bounds = Some((lo, hi))`.
#[must_use]
pub fn format_search_chi2_own_check(
    case_name: &str,
    best_chi2: f64,
    bounds: Option<(f64, f64)>,
) -> String {
    let Some((lo, hi)) = bounds else {
        return format!("own_check {case_name} none - -");
    };
    let ok = best_chi2.is_finite() && best_chi2 > lo && best_chi2 < hi;
    let verdict = if ok { "good" } else { "bad" };
    format!(
        "own_check {case_name} {verdict} best_chi2={best_chi2:e} \
         limit=({lo},{hi})"
    )
}

fn append_astero_line(run_txt: &Path, line: &str) {
    if let Ok(mut txt) = std::fs::read_to_string(run_txt) {
        let _ = writeln!(txt, "{line}");
        let _ = std::fs::write(run_txt, txt);
    }
}

/// Dispatches a supported `search_type` (`"from_file"`, `"use_first_values"`,
/// `"scan_grid"`, `"simplex"`, or `"newuoa"`), or single-star
/// `astero_just_call_my_extras_check_model` mode when matched by extras digest.
///
/// # Errors
/// Returns an error string for unsupported `search_type` values or propagates
/// errors from the selected runner.
pub fn run_astero_case(
    opts: &AsteroRunOptions,
) -> Result<AsteroRunReport, String> {
    let policy = policy_from_env()?;
    run_astero_case_with_policy(opts, &policy)
}

/// As [`run_astero_case`], applying an explicit intake [`Policy`] before the
/// first step and recording any warnings or `live_dangerously` banner in
/// `run.txt` and `stderr`.
///
/// # Errors
/// Returns an error string for unsupported `search_type` values, undeclared
/// replacement errors, or propagates errors from the selected runner.
pub fn run_astero_case_with_policy(
    opts: &AsteroRunOptions,
    policy: &Policy,
) -> Result<AsteroRunReport, String> {
    spyres_next_lab::star_run::reject_unread_star_env(
        spyres_next_lab::star_run::UNIFIED_STAR_ENV,
    )?;
    let ctrl = parse_search_controls(&opts.case_dir)?;
    let header = resolve_header_path(opts);
    let pre_warnings =
        match check_astero_intake(&opts.case_dir, &header, policy) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("{e}");
                return Err(e);
            }
        };
    let extras_decl = verify_astero_extras(&opts.case_dir)?;
    if extras_decl.mode != AsteroExtrasMode::Search {
        return run_just_call_my_extras_case(
            opts,
            ctrl,
            extras_decl,
            policy,
            pre_warnings,
        );
    }
    match ctrl.search_type.trim().to_ascii_lowercase().as_str() {
        "from_file" => {
            run_from_file_case_inner(opts, ctrl, policy, Some(pre_warnings))
        }
        "use_first_values" => {
            let param_rows = vec![ctrl.first_params()];
            run_param_rows(
                opts,
                ctrl,
                param_rows,
                "use_first_values_results.data",
                policy,
                Some(pre_warnings),
            )
        }
        "scan_grid" => {
            let param_rows = build_scan_grid_params(&ctrl);
            let out_name = ctrl.scan_grid_output_filename.trim();
            let default_out = if out_name.is_empty() {
                "scan_grid_results.data".to_owned()
            } else {
                out_name.to_owned()
            };
            run_param_rows(
                opts,
                ctrl,
                param_rows,
                &default_out,
                policy,
                Some(pre_warnings),
            )
        }
        "simplex" => {
            let out_name = ctrl.simplex_output_filename.trim();
            let default_out = if out_name.is_empty() {
                "simplex_results.data".to_owned()
            } else {
                out_name.to_owned()
            };
            run_optimizer_case(
                opts,
                ctrl,
                &default_out,
                true,
                policy,
                Some(pre_warnings),
            )
        }
        "newuoa" => {
            let out_name = ctrl.newuoa_output_filename.trim();
            let default_out = if out_name.is_empty() {
                "newuoa_results.data".to_owned()
            } else {
                out_name.to_owned()
            };
            run_optimizer_case(
                opts,
                ctrl,
                &default_out,
                false,
                policy,
                Some(pre_warnings),
            )
        }
        other => Err(format!(
            "unsupported search_type '{other}' in spyres-next-astero driver \
             (supported: 'from_file', 'use_first_values', 'scan_grid', \
              'simplex', 'newuoa')"
        )),
    }
}

/// Runs a Cartesian `search_type = 'scan_grid'` sweep with clean per-trial
/// isolation (`#1457(c)`).
///
/// # Errors
/// Propagates inlist, backend, GYRE/ADIPLS, or evolution errors.
pub fn run_scan_grid_case(
    opts: &AsteroRunOptions,
) -> Result<AsteroRunReport, String> {
    let policy = policy_from_env()?;
    let ctrl = parse_search_controls(&opts.case_dir)?;
    let param_rows = build_scan_grid_params(&ctrl);
    let out_name = ctrl.scan_grid_output_filename.trim();
    let default_out = if out_name.is_empty() {
        "scan_grid_results.data".to_owned()
    } else {
        out_name.to_owned()
    };
    run_param_rows(opts, ctrl, param_rows, &default_out, &policy, None)
}

/// Runs a Nelder-Mead `search_type = 'simplex'` optimization delegating to
/// `spyres_astero::search::simplex`, with clean per-trial isolation.
///
/// # Errors
/// Propagates inlist, parameter, backend, or evolution errors.
pub fn run_simplex_case(
    opts: &AsteroRunOptions,
) -> Result<AsteroRunReport, String> {
    let policy = policy_from_env()?;
    let ctrl = parse_search_controls(&opts.case_dir)?;
    let out_name = ctrl.simplex_output_filename.trim();
    let default_out = if out_name.is_empty() {
        "simplex_results.data".to_owned()
    } else {
        out_name.to_owned()
    };
    run_optimizer_case(opts, ctrl, &default_out, true, &policy, None)
}

/// Runs a Powell `search_type = 'newuoa'` optimization delegating to
/// `spyres_astero::search::powell_grid::newuoa_minimize`, with clean per-trial
/// isolation.
///
/// # Errors
/// Propagates inlist, parameter, backend, or evolution errors.
pub fn run_newuoa_case(
    opts: &AsteroRunOptions,
) -> Result<AsteroRunReport, String> {
    let policy = policy_from_env()?;
    let ctrl = parse_search_controls(&opts.case_dir)?;
    let out_name = ctrl.newuoa_output_filename.trim();
    let default_out = if out_name.is_empty() {
        "newuoa_results.data".to_owned()
    } else {
        out_name.to_owned()
    };
    run_optimizer_case(opts, ctrl, &default_out, false, &policy, None)
}

fn run_optimizer_case(
    opts: &AsteroRunOptions,
    ctrl: AsteroSearchControls,
    output_filename: &str,
    use_simplex: bool,
    policy: &Policy,
    pre_warnings: Option<Vec<String>>,
) -> Result<AsteroRunReport, String> {
    let header = resolve_header_path(opts);
    let mut intake_warnings = match pre_warnings {
        Some(w) => w,
        None => match check_astero_intake(&opts.case_dir, &header, policy) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("{e}");
                return Err(e);
            }
        },
    };
    let extras_decl = verify_astero_extras(&opts.case_dir)?;
    validate_param_names(&ctrl, extras_decl.set_params)?;
    validate_supported_controls(&ctrl)?;
    if ctrl.add_atmosphere {
        return Err(
            "add_atmosphere = .true. is not yet wired into GyreModel120; \
             set add_atmosphere = .false."
                .to_owned(),
        );
    }
    let code = ctrl.oscillation_code.trim();
    if !(code.eq_ignore_ascii_case("gyre")
        || code.eq_ignore_ascii_case("adipls"))
    {
        return Err(format!(
            "oscillation_code = '{code}' is not yet wired in \
             spyres-next-astero (supported: 'gyre', 'adipls')"
        ));
    }
    let (case_cfg, star_warnings, applied) =
        read_and_judge_star_config(opts, &ctrl, extras_decl, policy)?;
    intake_warnings.extend(star_warnings);
    emit_intake_warnings_stderr(policy, &intake_warnings);
    let pre_ms_req = case_cfg.pre_ms_start()?.ok_or_else(|| {
        "only create_pre_main_sequence_model = .true. starts are wired in \
         astero driver so far"
            .to_owned()
    })?;
    let base_cfg: StarConfig = case_cfg.config;
    let star_switches = format_astero_star_switches(
        &base_cfg,
        applied.core_edge_use.as_deref(),
        applied.accuracy_report.as_ref(),
    );
    let base_req = pre_ms_req;
    let max_steps = if opts.max_steps_per_trial > 0 {
        opts.max_steps_per_trial
    } else {
        case_cfg.stops.max_model_number.unwrap_or(u64::MAX)
    };
    let mesa_dir_str = opts.mesa_dir.to_string_lossy().into_owned();
    let obs_opts = ObservableOptions {
        tau: opts.tau,
        ..ObservableOptions::default()
    };

    let mut samples = Vec::new();
    let mut per_trial_steps = Vec::new();
    let mut per_trial_retries = Vec::new();
    let mut per_trial_stops = Vec::new();
    let mut last_err: Option<String> = None;
    let en_warns = std::cell::RefCell::new(Vec::<String>::new());

    let mut runner = CleanTrialRunner::new(
        base_cfg,
        |trial_id: usize,
         mut fresh_cfg: StarConfig,
         comp: crate::adapter::ResolvedComposition,
         params: &AsteroParamSet|
         -> Result<(AsteroSampleResult, u64, u64, String), String> {
            if let Some(ax) = fresh_cfg.extend_net.as_mut() {
                ax.initial_z = comp.z;
            }
            let mut trial_req = base_req.clone();
            trial_req.spec.initial_mass = params.initial_mass;
            trial_req.spec.initial_z = comp.z;
            trial_req.spec.initial_y = comp.he3 + comp.he4;
            trial_req.spec.initial_he3 = comp.he3;
            trial_req.spec.mixing_length_alpha = params.alpha;

            let start_state = build_and_relax_pre_ms(&fresh_cfg, &trial_req)
                .map_err(|e| format!("trial {trial_id} {e}"))?;
            let micro = Micro::new(&fresh_cfg)
                .map_err(|e| format!("trial {trial_id} micro init: {e}"))?;
            let fast_eos = Arc::new(
                FastEos::with_config(
                    micro.eos.chem_id().to_vec(),
                    *micro.eos.eos_config(),
                )
                .map_err(|e| format!("trial {trial_id} FastEos init: {e}"))?,
            );
            let backend =
                OscillationBackend::init(&opts.case_dir, &ctrl, &mesa_dir_str)?;
            let mut hooks = AsteroStepHooks::new(
                ctrl.clone(),
                *params,
                trial_id,
                fresh_cfg.conv,
                obs_opts,
                fast_eos,
                fresh_cfg.brunt_b_smoothing,
                opts.min_magnitude_brunt_b,
                opts.brunt_n2_coefficient,
                backend,
            )
            .with_star_max_years_for_timestep(
                fresh_cfg.mesa_controls.max_years_for_timestep,
            );
            let out = evolve_hooked::<Exact>(
                &fresh_cfg,
                start_state,
                0.0,
                max_steps,
                |_, _, _| {},
                Some(&mut hooks),
            )
            .map_err(|e| format!("trial {trial_id} evolve: {e}"))?;
            for c in &out.net_changes {
                en_warns.borrow_mut().push(format!(
                    "trial {trial_id}: {}",
                    spyres_next_star::run::format_net_change(c)
                ));
            }
            let steps = u64::try_from(out.steps.len()).unwrap_or(0);
            let retries = out.retries.total();
            let stop = hooks.stop_reason.unwrap_or(out.stop);
            if hooks.trace {
                eprintln!(
                    "ASTERO_TRACE_TRIAL trial={trial_id} steps={steps} \
                     retries_total={retries} budget={} solve={} evaluation={} \
                     event={} hook={} limit={} stop={stop}",
                    out.retries.budget,
                    out.retries.solve,
                    out.retries.evaluation,
                    out.retries.event,
                    out.retries.hook,
                    out.retries.limit,
                );
            }
            let sample = hooks.best_sample.ok_or_else(|| {
                format!(
                    "trial {trial_id} ended ({stop}) after {steps} steps with \
                     no evaluated seismic sample"
                )
            })?;
            Ok((sample, steps, retries, stop))
        },
    );

    let mut fatal_err: Option<String> = None;
    let mut eval_one = |p: &AsteroParamSet| -> f64 {
        if fatal_err.is_some() {
            return 1.0e99;
        }
        match runner.run_trial(p, &ctrl) {
            Ok((sample, steps, retries, stop)) => {
                let chi2 = sample.chi2;
                if !chi2.is_finite() {
                    let msg = format!(
                        "non-finite chi2: total={chi2} seismo={} spectro={} \
                         at stop={stop}",
                        sample.chi2_seismo, sample.chi2_spectro
                    );
                    fatal_err = Some(msg);
                    return 1.0e99;
                }
                samples.push(sample);
                per_trial_steps.push(steps);
                per_trial_retries.push(retries);
                per_trial_stops.push(stop);
                chi2
            }
            Err(e) => {
                if e.contains("non-finite chi2") {
                    fatal_err = Some(e);
                    return 1.0e99;
                }
                eprintln!("astero trial skipped: params={p:?} err={e}");
                last_err = Some(e);
                1.0e99
            }
        }
    };
    if use_simplex {
        let _ = run_simplex_search(&ctrl, &mut eval_one)?;
    } else {
        let _ = run_newuoa_search(&ctrl, &mut eval_one)?;
    }
    if let Some(err) = fatal_err {
        return Err(err);
    }
    if samples.is_empty() {
        return Err(last_err.unwrap_or_else(|| {
            "optimizer finished without producing any valid sample".to_owned()
        }));
    }
    std::fs::create_dir_all(&opts.out_dir)
        .map_err(|e| format!("failed creating out dir: {e}"))?;
    let output_path = opts.out_dir.join(output_filename);
    save_sample_results_to_file(&output_path, &ctrl, &samples, -1)
        .map_err(|e| e.to_string())?;
    let all_stops_ok = per_trial_stops.iter().all(|s| is_allowed_trial_stop(s));
    let comparison = compare_best_against_mesa(
        &samples,
        all_stops_ok,
        per_trial_stops.join(","),
        opts.mesa_ref,
    )?;
    let total_steps = per_trial_steps.iter().sum();
    let total_retries = per_trial_retries.iter().sum();
    let stop_summary = per_trial_stops.join(",");
    let run_txt = write_astero_run_txt(
        &opts.out_dir,
        if use_simplex { "simplex" } else { "newuoa" },
        samples.len(),
        total_steps,
        total_retries,
        &stop_summary,
        &output_path,
        policy,
        &intake_warnings,
    )?;
    append_astero_star_switches_line(&run_txt, &star_switches)?;
    for m in en_warns.borrow().iter() {
        append_astero_line(&run_txt, m);
    }
    append_astero_decl_line(&run_txt, &resolve_header_path(opts));
    append_astero_not_written_outputs(&run_txt, &ctrl)?;
    emit_intake_warnings_stderr(policy, &intake_warnings);
    Ok(AsteroRunReport {
        samples,
        comparison,
        total_steps,
        total_retries,
        per_trial_steps,
        per_trial_retries,
        per_trial_stops,
        output_path,
        freq_check_result: None,
    })
}

/// Runs a single-track `search_type = 'use_first_values'` case using
/// `ctrl.first_params()` and the same clean-state trial runner as
/// [`run_from_file_case`].
///
/// # Errors
/// Propagates inlist, `add_atmosphere`, `oscillation_code`, GYRE, or evolution
/// errors.
pub fn run_use_first_values_case(
    opts: &AsteroRunOptions,
) -> Result<AsteroRunReport, String> {
    let policy = policy_from_env()?;
    let ctrl = parse_search_controls(&opts.case_dir)?;
    let param_rows = vec![ctrl.first_params()];
    run_param_rows(
        opts,
        ctrl,
        param_rows,
        "use_first_values_results.data",
        &policy,
        None,
    )
}

/// Runs a complete `from_file` search case end-to-end using clean per-trial
/// state isolation (`#1457(c)`) and reports both stop/check and best `chi2`
/// vs MESA (`#1457(b)`).
///
/// # Errors
/// Returns an error string for unreadable inlists, unsupported start models,
/// `add_atmosphere = .true.`, GYRE failures, or evolution failures.
pub fn run_from_file_case(
    opts: &AsteroRunOptions,
) -> Result<AsteroRunReport, String> {
    let policy = policy_from_env()?;
    let ctrl = parse_search_controls(&opts.case_dir)?;
    run_from_file_case_inner(opts, ctrl, &policy, None)
}

fn run_from_file_case_inner(
    opts: &AsteroRunOptions,
    ctrl: AsteroSearchControls,
    policy: &Policy,
    pre_warnings: Option<Vec<String>>,
) -> Result<AsteroRunReport, String> {
    let header = resolve_header_path(opts);
    let warnings = match pre_warnings {
        Some(w) => w,
        None => match check_astero_intake(&opts.case_dir, &header, policy) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("{e}");
                return Err(e);
            }
        },
    };
    let mut param_rows = read_parameter_table(&ctrl, &opts.case_dir)?;
    if ctrl.max_num_from_file > 0 {
        let cap =
            usize::try_from(ctrl.max_num_from_file).unwrap_or(param_rows.len());
        param_rows.truncate(cap);
    }
    let out_name = ctrl.from_file_output_filename.trim();
    let default_out = if out_name.is_empty() {
        "from_file_results.data".to_owned()
    } else {
        out_name.to_owned()
    };
    run_param_rows(opts, ctrl, param_rows, &default_out, policy, Some(warnings))
}

fn run_param_rows(
    opts: &AsteroRunOptions,
    ctrl: AsteroSearchControls,
    param_rows: Vec<AsteroParamSet>,
    output_filename: &str,
    policy: &Policy,
    pre_warnings: Option<Vec<String>>,
) -> Result<AsteroRunReport, String> {
    let header = resolve_header_path(opts);
    let mut intake_warnings = match pre_warnings {
        Some(w) => w,
        None => match check_astero_intake(&opts.case_dir, &header, policy) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("{e}");
                return Err(e);
            }
        },
    };
    let extras_decl = verify_astero_extras(&opts.case_dir)?;
    validate_param_names(&ctrl, extras_decl.set_params)?;
    validate_supported_controls(&ctrl)?;
    if ctrl.add_atmosphere {
        return Err(
            "add_atmosphere = .true. is not yet wired into GyreModel120; \
             set add_atmosphere = .false."
                .to_owned(),
        );
    }
    let code = ctrl.oscillation_code.trim();
    if !(code.eq_ignore_ascii_case("gyre")
        || code.eq_ignore_ascii_case("adipls"))
    {
        return Err(format!(
            "oscillation_code = '{code}' is not yet wired in \
             spyres-next-astero (supported: 'gyre', 'adipls')"
        ));
    }

    let (case_cfg, star_warnings, applied) =
        read_and_judge_star_config(opts, &ctrl, extras_decl, policy)?;
    intake_warnings.extend(star_warnings);
    emit_intake_warnings_stderr(policy, &intake_warnings);
    let pre_ms_req = case_cfg.pre_ms_start()?.ok_or_else(|| {
        "only create_pre_main_sequence_model = .true. starts are wired in \
         astero driver so far"
            .to_owned()
    })?;
    let base_cfg: StarConfig = case_cfg.config;
    let star_switches = format_astero_star_switches(
        &base_cfg,
        applied.core_edge_use.as_deref(),
        applied.accuracy_report.as_ref(),
    );
    let base_req = pre_ms_req;
    let max_steps = if opts.max_steps_per_trial > 0 {
        opts.max_steps_per_trial
    } else {
        case_cfg.stops.max_model_number.unwrap_or(u64::MAX)
    };
    let mesa_dir_str = opts.mesa_dir.to_string_lossy().into_owned();
    let obs_opts = ObservableOptions {
        tau: opts.tau,
        ..ObservableOptions::default()
    };

    let en_warns = std::cell::RefCell::new(Vec::<String>::new());
    let mut runner = CleanTrialRunner::new(
        base_cfg,
        |trial_id: usize,
         mut fresh_cfg: StarConfig,
         comp: crate::adapter::ResolvedComposition,
         params: &AsteroParamSet|
         -> Result<
            (
                AsteroSampleResult,
                u64,
                u64,
                String,
                Option<FreqCheckResult>,
            ),
            String,
        > {
            if let Some(ax) = fresh_cfg.extend_net.as_mut() {
                ax.initial_z = comp.z;
            }
            let mut trial_req = base_req.clone();
            trial_req.spec.initial_mass = params.initial_mass;
            trial_req.spec.initial_z = comp.z;
            trial_req.spec.initial_y = comp.he3 + comp.he4;
            trial_req.spec.initial_he3 = comp.he3;
            trial_req.spec.mixing_length_alpha = params.alpha;

            let start_state = build_and_relax_pre_ms(&fresh_cfg, &trial_req)
                .map_err(|e| format!("trial {trial_id} {e}"))?;
            let micro = Micro::new(&fresh_cfg)
                .map_err(|e| format!("trial {trial_id} micro init: {e}"))?;
            let fast_eos = Arc::new(
                FastEos::with_config(
                    micro.eos.chem_id().to_vec(),
                    *micro.eos.eos_config(),
                )
                .map_err(|e| format!("trial {trial_id} FastEos init: {e}"))?,
            );
            let backend =
                OscillationBackend::init(&opts.case_dir, &ctrl, &mesa_dir_str)?;
            let mut hooks = AsteroStepHooks::new(
                ctrl.clone(),
                *params,
                trial_id,
                fresh_cfg.conv,
                obs_opts,
                fast_eos,
                fresh_cfg.brunt_b_smoothing,
                opts.min_magnitude_brunt_b,
                opts.brunt_n2_coefficient,
                backend,
            )
            .with_star_max_years_for_timestep(
                fresh_cfg.mesa_controls.max_years_for_timestep,
            );

            let out = evolve_hooked::<Exact>(
                &fresh_cfg,
                start_state,
                0.0,
                max_steps,
                |_, _, _| {},
                Some(&mut hooks),
            )
            .map_err(|e| format!("trial {trial_id} evolve: {e}"))?;
            for c in &out.net_changes {
                en_warns.borrow_mut().push(format!(
                    "trial {trial_id}: {}",
                    spyres_next_star::run::format_net_change(c)
                ));
            }

            let steps = u64::try_from(out.steps.len()).unwrap_or(0);
            let retries = out.retries.total();
            let stop = hooks.stop_reason.unwrap_or(out.stop);
            if hooks.trace {
                eprintln!(
                    "ASTERO_TRACE_TRIAL trial={trial_id} steps={steps} \
                     retries_total={retries} budget={} solve={} evaluation={} \
                     event={} hook={} limit={} stop={stop}",
                    out.retries.budget,
                    out.retries.solve,
                    out.retries.evaluation,
                    out.retries.event,
                    out.retries.hook,
                    out.retries.limit,
                );
            }
            let fc_res = if let Some(spec) = opts.freq_check {
                let (end_cfg, end_micro, end_species, end_eos) =
                    reload_end_micro_if_extended(
                        &fresh_cfg,
                        &micro,
                        &micro.net.species,
                        &hooks.fast_eos,
                        &out.net_changes,
                    )?;
                let (end_derived, end_net) =
                    end_micro.evaluate(&out.final_state).map_err(|e| {
                        format!("trial {trial_id} final micro: {e}")
                    })?;
                let brunt_b = composition_term::<Exact>(
                    &out.final_state,
                    &end_derived,
                    &end_eos,
                    end_cfg.brunt_b_smoothing,
                )?;
                let obs = AsteroObservables::from_state(
                    &out.final_state,
                    &end_derived,
                    &end_species,
                    None,
                    &obs_opts,
                );
                let r_phot_cm =
                    obs.radius_rsun * spyres_next_star::consts::R_SUN;
                let (gm, _) = build_gyre_model_for_star(
                    &out.final_state,
                    &end_derived,
                    &end_net,
                    end_cfg.conv,
                    &brunt_b,
                    r_phot_cm,
                    ctrl.add_atmosphere,
                    ctrl.keep_surface_point,
                    ctrl.add_center_point,
                    opts.min_magnitude_brunt_b,
                    opts.brunt_n2_coefficient,
                )?;
                let modes = hooks.backend.freqs_for_el(
                    &gm,
                    spec.el,
                    &ctrl,
                    obs.delta_nu_uhz,
                )?;
                Some(verify_expected_mode(&modes, &spec))
            } else {
                None
            };
            let sample = hooks.best_sample.ok_or_else(|| {
                format!(
                    "trial {trial_id} ended ({stop}) after {steps} steps with \
                     no evaluated seismic sample"
                )
            })?;
            Ok((sample, steps, retries, stop, fc_res))
        },
    );

    let mut samples = Vec::with_capacity(param_rows.len());
    let mut per_trial_steps = Vec::with_capacity(param_rows.len());
    let mut per_trial_retries = Vec::with_capacity(param_rows.len());
    let mut per_trial_stops = Vec::with_capacity(param_rows.len());
    let mut freq_check_result = None;
    for p in &param_rows {
        let (sample, steps, retries, stop, fc) = runner.run_trial(p, &ctrl)?;
        samples.push(sample);
        per_trial_steps.push(steps);
        per_trial_retries.push(retries);
        per_trial_stops.push(stop);
        if fc.is_some() {
            freq_check_result = fc;
        }
    }

    std::fs::create_dir_all(&opts.out_dir)
        .map_err(|e| format!("failed creating out dir: {e}"))?;
    let output_path = opts.out_dir.join(output_filename);
    save_sample_results_to_file(&output_path, &ctrl, &samples, -1)
        .map_err(|e| e.to_string())?;

    let all_stops_ok = per_trial_stops.iter().all(|s| is_allowed_trial_stop(s));
    let stop_summary = per_trial_stops.join(",");
    let comparison = compare_best_against_mesa(
        &samples,
        all_stops_ok,
        stop_summary,
        opts.mesa_ref,
    )?;
    let total_steps = per_trial_steps.iter().sum();
    let total_retries = per_trial_retries.iter().sum();
    let run_txt = write_astero_run_txt(
        &opts.out_dir,
        &ctrl.search_type,
        samples.len(),
        total_steps,
        total_retries,
        &comparison.stop_reason,
        &output_path,
        policy,
        &intake_warnings,
    )?;
    append_astero_star_switches_line(&run_txt, &star_switches)?;
    for m in en_warns.borrow().iter() {
        append_astero_line(&run_txt, m);
    }
    let case_name = opts
        .case_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("astero");
    let own_line = format_search_chi2_own_check(
        case_name,
        comparison.best_chi2,
        extras_decl.chi2_bounds,
    );
    println!("{own_line}");
    append_astero_line(&run_txt, &own_line);
    append_astero_decl_line(&run_txt, &resolve_header_path(opts));
    append_astero_not_written_outputs(&run_txt, &ctrl)?;
    emit_intake_warnings_stderr(policy, &intake_warnings);
    Ok(AsteroRunReport {
        samples,
        comparison,
        total_steps,
        total_retries,
        per_trial_steps,
        per_trial_retries,
        per_trial_stops,
        output_path,
        freq_check_result,
    })
}

#[cfg(test)]
mod own_check_tests {
    use super::format_search_chi2_own_check;

    #[test]
    fn search_chi2_own_check_emits_good_bad_and_none() {
        assert!(format_search_chi2_own_check(
            "alpha_search",
            5.0,
            Some((1.0, 15.0))
        )
        .starts_with("own_check alpha_search good "));
        assert!(format_search_chi2_own_check(
            "alpha_search",
            1.0,
            Some((1.0, 15.0))
        )
        .starts_with("own_check alpha_search bad "));
        assert!(format_search_chi2_own_check(
            "alpha_search",
            15.0,
            Some((1.0, 15.0))
        )
        .starts_with("own_check alpha_search bad "));
        assert!(format_search_chi2_own_check(
            "alpha_search",
            f64::NAN,
            Some((1.0, 15.0))
        )
        .starts_with("own_check alpha_search bad "));
        assert_eq!(
            format_search_chi2_own_check("alpha_search", 5.0, None),
            "own_check alpha_search none - -"
        );
    }

    #[test]
    fn append_astero_star_switches_line_errors_on_missing_file() {
        let missing = std::env::temp_dir()
            .join("spyres_astero_missing_run_txt_does_not_exist/run.txt");
        assert!(super::append_astero_star_switches_line(
            &missing,
            "star_defaults_switches: burn_row_compose=true"
        )
        .is_err());
    }

    #[test]
    fn astero_allowed_star_env_includes_mesh_smooth_and_mix_heat_keys() {
        for &key in spyres_next_lab::star_run::MESH_SMOOTH_STAR_ENV {
            assert!(
                spyres_next_lab::star_run::UNIFIED_STAR_ENV.contains(&key),
                "missing {key} in UNIFIED_STAR_ENV"
            );
        }
        for &key in spyres_next_lab::star_run::MIX_HEAT_STAR_ENV {
            assert!(
                spyres_next_lab::star_run::UNIFIED_STAR_ENV.contains(&key),
                "missing {key} in UNIFIED_STAR_ENV"
            );
        }
    }

    #[test]
    fn format_astero_star_switches_includes_accuracy_report() {
        use spyres_next_engine::dial::Accuracy;
        use spyres_next_star::accuracy::{
            apply_accuracy_dial_with_primary, AccuracyFactors,
        };
        use spyres_next_star::recipe::StarConfig;
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.accuracy = AccuracyFactors {
            steps: Accuracy::Two,
            layers: Accuracy::Four,
            solver: Accuracy::One,
        };
        let rep = apply_accuracy_dial_with_primary(&mut cfg, Accuracy::Four)
            .unwrap()
            .expect("report");
        let txt = super::format_astero_star_switches(
            &cfg,
            Some("where_it_applies"),
            Some(&rep),
        );
        assert!(
            txt.contains("accuracy_dial: A=4 steps=2 layers=4 solver=1"),
            "{txt}"
        );
        assert!(
            txt.contains("accuracy_scale: star.varcontrol_target"),
            "{txt}"
        );
        assert!(
            txt.contains("defaults: unified (runner = astero_run)"),
            "{txt}"
        );
        assert!(txt.contains("core_edge: where_it_applies"), "{txt}");
    }

    #[test]
    fn unified_four_runners_match_outside_written_allowlist() {
        use super::{AsteroRunOptions, AsteroSearchControls};
        use spyres_next_lab::binary_run::{
            prepare_binary_star_config_with_decl_and_pairs, BinaryRunOptions,
        };
        use spyres_next_lab::intake::levels::Policy;
        use spyres_next_lab::intake::CaseConfig;
        use spyres_next_lab::star_run::{
            prepare_multi_star_config, prepare_run_config,
        };
        use spyres_next_star::recipe::{CoreEdgeUse, StarConfig};
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        let mesa_dir = spyres_utils::resolve_mesa_test_inputs_dir();
        let tmp = std::env::temp_dir().join(format!(
            "spyres_unified_four_runners_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("src")).expect("mkdir src");
        let extras_src = std::env::var_os("MESA_DIR")
            .map(PathBuf::from)
            .filter(|p| {
                p.join(
                    "astero/test_suite/example_astero/src/run_star_extras.f90",
                )
                .is_file()
            })
            .unwrap_or_else(|| mesa_dir.clone())
            .join("astero/test_suite/example_astero/src/run_star_extras.f90");
        std::fs::copy(&extras_src, tmp.join("src/run_star_extras.f90"))
            .expect("copy example_astero run_star_extras.f90");
        let inlist = tmp.join("inlist");
        std::fs::write(
            &inlist,
            "&star_job\n/\n&kap\n  zbase = 0.02\n/\n&controls\n/\n",
        )
        .expect("write inlist");
        let out_dir = tmp.join("out");
        std::fs::create_dir_all(&out_dir).expect("mkdir out");

        let to_map = |c: &StarConfig| -> BTreeMap<String, String> {
            c.settings()
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect()
        };

        // 1. Real case_run config preparation.
        let mut c_case =
            CaseConfig::read(&inlist, &mesa_dir).expect("read case");
        let prep_case = prepare_run_config(&mut c_case, &[], 0.02)
            .expect("prepare_run_config");

        // 2. Real multi_stars_run config preparation.
        let mut c_multi =
            CaseConfig::read(&inlist, &mesa_dir).expect("read multi");
        let prep_multi = prepare_multi_star_config(&mut c_multi, &[], 0.02)
            .expect("prepare_multi_star_config");

        // 3. Real astero_run config preparation.
        let astero_opts = AsteroRunOptions {
            case_dir: tmp.clone(),
            header_inlist: PathBuf::from("inlist"),
            mesa_dir: mesa_dir.clone(),
            out_dir,
            max_steps_per_trial: 0,
            mesa_ref: None,
            min_magnitude_brunt_b: 0.0,
            brunt_n2_coefficient: 1.0,
            tau: (1.0, 2.0 / 3.0),
            freq_check: None,
        };
        let astero_ctrl = AsteroSearchControls::default();
        let policy = Policy::default();
        let (c_astero, _warnings, applied_astero) =
            super::read_and_judge_star_config_with_pairs(
                &astero_opts,
                &astero_ctrl,
                &super::KNOWN_EXTRAS_DECLARATIONS[0],
                &policy,
                &[],
            )
            .expect("read_and_judge_star_config_with_pairs");
        assert!(applied_astero
            .run_txt_lines
            .iter()
            .any(|l| l == "defaults: unified (runner = astero_run)"));

        // 4. Real binary_run config preparation (with do_rlof = false so no
        // mass change occurs and eps_mdot_factor stays matched at 0.0).
        let mut bin_opts = BinaryRunOptions::default();
        bin_opts.do_rlof = false;
        let bin_decl =
            super::hook_declaration_for(&super::KNOWN_EXTRAS_DECLARATIONS[0]);
        let (_c_bin, prep_bin) =
            prepare_binary_star_config_with_decl_and_pairs(
                &inlist,
                &mesa_dir,
                &bin_opts,
                Some(&bin_decl),
                false,
                &[],
            )
            .expect("prepare_binary_star_config_with_decl_and_pairs");
        assert!(prep_bin
            .applied
            .run_txt_lines
            .iter()
            .any(|l| l == "defaults: unified (runner = binary_run)"));

        let _ = std::fs::remove_dir_all(&tmp);

        for (label, c) in [
            ("case", &prep_case.cfg),
            ("multi", &prep_multi.cfg),
            ("astero", &c_astero.config),
            ("binary", &prep_bin.cfg),
        ] {
            assert!(c.bdf2_burn, "{label} bdf2_burn must be true");
            assert_eq!(
                c.core_edge_use,
                CoreEdgeUse::WhereItApplies,
                "{label} core_edge_use must be WhereItApplies"
            );
        }

        let m_case = to_map(&prep_case.cfg);
        assert_eq!(m_case, to_map(&prep_multi.cfg), "multi must equal case");

        // Written allowlist for Astero vs Case (checked both ways):
        // empty now that astero_run wires auto_extend_net.
        let astero_allowlist: &[&str] = &[];
        let m_astero = to_map(&c_astero.config);
        for (k, v) in &m_case {
            if m_astero.get(k) != Some(v) {
                assert!(
                    astero_allowlist.contains(&k.as_str()),
                    "unexpected astero diff key: {k} (case={v}, astero={:?})",
                    m_astero.get(k)
                );
            }
        }
        for &k in astero_allowlist {
            assert!(
                m_case.get(k) != m_astero.get(k),
                "stale astero allowlist entry {k}: case == astero == {:?}",
                m_case.get(k)
            );
        }

        // Written allowlist for Binary vs Case (checked both ways).
        // `eps_mdot_factor` is NOT on it (one rule sets 1.0 whenever mass
        // changes for all runners). On a default inlist both runners also use
        // `energy_form = TotalEnergy` (MESA's default `dedt`), though
        // `binary_run` overrides an inlist `eps_grav` to `TotalEnergy` as our
        // choice.
        let binary_allowlist: &[&str] =
            &["external_mass_change", "first_model_of_run"];
        let m_bin = to_map(&prep_bin.cfg);
        let diffs: Vec<String> = m_case
            .iter()
            .filter_map(|(k, v)| (m_bin.get(k) != Some(v)).then(|| k.clone()))
            .collect();
        for k in &diffs {
            assert!(
                binary_allowlist.contains(&k.as_str()),
                "unexpected binary diff key: {k} (case={}, bin={})",
                m_case[k],
                m_bin[k]
            );
        }
        for &k in binary_allowlist {
            assert!(
                m_case.get(k) != m_bin.get(k),
                "stale allowlist entry {k}: case == bin == {:?}",
                m_case.get(k)
            );
        }
    }

    #[test]
    fn reload_end_micro_if_extended_switches_to_final_extended_net() {
        use spyres_next_eos::fast::FastEos;
        use spyres_next_star::recipe::StarConfig;
        use spyres_next_star::run::Micro;
        use std::sync::Arc;

        let cfg = StarConfig::new("basic.net", 0.02, 1.89);
        let micro = Micro::new(&cfg).expect("basic micro");
        let species = (*micro.net.species).clone();
        let fast_eos = Arc::new(
            FastEos::with_config(
                micro.eos.chem_id().to_vec(),
                *micro.eos.eos_config(),
            )
            .expect("basic fast_eos"),
        );

        let (c0, _, s0, e0) = super::reload_end_micro_if_extended(
            &cfg,
            &micro,
            &species,
            &fast_eos,
            &[],
        )
        .expect("no-change reload ok");
        assert_eq!(c0.net_name, "basic.net");
        assert_eq!(s0.n(), species.n());
        assert_eq!(e0.chem_id(), fast_eos.chem_id());

        let changes = [spyres_next_star::extend_net::NetChange {
            after_model: 42,
            star_age_yr: 0.0,
            from: "basic.net".to_owned(),
            to: "co_burn.net".to_owned(),
            max_group_change: 0.0,
            dt_next: (100.0, 20.0),
            wall_s: 0.1,
        }];
        let (c1, m1, s1, e1) = super::reload_end_micro_if_extended(
            &cfg, &micro, &species, &fast_eos, &changes,
        )
        .expect("extended reload ok");
        assert_eq!(c1.net_name, "co_burn.net");
        assert_eq!(s1.n(), m1.net.species.n());
        assert_ne!(s1.n(), species.n());
        assert_eq!(e1.chem_id(), m1.eos.chem_id());
    }
}
