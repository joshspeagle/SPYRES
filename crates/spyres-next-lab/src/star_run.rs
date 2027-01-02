// SPDX-License-Identifier: GPL-3.0-or-later
//! Runs the first-star recipe from a `.mod` starting model (default when
//! `STAR_INLISTS` loads a `.mod` and `STAR_START_LATE` is off) or from a
//! captured start state: the body of the `star_run` binary, in the library so
//! that other binaries can run it.
//!
//! Usage: `star_run <snapshot dir> <out dir> <mode> <max steps> [xc_stop]
//! [net] [zbase] [alpha]`, where `mode` is `frozen-dt` (take the frozen
//! run's steps from the snapshot's history, then error control) or
//! `control[-lte][:tolerance]` (error control from the start, starting at
//! the frozen first step; `-lte` for the local-error estimate). Writes `LOGS/history.data`, `steps.tsv` and
//! `run.txt` (settings, what is missing, work, timing); with
//! `STAR_PROFILE_INTERVAL=N` also `profiles/` (the start, every N-th model
//! and the last; none by default).

use std::fmt::Write as _;
use std::path::Path;

use crate::intake::CaseConfig;
use spyres_next_net::a21::A21Balance;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::hooks::StarHooks;
use spyres_next_star::recipe::CorrectorPass;
use spyres_next_star::response::ResponseCorrector;
use spyres_next_star::run::{
    evolve_hooked_stoppable, load_start_for, render_history_header,
    render_history_row,
};
use spyres_next_star::species::Species;
use spyres_next_star::StarConfig;

/// Number of steps needed to evolve from `first_model` (inclusive) through
/// `max_model_number` (inclusive), matching MESA's stop check
/// (`do_one_utils.f90:798`: stops once `model_number >= max_model_number`).
/// MESA judges the limit only after a step (`run_star_support.f90:210-211`),
/// so a run takes at least one step even when its start model is already
/// at the limit.
/// Returns the termination string reported by `own_check`: `"max_model_number"`
/// when `StopKind::StepLimit` fired because of the case's own
/// `max_model_number` / `steps_to_take_before_terminate` limit rather than
/// the caller's `arg_max_steps`.
const fn effective_own_check_stop(
    stop_kind: spyres_next_star::run::StopKind,
    raw_stop: &str,
    model_limit_steps: Option<u64>,
    arg_max_steps: u64,
) -> &str {
    if matches!(stop_kind, spyres_next_star::run::StopKind::StepLimit) {
        if let Some(ms) = model_limit_steps {
            if ms <= arg_max_steps {
                return "max_model_number";
            }
        }
    }
    raw_stop
}

const fn max_steps_for_model_limit(
    first_model: u64,
    max_model_number: u64,
) -> u64 {
    let n = max_model_number.saturating_sub(first_model.saturating_sub(1));
    if n == 0 {
        1
    } else {
        n
    }
}

/// Formats the single canonical summary line emitted for every run:
/// `own_check <case> <good|bad|stop_ok|stop_wrong|none> <values> <limits>`.
///
/// The verdict is read strictly from `ending.verdict` (never guessed from
/// free text in `ending.lines` or `err_msg`). When `ending.verdict` is
/// `None` (or there is no ending) and `required_codes` is non-empty, the
/// actual termination code is compared against `required_codes` to emit
/// `stop_ok` or `stop_wrong`. Non-check hook errors report `none` with the
/// error message.
#[must_use]
pub fn format_own_check_line_with_required(
    case_name: &str,
    stop_kind: spyres_next_star::run::StopKind,
    ending: Option<&spyres_next_star::hooks::Ending>,
    err_msg: Option<&str>,
    actual_stop: &str,
    required_codes: &[String],
) -> String {
    format_own_check_line_with_hook_code(
        case_name,
        stop_kind,
        ending,
        err_msg,
        actual_stop,
        spyres_next_star::hooks::HookTerminationCode::FromMessage,
        required_codes,
    )
}

/// As [`format_own_check_line_with_required`], also carrying the terminating
/// hook's declared MESA `termination_code`
/// ([`spyres_next_star::hooks::HookTerminationCode`]).
#[must_use]
pub fn format_own_check_line_with_hook_code(
    case_name: &str,
    stop_kind: spyres_next_star::run::StopKind,
    ending: Option<&spyres_next_star::hooks::Ending>,
    err_msg: Option<&str>,
    actual_stop: &str,
    hook_code: spyres_next_star::hooks::HookTerminationCode,
    required_codes: &[String],
) -> String {
    use spyres_next_star::hooks::CheckVerdict;
    let case = sanitize_own_check_token(case_name);
    if stop_kind == spyres_next_star::run::StopKind::External {
        return format!("own_check {case} none - stopped_from_outside");
    }
    let format_ending = |e: &spyres_next_star::hooks::Ending| {
        let values = if e.values.is_empty() {
            "-".to_owned()
        } else {
            e.values
                .iter()
                .map(|(k, x)| format!("{k}={x:e}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let limits = if e.lines.is_empty() {
            "-".to_owned()
        } else {
            e.lines
                .iter()
                .map(|l| l.replace(['\r', '\n'], " "))
                .collect::<Vec<_>>()
                .join("; ")
        };
        let limits = if let Some(err) = err_msg {
            let err_clean = err.replace(['\r', '\n'], " ");
            if limits == "-" {
                err_clean
            } else {
                format!("{limits}; {err_clean}")
            }
        } else {
            limits
        };
        (values, limits)
    };
    if let Some(e) = ending {
        if e.verdict != CheckVerdict::None {
            let (values, limits) = format_ending(e);
            let verdict = match e.verdict {
                CheckVerdict::Passed => "good",
                CheckVerdict::Failed => "bad",
                CheckVerdict::None => unreachable!(),
            };
            return format!("own_check {case} {verdict} {values} {limits}");
        }
    }
    if err_msg.is_none() && !required_codes.is_empty() {
        let non_empty_req: Vec<&str> = required_codes
            .iter()
            .map(|r| r.trim())
            .filter(|r| !r.is_empty())
            .collect();
        if non_empty_req.is_empty() {
            if let Some(e) = ending {
                let (values, limits) = format_ending(e);
                let limits = if limits == "-" {
                    "no required code".to_owned()
                } else {
                    format!("{limits}; no required code")
                };
                return format!("own_check {case} none {values} {limits}");
            }
            return format!("own_check {case} none - no required code");
        }
        let (actual_code, matched) = match (stop_kind, hook_code) {
            (
                spyres_next_star::run::StopKind::CaseHook,
                spyres_next_star::hooks::HookTerminationCode::Unset,
            ) => {
                // `run_star_support.f90:831`: when `s% termination_code == 0`,
                // MESA skips `required_termination_code_string`.
                ("unset", true)
            }
            (
                spyres_next_star::run::StopKind::CaseHook,
                spyres_next_star::hooks::HookTerminationCode::Fixed(code),
            ) => (
                code,
                non_empty_req.iter().any(|r| code.eq_ignore_ascii_case(r)),
            ),
            _ => {
                let code =
                    normalize_actual_termination_code(stop_kind, actual_stop);
                (
                    code,
                    non_empty_req.iter().any(|r| code.eq_ignore_ascii_case(r)),
                )
            }
        };
        let verdict = if matched { "stop_ok" } else { "stop_wrong" };
        let req_tok = non_empty_req
            .iter()
            .map(|r| sanitize_own_check_token(r))
            .collect::<Vec<_>>()
            .join(",");
        let actual_tok = sanitize_own_check_token(actual_code);
        return format!(
            "own_check {case} {verdict} actual={actual_tok} \
             required={req_tok}"
        );
    }
    if let Some(e) = ending {
        let (values, limits) = format_ending(e);
        return format!("own_check {case} none {values} {limits}");
    }
    if let Some(err) = err_msg {
        let err_clean = err.replace(['\r', '\n'], " ");
        return format!("own_check {case} none - {err_clean}");
    }
    format!("own_check {case} none - -")
}

/// Returns whether a formatted `own_check` summary line represents a failure
/// for the run's [`spyres_next_star::run::StopKind`].
///
/// External stops never fail. `"bad"` always fails. `"stop_wrong"` fails
/// unless the caller's own step cap (`caller_step_limit`) stopped the run
/// (`control N` smokes). Case `max_model_number` stops keep
/// `caller_step_limit == false` and fail with `rc=1`.
#[must_use]
fn own_check_failed_for_stop(
    line: &str,
    stop_kind: spyres_next_star::run::StopKind,
    caller_step_limit: bool,
) -> bool {
    if stop_kind == spyres_next_star::run::StopKind::External {
        return false;
    }
    let mut parts = line.split_whitespace();
    match (parts.next(), parts.next(), parts.next()) {
        (Some("own_check"), Some(_), Some("bad")) => true,
        (Some("own_check"), Some(_), Some("stop_wrong")) => !caller_step_limit,
        _ => false,
    }
}

/// Formats the single canonical summary line without
/// `required_termination_code_string` comparison.
#[must_use]
pub fn format_own_check_line(
    case_name: &str,
    stop_kind: spyres_next_star::run::StopKind,
    ending: Option<&spyres_next_star::hooks::Ending>,
    err_msg: Option<&str>,
) -> String {
    format_own_check_line_with_required(
        case_name,
        stop_kind,
        ending,
        err_msg,
        "",
        &[],
    )
}

fn normalize_actual_termination_code(
    stop_kind: spyres_next_star::run::StopKind,
    actual_stop: &str,
) -> &str {
    use spyres_next_star::run::StopKind;
    let trimmed = actual_stop.trim();
    match stop_kind {
        StopKind::CaseStop => {
            let before_colon =
                trimmed.split_once(':').map_or(trimmed, |(h, _)| h).trim();
            let before_paren = before_colon
                .split_once('(')
                .map_or(before_colon, |(h, _)| h)
                .trim();
            let raw = before_paren.split_whitespace().next().unwrap_or("");
            spyres_next_star::stops::mesa_termination_code(raw).unwrap_or(raw)
        }
        StopKind::NearZamsRotation => "Lnuc_div_L_zams_limit",
        StopKind::CaseHook => trimmed
            .strip_prefix("case hook:")
            .map_or(trimmed, str::trim),
        _ => trimmed,
    }
}

fn sanitize_own_check_token(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "unknown".to_owned();
    }
    trimmed
        .chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect()
}

/// Whether `source` begins a fresh run (`.mod` or default ZAMS model,
/// `star/private/evolve.f90:1883`) rather than resuming from a capture.
fn is_first_model_of_run(
    source: Option<&crate::intake::start::StartSource>,
) -> bool {
    matches!(
        source,
        Some(
            crate::intake::start::StartSource::SavedMod { .. }
                | crate::intake::start::StartSource::Zams { .. }
                | crate::intake::start::StartSource::PreMs { .. }
                | crate::intake::start::StartSource::InitialModel { .. }
        )
    )
}

/// The capture's own history: the single `trace/LOGS*/history.data` (a
/// case may name its log directory, as `LOGS_<suffix>`).
///
/// # Errors
///
/// Returns a message when no such history exists, or more than one does.
fn trace_history(
    dir: &Path,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let trace = dir.join("trace");
    let mut found = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&trace) {
        for e in entries {
            let e = e?;
            let logs = e.file_name().to_string_lossy().starts_with("LOGS");
            let h = e.path().join("history.data");
            if logs && h.is_file() {
                found.push(h);
            }
        }
    }
    found.sort();
    match found.len() {
        1 => Ok(found.swap_remove(0)),
        0 => Err(format!(
            "the capture has no trace history ({}/LOGS*/history.data)",
            trace.display()
        )
        .into()),
        _ => Err(format!(
            "more than one history under {}/LOGS* ({}); give one with \
             STAR_DT_HISTORY",
            trace.display(),
            found
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
        .into()),
    }
}

/// The frozen steps (s) from the step that made `first_model` on, looked
/// up by model number in a history: the step that made model `m` is the
/// age from the row of model `m - 1` (age 0 before model 1). Steps run
/// while the models stay consecutive; a history without the step that
/// made `first_model` is refused.
fn frozen_dts(
    env: &Env,
    dir: &Path,
    first_model: u64,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    // `STAR_DT_HISTORY=<history.data>`: take the frozen steps from another
    // run's history (e.g. the full reference run when the capture window
    // ends early).
    let path = match env.raw("STAR_DT_HISTORY") {
        Some(p) => std::path::PathBuf::from(p),
        None => trace_history(dir)?,
    };
    let text = std::fs::read_to_string(&path)?;
    let lines: Vec<&str> = text.lines().collect();
    let names: Vec<&str> = lines[5].split_whitespace().collect();
    let col =
        |name: &'static str| names.iter().position(|n| *n == name).ok_or(name);
    let (ia, im) = (col("star_age")?, col("model_number")?);
    let mut by_model = std::collections::BTreeMap::new();
    let mut prev: Option<(u64, f64)> = None;
    for l in &lines[6..] {
        let w: Vec<&str> = l.split_whitespace().collect();
        let m: u64 = w.get(im).ok_or("row")?.parse()?;
        let age: f64 = w.get(ia).ok_or("row")?.replace('D', "E").parse()?;
        let made_from = match prev {
            None if m == 1 => Some(0.0),
            Some((pm, pa)) if pm + 1 == m => Some(pa),
            _ => None,
        };
        match made_from {
            Some(a0) => {
                by_model.insert(m, (age - a0) * spyres_next_star::consts::YEAR)
            }
            None => by_model.remove(&m),
        };
        prev = Some((m, age));
    }
    let out: Vec<f64> = (first_model..)
        .map_while(|m| by_model.get(&m).copied())
        .collect();
    if out.is_empty() {
        let range = match (by_model.keys().next(), by_model.keys().last()) {
            (Some(a), Some(b)) => format!("steps that made models {a} to {b}"),
            _ => "no steps".to_owned(),
        };
        return Err(format!(
            "the dt history {} has no step that made model {first_model} \
             ({range}); give one with STAR_DT_HISTORY",
            path.display()
        )
        .into());
    }
    Ok(out)
}

fn init_start_rotation_if_needed(
    cfg: &StarConfig,
    state: &mut spyres_next_engine::state::State,
) -> Result<(), Box<dyn std::error::Error>> {
    if state.j_rot.is_some() {
        return Ok(());
    }
    let Some(run) = &cfg.rotation_run else {
        return Ok(());
    };
    let Some((rot, _)) = cfg.rotation else {
        return Ok(());
    };
    let sp =
        Species::of_net_in_dir(&cfg.net_name, cfg.special_rates.dir.as_deref())
            .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
    let omega_crit = if run.near_zams.is_none()
        && matches!(
            run.start,
            Some(
                spyres_next_star::rotation_run::UniformOmega::OmegaDivOmegaCrit(
                    _
                )
            )
        ) {
        let micro = spyres_next_star::run::Micro::new(cfg)?;
        Some(spyres_next_star::rotation_run::eval_start_omega_crit(
            cfg,
            state,
            &sp,
            &micro.kap,
            &rot.controls,
        )?)
    } else {
        None
    };
    run.start_rotation_with_omega_crit(
        state,
        &rot.controls,
        omega_crit,
        cfg.receipts.as_ref(),
    )?;
    Ok(())
}

fn run_relax_composition(
    cfg: &StarConfig,
    spec: &crate::intake::start::RelaxCompositionSpec,
    loaded: &mut spyres_next_star::init_mod::LoadedModel,
    first_model_of_run: bool,
    run_txt: &Path,
    stop_flag: &std::sync::atomic::AtomicBool,
    relax_log: &mut Vec<String>,
) -> Result<bool, Box<dyn std::error::Error>> {
    use spyres_next_star::relax::RelaxOp as _;
    let sp =
        Species::of_net_in_dir(&cfg.net_name, cfg.special_rates.dir.as_deref())
            .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
    let (profiles, max_norm_err) =
        spyres_next_star::relax_ops::parse_composition_profile_with_norm(
            &spec.path,
            sp.n(),
        )?;
    let mut op = spyres_next_star::relax_ops::RelaxComposition::new(
        spec.num_steps,
        spec.timescale_s,
        profiles,
    )?
    .with_max_norm_err(max_norm_err);
    if let Some(err) = op.max_norm_err() {
        relax_log
            .push(format!("relax_composition_max_row_norm_err: {err:.3e}"));
    }
    let mut rcfg = crate::intake::start::relax_config(cfg);
    rcfg.first_model_of_run = first_model_of_run;
    let (ro, _) = spyres_next_star::relax::relax_live::<Exact>(
        &rcfg,
        loaded.state.clone(),
        &mut op,
        Some(run_txt),
        Some(stop_flag),
    )?;
    relax_log.extend(ro.progress_lines);
    eprintln!(
        "relax {}: {} steps, wall {:.2} s ({}); second attempts {} ({} converged)",
        op.name(),
        ro.steps,
        ro.wall_s,
        ro.stop,
        ro.second_attempts.0,
        ro.second_attempts.1
    );
    loaded.state = ro.final_state;
    loaded.dt_next = Some(loaded.state.dt);
    Ok(ro.steps > 0)
}

fn run_relax_angular_momentum(
    cfg: &StarConfig,
    spec: &crate::intake::start::RelaxAngularMomentumSpec,
    loaded: &mut spyres_next_star::init_mod::LoadedModel,
    first_model_of_run: bool,
    run_txt: &Path,
    stop_flag: &std::sync::atomic::AtomicBool,
    relax_log: &mut Vec<String>,
) -> Result<bool, Box<dyn std::error::Error>> {
    use spyres_next_star::relax::RelaxOp as _;
    let profile =
        spyres_next_star::relax_ops::parse_scalar_profile(&spec.path)?;
    let mut op = spyres_next_star::relax_ops::RelaxAngularMomentum::new(
        profile,
        spec.timescale_yr,
        spec.max_dt_yr,
        spec.num_timescales,
        spec.max_steps,
        spec.constant_omega_center,
    )?;
    let mut rcfg = crate::intake::start::relax_config(cfg);
    rcfg.first_model_of_run = first_model_of_run;
    let (ro, _) = spyres_next_star::relax::relax_live::<Exact>(
        &rcfg,
        loaded.state.clone(),
        &mut op,
        Some(run_txt),
        Some(stop_flag),
    )?;
    relax_log.extend(ro.progress_lines);
    eprintln!(
        "relax {}: {} steps, wall {:.2} s ({}); second attempts {} ({} converged)",
        op.name(),
        ro.steps,
        ro.wall_s,
        ro.stop,
        ro.second_attempts.0,
        ro.second_attempts.1
    );
    loaded.state = ro.final_state;
    loaded.dt_next = Some(loaded.state.dt);
    Ok(ro.steps > 0)
}

fn run_relax_entropy(
    cfg: &StarConfig,
    spec: &crate::intake::start::RelaxEntropySpec,
    loaded: &mut spyres_next_star::init_mod::LoadedModel,
    first_model_of_run: bool,
    run_txt: &Path,
    stop_flag: &std::sync::atomic::AtomicBool,
    relax_log: &mut Vec<String>,
) -> Result<bool, Box<dyn std::error::Error>> {
    use spyres_next_star::relax::RelaxOp as _;
    let profile =
        spyres_next_star::relax_ops::parse_scalar_profile(&spec.path)?;
    let mut op = spyres_next_star::relax_ops::RelaxEntropy::new(
        profile,
        spec.timescale_yr,
        spec.max_dt_yr,
        spec.num_timescales,
        spec.max_steps,
    )?;
    let mut rcfg = crate::intake::start::relax_config(cfg);
    rcfg.first_model_of_run = first_model_of_run;
    let (ro, _) = spyres_next_star::relax::relax_live::<Exact>(
        &rcfg,
        loaded.state.clone(),
        &mut op,
        Some(run_txt),
        Some(stop_flag),
    )?;
    relax_log.extend(ro.progress_lines);
    eprintln!(
        "relax {}: {} steps, wall {:.2} s ({}); second attempts {} ({} converged)",
        op.name(),
        ro.steps,
        ro.wall_s,
        ro.stop,
        ro.second_attempts.0,
        ro.second_attempts.1
    );
    loaded.state = ro.final_state;
    loaded.dt_next = Some(loaded.state.dt);
    Ok(ro.steps > 0)
}

/// The relaxes of `tau_factor` and the irradiation of a start from a saved
/// model, in MESA's order (`star/job/run_star_support.f90:2542-2566`).
/// `cfg` holds the run's controls, already at the relaxes' targets
/// ([`crate::intake`]); each relax starts from the values before it.
///
/// # Errors
/// A relax that refuses its start or fails.
fn relax_surface(
    cfg: &StarConfig,
    spec: &crate::intake::start::RelaxSurfaceSpec,
    loaded: &mut spyres_next_star::init_mod::LoadedModel,
    first_model_of_run: bool,
    run_txt: &Path,
    stop_flag: &std::sync::atomic::AtomicBool,
    relax_log: &mut Vec<String>,
) -> Result<bool, Box<dyn std::error::Error>> {
    use spyres_next_star::relax::RelaxOp;
    use spyres_next_star::relax_surface::{RelaxIrradiation, RelaxTauFactor};
    let mut ops: Vec<Box<dyn RelaxOp>> = Vec::new();
    // The relax of `tau_factor` runs with the irradiation before any relax
    // of it.
    let mut relax_cfg = crate::intake::start::relax_config(cfg);
    if let Some(i) = &spec.irradiation {
        relax_cfg.irradiation = i.old;
    }
    // MESA's `doing_first_model_of_run` (`init.f90:921`): the first relax
    // step of a loaded model does not remesh (`evolve.f90:1883`), and the
    // flag is cleared after it (`:2366`) for every later step.
    relax_cfg.first_model_of_run = first_model_of_run;
    if let Some(c) = spec.core {
        if let Some(rc) = &cfg.receipts {
            c.record_receipts(rc);
        }
        ops.push(Box::new(c));
    }
    if let Some((start, target, dlog)) = spec.tau_factor {
        let op = RelaxTauFactor::new(start, target, dlog)?;
        if let Some(rc) = &cfg.receipts {
            op.record_receipts(rc);
        }
        ops.push(Box::new(op));
    }
    if let Some(i) = &spec.irradiation {
        let op =
            RelaxIrradiation::new(i.old, i.target, i.min_steps, i.max_yrs_dt)?;
        if let Some(rc) = &cfg.receipts {
            op.record_receipts(rc);
        }
        ops.push(Box::new(op));
    }
    let ran = !ops.is_empty();
    for mut op in ops {
        let (ro, end_cfg) = spyres_next_star::relax::relax_live::<Exact>(
            &relax_cfg,
            loaded.state.clone(),
            op.as_mut(),
            Some(run_txt),
            Some(stop_flag),
        )?;
        relax_log.extend(ro.progress_lines);
        eprintln!(
            "relax {}: {} steps, {} retries, wall {:.2} s ({})",
            op.name(),
            ro.steps,
            ro.retries.budget
                + ro.retries.solve
                + ro.retries.evaluation
                + ro.retries.event
                + ro.retries.hook
                + ro.retries.limit,
            ro.wall_s,
            ro.stop
        );
        loaded.state = ro.final_state;
        loaded.dt_next = Some(loaded.state.dt);
        relax_cfg = end_cfg;
        relax_cfg.first_model_of_run = false;
    }
    Ok(ran)
}

/// The near-ZAMS rotation start on `state`, the accepted model of the
/// step that reached `Lnuc_div_L_zams_limit`: rotation turned on with
/// `omega = 0` (`star_set_rotation_flag`) and relaxed to the case's
/// target (`star_relax_uniform_omega`, `run_star_support.f90:1029-1064`),
/// with the age, model number and next step of `state`.
///
/// # Errors
/// A relax that refuses its start or fails.
fn run_relax_uniform_omega(
    cfg: &StarConfig,
    target: spyres_next_star::relax_omega::OmegaTarget,
    num_steps: i64,
    max_yrs_dt: f64,
    state: spyres_next_engine::state::State,
) -> Result<spyres_next_engine::state::State, Box<dyn std::error::Error>> {
    use spyres_next_star::relax::RelaxOp as _;
    let mut relax_cfg = crate::intake::start::relax_config(cfg);
    relax_cfg.first_model_of_run = false;
    let mut op = spyres_next_star::relax_omega::RelaxUniformOmega::new(
        target, num_steps, max_yrs_dt,
    );
    if let Some(rc) = &cfg.receipts {
        op.record_receipts(rc);
    }
    let (ro, _) =
        spyres_next_star::relax::relax::<Exact>(&relax_cfg, state, &mut op)?;
    eprintln!(
        "relax {}: {} steps, {} retries, wall {:.2} s ({})",
        op.name(),
        ro.steps,
        ro.retries.total(),
        ro.wall_s,
        ro.stop
    );
    let out = op
        .outcome
        .ok_or("relax_uniform_omega ended without its last model")?;
    eprintln!(
        "relax_uniform_omega: {} at model {}: omega(1) {:e}, wanted {:e}, \
         J {:e} g cm^2 s^-1",
        if out.converged {
            "converged"
        } else {
            "ended at num_steps + 50 models, not converged"
        },
        out.model,
        out.omega_surf,
        out.new_omega,
        out.j_total
    );
    Ok(ro.final_state)
}

fn near_zams_rotation(
    cfg: &StarConfig,
    nz: &spyres_next_star::rotation_run::NearZams,
    mut state: spyres_next_engine::state::State,
) -> Result<spyres_next_engine::state::State, Box<dyn std::error::Error>> {
    spyres_next_star::rotation_relax::set_rotation_flag(&mut state);
    run_relax_uniform_omega(cfg, nz.target, nz.num_steps, nz.max_yrs_dt, state)
}

/// The `star_run` command: reads its arguments and `STAR_*` variables
/// from the process and runs (module docs), with no case hooks.
///
/// # Errors
/// Any refusal of the arguments, variables or case, and any failure of
/// the run or its outputs.
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    run_with(None)
}

/// What builds a case's hook set: given the case's test-suite name
/// ([`crate::intake::start::case_name`]) and its intake report (for the values of its `x_*ctrl` entries),
/// the hooks of that case, or `None` when it has none.
pub type HooksFor = dyn Fn(
    &str,
    &crate::intake::Report,
) -> Result<Option<Box<dyn StarHooks>>, String>;

/// Applies MESA's `&star_job replace_initial_element`
/// (`run_star_support.f90:2333-2354`, `adjust_xyz.f90:1356-1378`) to a loaded
/// starting model.
fn apply_replace_initial_element(
    report: &crate::intake::Report,
    loaded: &mut spyres_next_star::init_mod::LoadedModel,
    sp: &Species,
) -> Result<(), String> {
    let job_get = |key: &str| {
        report
            .lines
            .iter()
            .rev()
            .find(|l| l.group == "star_job" && l.name == key)
            .map(|l| l.value.trim())
    };
    let on = job_get("replace_initial_element")
        .is_some_and(|v| v.eq_ignore_ascii_case(".true."));
    if !on {
        return Ok(());
    }
    let clean_name = |key: &str| -> Result<String, String> {
        let raw = job_get(key).ok_or_else(|| {
            format!("&star_job replace_initial_element requires {key}")
        })?;
        let s = raw.trim_matches(|c| c == '\'' || c == '"').trim();
        if s.is_empty() {
            return Err(format!(
                "&star_job replace_initial_element requires non-empty {key}"
            ));
        }
        Ok(s.to_owned())
    };
    let c1 = clean_name("chem_name1")?;
    let c2 = clean_name("chem_name2")?;
    let s1 = sp.index(&c1).ok_or_else(|| {
        format!("replace_initial_element: failed to find {c1} in network")
    })?;
    let s2 = sp.index(&c2).ok_or_else(|| {
        format!("replace_initial_element: failed to find {c2} in network")
    })?;
    let nz = loaded.state.n_zones();
    let parse_idx = |key: &str| -> Result<i64, String> {
        match job_get(key) {
            None => Ok(0),
            Some(raw) => raw
                .parse::<i64>()
                .map_err(|e| format!("&star_job {key} = {raw:?}: {e}")),
        }
    };
    let raw_lo = parse_idx("replace_element_nzlo")?;
    let raw_hi = parse_idx("replace_element_nzhi")?;
    let nzlo = if raw_lo <= 0 { 1 } else { raw_lo as usize };
    let nzhi = if raw_hi <= 0 {
        nz
    } else {
        (raw_hi as usize).min(nz)
    };
    if nzlo > nzhi || nzlo > nz {
        return Ok(());
    }
    for k in (nzlo - 1)..nzhi {
        let x1 = loaded.state.x.get(s1, k);
        let x2 = loaded.state.x.get(s2, k);
        loaded.state.x.set(s2, k, x1 + x2);
        loaded.state.x.set(s1, k, 0.0);
    }
    eprintln!("replace_element {c1} by {c2} in section {nzlo}..={nzhi}");
    Ok(())
}

/// The run's `STAR_*` overrides applied to `cfg` (the case's config, or the
/// lab default without a case). Every override acts only when its variable
/// is set: an unset variable keeps what the intake (or the default) put in
/// `cfg`, so a run with no `STAR_*` variable runs the case as read
/// (`#2225`).
fn apply_env(
    env: &Env,
    cfg: &mut StarConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    match env
        .word("STAR_EVAL_BACKOFF", &["first_model", "every_retry", "off"])?
        .as_deref()
    {
        Some("every_retry") => {
            cfg.eval_backoff = spyres_next_engine::EvalBackoff::EveryRetry;
        }
        Some("off") => {
            cfg.eval_backoff = spyres_next_engine::EvalBackoff::Off;
        }
        Some(_) => {
            cfg.eval_backoff = spyres_next_engine::EvalBackoff::FirstModelRetry;
        }
        None => {}
    }
    // `STAR_REIMERS_ETA` (lab): Reimers wind scaling (the inlist's
    // `Reimers_scaling_factor`); unset: no wind.
    if let Some(eta) = env.f64("STAR_REIMERS_ETA")? {
        if let Some(rc) = &cfg.receipts {
            rc.record_override(
                "reimers_scaling_factor",
                spyres_next_star::receipts::ReceiptValue::Float(
                    cfg.reimers_eta,
                ),
                spyres_next_star::receipts::ReceiptValue::Float(eta),
                "STAR_REIMERS_ETA",
                "crates/spyres-next-lab/src/star_run.rs:329",
            );
        }
        cfg.reimers_eta = eta;
    }
    // `STAR_ATM_KAP_ITERATE=0` (lab, `#2382`): the irradiated atmosphere
    // takes MESA's start-of-step opacity (`atm_support.f90:768-772`)
    // instead of the opacity at the iterate
    // (`spyres_next_star::surface_irradiated::Irradiated::kap_at_iterate`).
    if env.vars.contains_key("STAR_ATM_KAP_ITERATE") {
        match &mut cfg.surface {
            spyres_next_star::surface::Surface::Irradiated(i) => {
                i.kap_at_iterate =
                    env.flag("STAR_ATM_KAP_ITERATE", i.kap_at_iterate)?;
            }
            _ => {
                return Err("STAR_ATM_KAP_ITERATE needs the irradiated_grey \
                            atmosphere"
                    .into());
            }
        }
    }
    // `STAR_REMESH_PE_CAP` (lab, `#2225`): MESA's
    // `max_rel_delta_IE_for_mesh_total_energy_balance` for the remap in the
    // total-energy form (default 0.05; 0 keeps internal energy alone).
    if let Some(cap) = env.f64("STAR_REMESH_PE_CAP")? {
        cfg.mesh_max_rel_delta_ie = cap;
    }
    // `STAR_PREMIX_LAZY=0` (lab, `#2225`): premixing on its exact path,
    // to check the fast path against it in one run.
    if let Some(p) = cfg.premix.as_mut() {
        p.lazy = env.flag("STAR_PREMIX_LAZY", p.lazy)?;
    }
    // `STAR_RELAX_EPS_GRAV=0|1` (lab, `#2225`): MESA's
    // `no_dedt_form_during_relax`: relaxes of a run in the `dedt` form
    // solve the energy equation in the `eps_grav` form
    // (`spyres_next_star::physics::EnergyForm::EpsGrav`), except with a
    // mass change in the step or face velocities; unset: on.
    cfg.relax_eps_grav_form =
        env.flag("STAR_RELAX_EPS_GRAV", cfg.relax_eps_grav_form)?;
    // `STAR_REMESH_DEGENERATE=off|pe|mesa` (lab, `#2225`): the remap of
    // split and merged cells whose old cell is degenerate
    // (`spyres_next_star::remesh::DegenerateRemap`); unset: pe (`#2383`).
    if let Some(w) =
        env.word("STAR_REMESH_DEGENERATE", &["off", "pe", "mesa"])?
    {
        use spyres_next_star::remesh::DegenerateRemap;
        cfg.mesh_degenerate = match w.as_str() {
            "pe" => DegenerateRemap::Pe,
            "mesa" => DegenerateRemap::Mesa,
            _ => DegenerateRemap::Off,
        };
    }
    // `STAR_PREDICT=0|1`, `STAR_ONE=0|1` (lab, `#2225`): the starting
    // guess; unset keeps the default (prediction with the one-iteration
    // rule).
    let flag = |k: &str, default: bool| env.flag(k, default);
    {
        use spyres_next_star::recipe::Guess;
        let predict = flag("STAR_PREDICT", cfg.guess != Guess::Start)?;
        let one = flag("STAR_ONE", cfg.guess == Guess::PredictOneIteration)?;
        cfg.guess = match (predict, one) {
            (false, _) => Guess::Start,
            (true, false) => Guess::Predict,
            (true, true) => Guess::PredictOneIteration,
        };
    }
    // `STAR_SURFACE=photosphere` (lab): grey boundary at tau = 2/3.
    // `STAR_SURFACE=cell` is the default (grey boundary at the outer cell
    // centre).
    if let Some(v) = env.word("STAR_SURFACE", &["photosphere", "cell"])? {
        cfg.surface_half_cell = v == "cell";
    }
    // `STAR_JITTER=<seed>` (lab): every scheduled step scaled by a factor
    // uniform in [0.9, 1.1] from a fixed-seed generator.
    if let Some(seed) = env.num::<u64>("STAR_JITTER")? {
        let mut s =
            seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        for d in &mut cfg.schedule {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            *d *= 0.9 + 0.2 * u;
        }
    }
    // `STAR_NEWTON=<target>`, `STAR_COMPOSE_STOP=<dX>` (lab, `#2225`).
    let num = |k: &str| env.f64(k);
    if let Some(t) = num("STAR_NEWTON")? {
        cfg.newton_target = t;
    }
    // `STAR_NEWTON_BACKTRACK=<g>` (`#2382`): residual backtracking with
    // growth limit `g`; `0` turns it off.
    if let Some(g) = num("STAR_NEWTON_BACKTRACK")? {
        cfg.newton_backtrack = (g > 0.0).then_some(g);
    }
    // `STAR_NEWTON_SECOND_ATTEMPT=<g>` (`#2382`): growth limit of the
    // second attempt with backtracking after a failed solve; `0` turns it
    // off.
    if let Some(g) = num("STAR_NEWTON_SECOND_ATTEMPT")? {
        cfg.newton_second_attempt = (g > 0.0).then_some(g);
    }
    // `STAR_EARLY_FIRST_PASS=0` disables default-on first-pass early stop
    // and Rule-1 worsening-streak abort.
    cfg.early_first_pass = flag("STAR_EARLY_FIRST_PASS", cfg.early_first_pass)?;
    if let Some(t) = num("STAR_COMPOSE_STOP")? {
        cfg.compose_stop = t;
    }
    // `STAR_E_START=trial|held` (lab, `#2225`): start-of-step energy by
    // an EOS batch with the try's composition (`trial`, for comparisons)
    // or from the start state's held microphysics (`held`); unset keeps
    // the case's (`include_composition_in_eps_grav`, held by default).
    match env.word("STAR_E_START", &["trial", "held"])?.as_deref() {
        Some("trial") => {
            cfg.start_energy =
                spyres_next_star::recipe::StartEnergy::TrialComposition;
        }
        Some(_) => {
            cfg.start_energy = spyres_next_star::recipe::StartEnergy::Held;
        }
        None => {}
    }
    // `STAR_ENERGY_FORM=local|total` (lab, `#2225`): the energy
    // equation's work term as each cell's pressure work (`local`) or as
    // MESA's `dedt` total-energy form (`total`); unset keeps the case's.
    match env
        .word("STAR_ENERGY_FORM", &["local", "total"])?
        .as_deref()
    {
        Some("local") => {
            cfg.energy_form = spyres_next_star::physics::EnergyForm::LocalWork;
        }
        Some(_) => {
            cfg.energy_form =
                spyres_next_star::physics::EnergyForm::TotalEnergy;
        }
        None => {}
    }
    // `STAR_ACCRETE_EPS_GRAV=1` (lab, `#2225`): a step that adds mass
    // keeps the asked energy form, as MESA, in place of the total-energy
    // form (`spyres_next_star::physics::accretion_form`).
    if env.flag("STAR_ACCRETE_EPS_GRAV", false)? {
        cfg.accrete_total_energy = false;
    }
    // `STAR_TOTAL_WORK=end|volume|centred` (lab, `#2398`): the
    // total-energy form's face work, MESA's end pressure over `4 pi r^2
    // dr`, the end pressure over the volume swept, or the time-centred
    // pressure over the volume swept (both departures), with
    // `STAR_TOTAL_WORK_THETA=<theta>` the end pressure's weight in
    // `[0.5, 1]` (default 0.5); unset keeps the case's.
    let theta = env.f64("STAR_TOTAL_WORK_THETA")?;
    if let Some(t) = theta {
        if !(0.5..=1.0).contains(&t) {
            return Err(format!(
                "STAR_TOTAL_WORK_THETA={t}: a weight in [0.5, 1]"
            )
            .into());
        }
    }
    match env
        .word("STAR_TOTAL_WORK", &["end", "volume", "centred"])?
        .as_deref()
    {
        Some("end") => {
            cfg.total_work = spyres_next_star::physics::TotalWork::EndPressure;
        }
        Some("volume") => {
            cfg.total_work = spyres_next_star::physics::TotalWork::SweptVolume;
        }
        Some(_) => {
            cfg.total_work =
                spyres_next_star::physics::TotalWork::TimeCentred {
                    theta: theta.unwrap_or(0.5),
                };
        }
        None => {}
    }
    if theta.is_some() && cfg.total_work.start_share().is_none() {
        return Err(
            "STAR_TOTAL_WORK_THETA needs STAR_TOTAL_WORK=centred".into()
        );
    }
    // `STAR_TIME_SCHEME=be|bdf2` (lab, `#2225`): the energy equation's
    // time discretisation, backward Euler (MESA) or variable-step BDF2 (a
    // departure; needs the total-energy form); unset keeps the case's.
    match env.word("STAR_TIME_SCHEME", &["be", "bdf2"])?.as_deref() {
        Some("be") => {
            cfg.time_scheme =
                spyres_next_star::physics::TimeScheme::BackwardEuler;
        }
        Some(_) => {
            cfg.time_scheme = spyres_next_star::physics::TimeScheme::Bdf2;
        }
        None => {}
    }
    // `STAR_BDF_FLIP=<share>` (lab, `#2225`): BDF2's whole-step order
    // choice, backward Euler for a step when the cells whose carried change
    // turns sign hold more than this share of it (default 0.2; 1 never).
    if let Some(v) = env.f64("STAR_BDF_FLIP")? {
        if !(0.0..=1.0).contains(&v) {
            return Err(format!("STAR_BDF_FLIP={v}: a share in [0, 1]").into());
        }
        cfg.bdf_flip_share = v;
    }
    // `STAR_DIFF_CALLS=<n>` (lab, `#2411`): element diffusion in `n` calls
    // of `dt / n` with the convective core mixed between them (default 1,
    // MESA's one call).
    if let Some(n) = env.num::<usize>("STAR_DIFF_CALLS")? {
        if n == 0 {
            return Err("STAR_DIFF_CALLS: must be at least 1".into());
        }
        cfg.diffusion_calls = n;
    }
    // `STAR_SKYE_PHASE=standard|blur:<divisor>` (default `blur:100`, `#2341`).
    if let Some(raw) = env.raw("STAR_SKYE_PHASE") {
        cfg.skye_phase_mode = match raw.as_str() {
            "standard" => spyres_next_eos::SkyePhaseMode::Standard,
            s if s.starts_with("blur:") => {
                let d: f64 = s["blur:".len()..].parse().map_err(|_| {
                    format!("STAR_SKYE_PHASE: bad blur divisor in {raw}")
                })?;
                if !(d.is_finite() && d > 0.0) {
                    return Err(format!(
                        "STAR_SKYE_PHASE: blur divisor must be positive finite, got {d}"
                    )
                    .into());
                }
                spyres_next_eos::SkyePhaseMode::SmoothBlur { blur_divisor: d }
            }
            _ => {
                return Err(format!(
                    "STAR_SKYE_PHASE must be standard or blur:<W>, got {raw}"
                )
                .into());
            }
        };
    }
    // `STAR_A21_BALANCE=as-mesa|conserving` (lab, `#526`): an `approx21`
    // network's He4 equation counts `he3(a,g)` twice as MESA, or once
    // (the default; every reaction conserves baryon number).
    match env
        .word("STAR_A21_BALANCE", &["as-mesa", "conserving"])?
        .as_deref()
    {
        Some("as-mesa") => cfg.a21_balance = A21Balance::AsMesa,
        Some(_) => cfg.a21_balance = A21Balance::Conserving,
        None => {}
    }
    // `STAR_SPLIT_NEU=integrated|last-eval` (`#2347`): a split-burned
    // cell books its reaction neutrinos integrated over the step (the
    // default) or, as MESA, at the integrator's last evaluation.
    if let Some(w) = env.word("STAR_SPLIT_NEU", &["integrated", "last-eval"])? {
        if let Some(o) = cfg.op_split.as_mut() {
            o.neu = if w == "last-eval" {
                spyres_next_net::split_burn::NeuLoss::LastEval
            } else {
                spyres_next_net::split_burn::NEU_LOSS_DEFAULT
            };
        }
    }
    // `STAR_SPLIT_CAPPED=refuse|mesa` (`#2348`): a split-burned cell
    // that reaches `burn_steps_hard_limit` is first burned again at MESA's
    // own tolerance (the default) or makes the limits retry the try.
    if let Some(w) = env.word("STAR_SPLIT_CAPPED", &["refuse", "mesa"])? {
        if let Some(o) = cfg.op_split.as_mut() {
            o.mesa_fallback = w == "mesa";
        }
    }
    if let Some(c) = num("STAR_CACHE")? {
        cfg.cache_target = c;
    }
    // `STAR_CACHE=<target>` above and `STAR_CACHE_COMP=<S>` (lab,
    // `#2225`): cache target and composition sensitivity; unset keeps the
    // defaults (`1e-4`, and `S` measured for `basic.net`), `0` turns off.
    if let Some(c) = num("STAR_CACHE_COMP")? {
        cfg.cache_composition_sensitivity = c;
    }
    // `STAR_WIND_REMAP=legacy` (lab): winds by rescaling the outer layer
    // keeping every value, instead of the engine's remap (default).
    if env
        .word("STAR_WIND_REMAP", &["legacy", "engine"])?
        .as_deref()
        == Some("legacy")
    {
        cfg.wind_engine_remap = false;
    }
    match env
        .word("STAR_WIND_RULE", &["thick", "three-region"])?
        .as_deref()
    {
        Some("thick") => {
            cfg.wind_mass_rule =
                spyres_next_star::wind_mesh::WindMassRule::ThickLayer;
        }
        Some("three-region") => {
            cfg.wind_mass_rule =
                spyres_next_star::wind_mesh::WindMassRule::MesaThreeRegion;
        }
        _ => {}
    }
    if let Some(f) = env.f64("STAR_EPS_MDOT_FACTOR")? {
        cfg.eps_mdot_factor = f;
        #[allow(clippy::float_cmp)]
        if f != 0.0 {
            cfg.wind_mass_rule =
                spyres_next_star::wind_mesh::WindMassRule::MesaThreeRegion;
        }
    }
    // `STAR_ENERGY=0|1` (lab, `#2225`): the energy check of every step;
    // unset keeps the default (on).
    cfg.energy_check = flag("STAR_ENERGY", cfg.energy_check)?;
    // `STAR_ROW=fresh|shifted`, `STAR_ROW_LIMIT=<l>`, `STAR_ROW_STRIDE=<n>`
    // (lab, `#2225`): row and energy-check microphysics by a fresh
    // evaluation, or the engine's held values shifted to first order
    // (default) with the guard limit and the sample stride.
    if env.word("STAR_ROW", &["fresh", "shifted"])?.as_deref() == Some("fresh")
    {
        cfg.row_micro = spyres_next_star::rowmicro::RowMicro::Fresh;
    }
    let row_limit = num("STAR_ROW_LIMIT")?;
    let row_stride = env.num::<usize>("STAR_ROW_STRIDE")?;
    match &mut cfg.row_micro {
        spyres_next_star::rowmicro::RowMicro::Shifted { limit, stride } => {
            if let Some(l) = row_limit {
                *limit = l;
            }
            if let Some(n) = row_stride {
                *stride = n;
            }
        }
        _ if row_limit.is_some() || row_stride.is_some() => {
            return Err(
                "STAR_ROW_LIMIT and STAR_ROW_STRIDE apply only with STAR_ROW=shifted".into(),
            );
        }
        _ => {}
    }
    // `STAR_REMESH_REFRESH=full|exact|held` (lab, `#2222`): microphysics
    // after a remesh evaluated afresh in every cell, or moved for the
    // cells the remesh kept (exact data only, or also data a cache kept,
    // the default).
    match env
        .word("STAR_REMESH_REFRESH", &["full", "exact", "held"])?
        .as_deref()
    {
        Some("full") => {
            cfg.remesh_refresh = spyres_next_engine::RemeshRefresh::Full;
        }
        Some("exact") => {
            cfg.remesh_refresh = spyres_next_engine::RemeshRefresh::Exact;
        }
        Some(_) => {
            cfg.remesh_refresh = spyres_next_engine::RemeshRefresh::Held;
        }
        None => {}
    }
    // `STAR_COMPOSE_QUIET=<delta>` (lab, `#2228`): quiet zones in the
    // composition block solve (off by default);
    if let Some(q) = num("STAR_COMPOSE_QUIET")? {
        cfg.compose_block.quiet = Some(q);
    }
    // `STAR_COMPOSE_QUIET_RULE=0`: with quiet zones, the correction test alone;
    // `STAR_COMPOSE_AUDIT=1`: audit every composition stop (lab).
    cfg.compose_quiet_rule =
        flag("STAR_COMPOSE_QUIET_RULE", cfg.compose_quiet_rule)?;
    cfg.compose_audit = flag("STAR_COMPOSE_AUDIT", cfg.compose_audit)?;
    // `STAR_CORE_MIXING=1` (lab, `#2225`): `mass_conv_core` (MESA's
    // definition) and `mass_conv_env` from the step's mixing table (an
    // error without the table); `=0`: the face definitions. Unset: the
    // table's wherever it exists (the default).
    if env.raw("STAR_CORE_MIXING").is_some() {
        cfg.core_definition = if flag("STAR_CORE_MIXING", false)? {
            spyres_next_star::recipe::CoreDefinition::Table
        } else {
            spyres_next_star::recipe::CoreDefinition::Faces
        };
    }
    // `STAR_CORE_END=1` (lab, `#2225`): also write `mass_conv_core_end`,
    // the face definition, when `mass_conv_core` comes from the mixing
    // table (default off: the history row then skips the core walk).
    cfg.core_end_column = flag("STAR_CORE_END", cfg.core_end_column)?;
    // `STAR_ENV_END=1` (lab, `#2225`): the same for `mass_conv_env_end`
    // (default off: the history row then skips the envelope walk).
    cfg.env_end_column = flag("STAR_ENV_END", cfg.env_end_column)?;
    // `STAR_FAULT_REMAP_T=<d>` (lab): plant a fault, `ln T` of the first
    // merged cell of each remap off by `d` after the energy solve.
    if let Some(d) = num("STAR_FAULT_REMAP_T")? {
        cfg.remap_ln_t_fault = d;
    }
    // `STAR_FAULT_KINETIC=1` (lab, `#2225`): plant a fault, the energy
    // check without the kinetic energy of the face velocities.
    cfg.kinetic_balance_fault =
        flag("STAR_FAULT_KINETIC", cfg.kinetic_balance_fault)?;
    // `STAR_FAULT_PLAN_E=<f>` (lab): plant a fault, the remesh plan's `e`
    // (the energy target of split and merged cells) times `1 + f`.
    if let Some(f) = num("STAR_FAULT_PLAN_E")? {
        cfg.plan_e_fault = f;
    }
    // `STAR_FAULT_EPS=<f>` (lab): plant a fault, the structure stage's
    // nuclear heating times `f`.
    if let Some(f) = num("STAR_FAULT_EPS")? {
        cfg.structure_eps_nuc_factor = f;
    }
    // `STAR_KAP=fast|frozen` (lab, `#2225`): the opacity; unset keeps the
    // default (fast); the frozen one is used only when asked for.
    match env.word("STAR_KAP", &["fast", "frozen"])?.as_deref() {
        Some("fast") => cfg.opacity = spyres_next_micro::KapSource::Fast,
        Some(_) => cfg.opacity = spyres_next_micro::KapSource::Frozen,
        None => {}
    }
    let on = |k: &str| env.flag(k, false);
    // `STAR_REMESH=1` (lab): remesh every step ([`StarMesh`]).
    // `STAR_REMESH=once` (lab): remesh at the first step only. `0`: off,
    // the default.
    if let Some(remesh) = env.word("STAR_REMESH", &["0", "1", "once"])? {
        cfg.remesh = matches!(remesh.as_str(), "1" | "once");
        cfg.remesh_once = remesh == "once";
    }
    // `STAR_MESH_DELTA=<c>` (lab): the remesher's `mesh_delta_coeff`.
    if let Some(c) = num("STAR_MESH_DELTA")? {
        cfg.mesh_delta_coeff = c;
    }
    // `STAR_MESH_MESA=1` (lab, `#2225`): merges decided as MESA's planner
    // decides them, on the target plan's splits (`mesh_mesa_merge`).
    cfg.mesh_mesa_merge = flag("STAR_MESH_MESA", cfg.mesh_mesa_merge)?;
    // `STAR_TDC_HOLD=0` (`#2378`): MESA's TDC root choice, without the
    // default hold of the radiative root at a face whose root cycles late
    // in a solve (`tdc_hold`).
    cfg.tdc_hold = flag("STAR_TDC_HOLD", cfg.tdc_hold)?;
    // `STAR_MLT_ZETA_MESA=1` (`#2387`): MESA's `1 - zeta` by subtraction
    // in the Henyey and Cox theories, for comparison runs, in place of the
    // default identity `Gamma (Gamma + 1) / (a0 B^3)`.
    if flag("STAR_MLT_ZETA_MESA", false)? {
        cfg.conv.zeta_form = spyres_next_star::mlt::ZetaForm::Mesa;
    }
    // `STAR_MIX_CARRIES_HEAT=1` (lab): D2 cell-enthalpy redistribution over
    // each connected mixed block (exact zero sum, does not alter L or MLT).
    cfg.mix_carries_heat =
        env.flag("STAR_MIX_CARRIES_HEAT", cfg.mix_carries_heat)?;
    // `STAR_NEU_MEAN=0|1` (lab, `#2459`): time-centre non-nuclear thermal
    // neutrino losses on backward Euler (and BDF2 first-order fallback) steps.
    cfg.neu_mean = env.flag("STAR_NEU_MEAN", cfg.neu_mean)?;
    // `STAR_TDC_HOLD_AFTER=<n>` (`#2378`): switches count towards the hold
    // only after solver iteration n (`tdc_hold_after_iter`, default 10).
    if let Some(n) = env.num::<u32>("STAR_TDC_HOLD_AFTER")? {
        cfg.tdc_hold_after_iter = n;
    }
    // `STAR_MESH_PLANNER=mesa|smooth` and optional smooth knobs (lab, `#2225`).
    apply_mesh_planner_env(env, cfg)?;
    // `STAR_MESH_NO_SPLIT_THIN=1` (lab): MESA's guard against splitting a
    // cell thinner than `2 mesh_min_dlnR` (`adjust_mesh.f90:231-234`) in
    // the targets planner.
    if env.vars.contains_key("STAR_MESH_NO_SPLIT_THIN") {
        cfg.mesh_no_split_thin = on("STAR_MESH_NO_SPLIT_THIN")?;
    }
    // `STAR_SINGLETONS=1` (lab probe, `#2222`).
    if env.vars.contains_key("STAR_SINGLETONS") {
        cfg.remove_singletons = on("STAR_SINGLETONS")?;
    }
    // `STAR_LEDOUX=<cells>:<threshold>` (`#2225`, P3a): the Ledoux
    // criterion with MESA's composition term, smoothed over `cells` cells
    // where `|B| >= threshold` (MESA's defaults: `3:0`).
    if let Some(v) = env.raw("STAR_LEDOUX") {
        let bad = || format!("STAR_LEDOUX={v}: use <cells>:<threshold>");
        let (c, th) = v.split_once(':').ok_or_else(bad)?;
        let num_cells = c.parse().map_err(|_| bad())?;
        let threshold: f64 = th.parse().map_err(|_| bad())?;
        if threshold.is_nan() {
            return Err(bad().into());
        }
        cfg.ledoux_smoothing = spyres_next_star::ledoux::Smoothing {
            num_cells,
            threshold,
        };
        cfg.conv.criterion = spyres_next_star::mlt::Criterion::Ledoux(
            spyres_next_star::mlt::LedouxMlt::default(),
        );
        if let Some(rc) = &cfg.receipts {
            rc.record_override(
                "use_ledoux_criterion",
                spyres_next_star::receipts::ReceiptValue::Present,
                spyres_next_star::receipts::ReceiptValue::Bool(true),
                "STAR_LEDOUX",
                "crates/spyres-next-lab/src/star_run.rs:807",
            );
        }
    }
    // `STAR_SEMICONVECTION=<alpha_sc>[:langer85]` and
    // `STAR_THERMOHALINE=<coeff>` (`#2225`, P3a), with `STAR_LEDOUX`:
    // MESA's `alpha_semiconvection` (default 0) with `semiconvection_option`
    // `'Langer_85 mixing; gradT = gradr'` (default) or `'Langer_85'`, and
    // `thermohaline_coeff` (default 0) with `'Kippenhahn'`.
    let semi = env.raw("STAR_SEMICONVECTION");
    let thermo = num("STAR_THERMOHALINE")?;
    if semi.is_some() || thermo.is_some() {
        let spyres_next_star::mlt::Criterion::Ledoux(mut led) =
            cfg.conv.criterion
        else {
            return Err(
                "STAR_SEMICONVECTION and STAR_THERMOHALINE need STAR_LEDOUX"
                    .into(),
            );
        };
        if let Some(ref v) = semi {
            let bad = || {
                format!("STAR_SEMICONVECTION={v}: use <alpha_sc>[:langer85]")
            };
            let (a, opt) = v
                .split_once(':')
                .map_or((v.as_str(), None), |(a, o)| (a, Some(o)));
            let alpha: f64 = a.parse().map_err(|_| bad())?;
            if !(alpha >= 0.0 && alpha.is_finite()) {
                return Err(bad().into());
            }
            led.alpha_semiconvection = alpha;
            led.semiconvection = match opt {
                None => spyres_next_star::mlt::Semiconvection::GradTIsGradr,
                Some("langer85") => {
                    spyres_next_star::mlt::Semiconvection::Langer85
                }
                Some(_) => return Err(bad().into()),
            };
        }
        if let Some(c) = thermo {
            if !(c >= 0.0 && c.is_finite()) {
                return Err(format!(
                    "STAR_THERMOHALINE={c}: use a coefficient >= 0"
                )
                .into());
            }
            led.thermohaline_coeff = c;
        }
        cfg.conv.criterion = spyres_next_star::mlt::Criterion::Ledoux(led);
        if let Some(rc) = &cfg.receipts {
            use spyres_next_star::receipts::ReceiptValue;
            if semi.is_some() {
                rc.record_override(
                    "alpha_semiconvection",
                    ReceiptValue::Present,
                    ReceiptValue::Float(led.alpha_semiconvection),
                    "STAR_SEMICONVECTION",
                    "crates/spyres-next-lab/src/star_run.rs:827",
                );
            }
            if thermo.is_some() {
                rc.record_override(
                    "thermohaline_coeff",
                    ReceiptValue::Present,
                    ReceiptValue::Float(led.thermohaline_coeff),
                    "STAR_THERMOHALINE",
                    "crates/spyres-next-lab/src/star_run.rs:843",
                );
            }
        }
    }
    // `STAR_PROTECT_OUTER=<n>` (lab, `#2225`): outer cells the remesher
    // leaves alone.
    if let Some(n) = env.num::<usize>("STAR_PROTECT_OUTER")? {
        cfg.mesh_protect_outer = n;
    }
    // `STAR_OVERSHOOT=<set>[,<set>...]` (`#2225`, P3a), each set
    // `<scheme>:<zone_type>:<zone_loc>:<bdy_loc>:<f>:<f0>[:<D0>:<Delta0>]`
    // as MESA's `overshoot_*(j)` (e.g. `exponential:any:any:any:0.014:0.004`),
    // the first matching set used at each boundary; the other overshoot
    // controls keep MESA's defaults.
    if let Some(v) = env.raw("STAR_OVERSHOOT") {
        if let Some(rc) = &cfg.receipts {
            rc.record_override(
                "overshoot_scheme",
                spyres_next_star::receipts::ReceiptValue::Present,
                spyres_next_star::receipts::ReceiptValue::Present,
                "STAR_OVERSHOOT",
                "crates/spyres-next-lab/src/star_run.rs:858",
            );
            rc.record_override(
                "overshoot_f",
                spyres_next_star::receipts::ReceiptValue::Present,
                spyres_next_star::receipts::ReceiptValue::Present,
                "STAR_OVERSHOOT",
                "crates/spyres-next-lab/src/star_run.rs:858",
            );
        }
        cfg.overshoot.sets = v
            .split(',')
            .map(parse_overshoot_set)
            .collect::<Result<_, _>>()?;
        cfg.overshoot.check()?;
    }
    // `STAR_PREDICTIVE=<set>[,<set>...]` (`#2225`, P3b), each set
    // `<zone_type>:<zone_loc>:<bdy_loc>` in MESA's words for
    // `predictive_*(j)` (e.g. `any:core:top`), the other predictive
    // controls at MESA's defaults.
    // `STAR_PREDICTIVE=none` turns the new-setup default off.
    if let Some(v) = env.raw("STAR_PREDICTIVE") {
        cfg.boundary_origin = spyres_next_star::recipe::BoundaryOrigin::Lab;
        cfg.predictive.sets = v
            .split(',')
            .filter(|set| *set != "none")
            .map(|set| match set.split(':').collect::<Vec<_>>()[..] {
                [t, l, b] => spyres_next_star::predictive::PredictiveSet::from_words(t, l, b)
                    .map_err(|e| format!("STAR_PREDICTIVE set {set}: {e}")),
                _ => Err(format!(
                    "STAR_PREDICTIVE set {set}: use <zone_type>:<zone_loc>:<bdy_loc>"
                )),
            })
            .collect::<Result<_, _>>()?;
        cfg.predictive.check()?;
    }
    // `STAR_GLITCHES=1` (`#2225`, P3a): MESA's remove_mixing_glitches at
    // MESA's defaults (in place of the lab's `STAR_SINGLETONS`).
    if on("STAR_GLITCHES")? {
        if env.vars.contains_key("STAR_SINGLETONS") {
            return Err(
                "STAR_GLITCHES removes singletons as MESA does: drop STAR_SINGLETONS".into(),
            );
        }
        cfg.glitches = Some(spyres_next_star::glitches::Glitches::default());
        cfg.remove_singletons = false;
    }
    // `STAR_MIN_D_MIX=<D>` (`#2225`, P3a): MESA's set_min_D_mix floor
    // with `min_D_mix = D` (cm^2/s) and MESA's default limits.
    if let Some(d) = num("STAR_MIN_D_MIX")? {
        cfg.min_d_mix = Some(spyres_next_star::glitches::MinDMix {
            min_d_mix: d,
            ..spyres_next_star::glitches::MinDMix::default()
        });
    }
    // `STAR_SMALL_D=<limit>` (`#2225`, P3a): MESA's remove_small_D_limit
    // under the Schwarzschild criterion (MESA's default `1e-6`).
    if let Some(l) = num("STAR_SMALL_D")? {
        cfg.conv.schwarzschild_small_d_limit = Some(l);
    }
    // `STAR_MESH_MIN_XA=<dq>` (lab): the remesher's composition floor.
    if let Some(c) = num("STAR_MESH_MIN_XA")? {
        cfg.mesh_min_dq_for_xa = c;
    }
    // `STAR_BUDGET=1` (lab): energy budget per step in steps.tsv.
    cfg.record_budget = flag("STAR_BUDGET", cfg.record_budget)?;
    // `STAR_MESA_LIMITS=1` (lab, `#2226`): MESA's timestep limits at their
    // defaults as the step rule, without a case (a case run takes them
    // from its inlists); `STAR_MESA_COEFF` and `STAR_MESA_GROWTH` override
    // `time_delta_coeff` and `max_timestep_factor` (lab arm C).
    if env.vars.contains_key("STAR_MESA_LIMITS") {
        cfg.mesa_limits = on("STAR_MESA_LIMITS")?;
        if cfg.mesa_limits {
            if cfg.dynamical_cap.is_none() {
                cfg.dynamical_cap = Some(
                    spyres_next_star::mesa_limits::DynamicalCap::default(),
                );
            }
        } else {
            cfg.dynamical_cap = None;
        }
    }
    // `STAR_SIG_TERM_LIMIT=<v>` (lab): MESA's `sig_term_limit` (default
    // 1e13; 1e99 leaves the coefficients uncapped as before `#2225`).
    if let Some(v) = num("STAR_SIG_TERM_LIMIT")? {
        cfg.sig_term_limit = v;
    }
    let mesa_coeff = num("STAR_MESA_COEFF")?;
    let mesa_growth = num("STAR_MESA_GROWTH")?;
    if !cfg.mesa_limits && (mesa_coeff.is_some() || mesa_growth.is_some()) {
        return Err("STAR_MESA_COEFF and STAR_MESA_GROWTH act only with MESA's limits (a case run or STAR_MESA_LIMITS=1)".into());
    }
    if let Some(c) = mesa_coeff {
        cfg.mesa_controls.time_delta_coeff = c;
    }
    if let Some(g) = mesa_growth {
        cfg.mesa_controls.max_timestep_factor = g;
    }
    if cfg.mesa_limits {
        // Limits the rule does not evaluate must be off (#2226).
        cfg.mesa_controls.finish()?;
        cfg.max_growth = cfg
            .mesa_controls
            .max_timestep_factor
            .max(cfg.mesa_controls.max_timestep_factor_at_high_t);
    }
    if let Some(v) = num("STAR_VETO")? {
        // Only MESA's limits read the veto; the change measure is no
        // longer an error it can judge (#2226), so a veto elsewhere
        // would be a setting that does nothing.
        if !cfg.mesa_limits {
            return Err(format!(
                "STAR_VETO={v} acts only with STAR_MESA_LIMITS=1 (and judges burn, splitting and lag errors, not the change measure, #2226); refused"
            )
            .into());
        }
        cfg.veto = v;
    }
    // `STAR_PASS_TRIGGER=<lambda>` (`#2226`): the swing trigger's calm
    // `|lambda|` (default 0.25); 0 turns the trigger, and with it the
    // corrector pass, off.
    let explicit_corrector_env = env.raw("STAR_CORRECTOR").is_some()
        || env.raw("STAR_PASS_TRIGGER").is_some()
        || on("STAR_CORRECTOR_RESPONSE")?;
    if let Some(v) = num("STAR_PASS_TRIGGER")? {
        if v.is_nan() || v < 0.0 {
            return Err(
                format!("STAR_PASS_TRIGGER={v}: not a number >= 0").into()
            );
        }
        if cfg.burn_row_compose && env.raw("STAR_PASSES").is_none() {
            cfg.passes = 2;
        }
        cfg.burn_row_compose = false;
        cfg.burn_row_coupled = false;
        cfg.corrector = if v == 0.0 {
            CorrectorPass::Off
        } else {
            CorrectorPass::Triggered(v)
        };
    }
    // `STAR_CORRECTOR=0|1`: the corrector pass on every try with its
    // splitting estimate is the default (`#2226`); `0` turns it off (one
    // pass), `1` asks for it explicitly.
    if env.raw("STAR_CORRECTOR").is_some() {
        if env.raw("STAR_PASS_TRIGGER").is_some() {
            return Err("STAR_CORRECTOR sets the pass on every try or off; \
                 STAR_PASS_TRIGGER cannot be set with it"
                .into());
        }
        if cfg.burn_row_compose && env.raw("STAR_PASSES").is_none() {
            cfg.passes = 2;
        }
        cfg.burn_row_compose = false;
        cfg.burn_row_coupled = false;
        cfg.corrector = if on("STAR_CORRECTOR")? {
            CorrectorPass::HeldD
        } else {
            CorrectorPass::Off
        };
    }
    // `STAR_MISMATCH_GATE=<m0>` (lab, `#2226`): with the pass on every try,
    // the second pass only where structure and burn disagree on the
    // step's nuclear energy by more than `m0`.
    if let Some(m0) = num("STAR_MISMATCH_GATE")? {
        if !matches!(cfg.corrector, CorrectorPass::HeldD) {
            return Err("STAR_MISMATCH_GATE needs the pass on every try".into());
        }
        cfg.mismatch_gate = Some(m0);
    }
    // `STAR_CORRECTOR_RESPONSE=1` (`#2226`): the response corrector, with
    // `STAR_RESPONSE_PASS_ABOVE=<estimate>` its second-pass threshold and
    // its step control's limits `STAR_RESPONSE_REJECT_EST=<estimate>`,
    // `STAR_RESPONSE_REJECT_CLIP=<mass fraction>` (infinite: off) and
    // order `STAR_RESPONSE_EST_ORDER=<p>` (0: no step bound).
    if on("STAR_CORRECTOR_RESPONSE")? {
        let mut r = ResponseCorrector::default();
        if let Some(t) = num("STAR_RESPONSE_PASS_ABOVE")? {
            r.second_pass_above = t;
        }
        if let Some(t) = num("STAR_RESPONSE_REJECT_EST")? {
            r.reject_est_above = t;
        }
        if let Some(t) = num("STAR_RESPONSE_REJECT_CLIP")? {
            r.reject_clip_above = t;
        }
        if let Some(t) = num("STAR_RESPONSE_EST_ORDER")? {
            r.est_order = t;
        }
        // `STAR_RESPONSE_REGROW=<factor>` (lab, `#2226`, departure): the
        // growth per step after a cut by the step control, back to the
        // size before the cut (default 2; 0: off, MESA's growth).
        if let Some(t) = num("STAR_RESPONSE_REGROW")? {
            r.regrow_factor = t;
        }
        cfg.burn_row_compose = false;
        cfg.burn_row_coupled = false;
        if env.raw("STAR_PASSES").is_none() {
            cfg.passes = 2;
        }
        cfg.corrector = CorrectorPass::Response(r);
    }
    // `STAR_BURN_ROW=compose|default|mesa|off`: burn-row consistency mode
    // is the default under MESA's limits with coupled burning (`sweeps=4`);
    // `mesa` or `off` opts out to `CorrectorPass::HeldD` with 2 passes.
    apply_burn_row_env(env, cfg, explicit_corrector_env)?;
    // `STAR_BURN_ROW_SLOPES=cell|coupled`: the burn heat answers the
    // structure cell by cell (default) or with the mixing between cells.
    apply_burn_row_slopes_env(env, cfg)?;
    // `STAR_MESH_OPS=split|merge` (lab probe): only splits or only merges.
    // `STAR_PASSES=<n>` with `STAR_CORRECTOR=1`, `STAR_KEEP_D=1` (lab
    // probes of the coupling, `#2222`).
    if let Some(n) = env.num::<usize>("STAR_PASSES")? {
        cfg.passes = n;
    }
    // `STAR_KEEP_D=0` (lab probe): later passes re-evaluate the mixing
    // coefficients (default 1 with the corrector, `#2225`).
    cfg.keep_first_pass_d = flag("STAR_KEEP_D", cfg.keep_first_pass_d)?;
    // `STAR_BDF2=1` (lab departure A'', `#2226`): BDF2 for the burn
    // increment, mixing backward Euler.
    cfg.bdf2_burn = flag("STAR_BDF2", cfg.bdf2_burn)?;
    // `STAR_TWO_STEP=1` (lab, `#2225`, `#2226`): the burnt fuel and the
    // stored heat of every cell, both by the same variable-step BDF2
    // weights, and the fuel handed to the structure by them. One switch:
    // neither half alone. Needs the total-energy form.
    if flag("STAR_TWO_STEP", false)? {
        if cfg.time_scheme != spyres_next_star::physics::TimeScheme::Bdf2
            && env.vars.contains_key("STAR_TIME_SCHEME")
        {
            return Err(
                "STAR_TIME_SCHEME=be conflicts with STAR_TWO_STEP=1".into()
            );
        }
        cfg.time_scheme = spyres_next_star::physics::TimeScheme::Bdf2;
        cfg.bdf2_burn_core_h = true;
        cfg.bdf2_fuel_heat = true;
    }
    // `STAR_CORE_EDGE=0|1|where_it_applies`: the core edge inside a layer,
    // together with `bdf2_burn` (never one alone).
    {
        use spyres_next_star::recipe::CoreEdgeUse;
        match env
            .word("STAR_CORE_EDGE", &["0", "1", "where_it_applies"])?
            .as_deref()
        {
            Some("1") => cfg.core_edge_use = CoreEdgeUse::Named,
            Some("where_it_applies") => {
                cfg.core_edge_use = CoreEdgeUse::WhereItApplies;
            }
            Some(_) => cfg.core_edge_use = CoreEdgeUse::Off,
            None => {}
        }
    }
    // `STAR_DYNAMICAL_DT=<n>` (departure from MESA, off by default): steps
    // of at most `n` dynamical times while the pressure-weighted mean of
    // `gamma1 - 4/3` is below `STAR_DYNAMICAL_DT_GAMMA` (1e-3); `0` turns the
    // cap off (same as unset).
    apply_dynamical_dt_env(env, cfg)?;
    if flag("STAR_EDGE_PROBE", false)? {
        spyres_next_star::diag::set_edge_probe(true);
    }
    // `STAR_EDGE_DQ=<dq>` (lab, `#2222`): refine mixing boundaries to cells
    // of this fraction of the star's mass (`MeshControls::boundary_dq`).
    if let Some(d) = num("STAR_EDGE_DQ")? {
        if d < 0.0 {
            return Err(format!(
                "STAR_EDGE_DQ={d}: not a number >= 0 (0 turns the cap off)"
            )
            .into());
        }
        cfg.mesh_boundary_dq = d;
    }
    // `STAR_LOG_L_UPPER=<v>`: MESA's `log_L_upper_limit`.
    if let Some(v) = num("STAR_LOG_L_UPPER")? {
        cfg.log_l_upper_limit = v;
    }
    // `STAR_SPLIT_PARENT=0` restores split cells interpolated between
    // neighbouring centres (the parent's state is the default).
    cfg.mesh_split_parent =
        env.flag("STAR_SPLIT_PARENT", cfg.mesh_split_parent)?;
    // `STAR_SPLIT_X=parent` (lab, `#2225`): split cells copy the parent's
    // composition instead of MESA's linear reconstruction (the default).
    if let Some(w) = env.word("STAR_SPLIT_X", &["parent", "linear"])? {
        cfg.mesh_split_linear_x = w != "parent";
    }
    // `STAR_SPLIT_STATE=parent` (lab, `#2225`): split cells copy the
    // parent's specific volume and energy instead of taking limited linear
    // slopes (the default).
    if let Some(w) = env.word("STAR_SPLIT_STATE", &["parent", "slopes"])? {
        cfg.mesh_split_slopes = w != "parent";
    }
    // `STAR_MESH_RATIO=0` (lab, `#2225`): do not split cells after the plan
    // until neighbours differ by at most `mesh_max_allowed_ratio`, as MESA's
    // `smooth_new_points` does (the default).
    cfg.mesh_ratio_splits =
        env.flag("STAR_MESH_RATIO", cfg.mesh_ratio_splits)?;
    // `STAR_MESH_OPS=split|merge|both` (lab): which remesh operations run;
    // unset keeps the case's (`mesh_ok_to_merge`).
    if let Some(ops) = env.word("STAR_MESH_OPS", &["split", "merge", "both"])? {
        cfg.mesh_ops = (ops != "merge", ops != "split");
    }
    Ok(())
}

/// Records and verifies runtime receipts for the 4 RSP controls in
/// `run_rsp` (`star_job.create_rsp_model`,
/// `controls.rsp_relax_initial_model`,
/// `controls.use_other_rsp_build_model`,
/// `controls.use_other_rsp_linear_analysis`).
///
/// # Errors
/// Returns a formatted `CFG_RECEIPT_*` error string when any active RSP
/// expectation is missing or mismatched.
pub fn check_rsp_receipts(
    rc: &spyres_next_star::receipts::ReceiptHandle,
    create_rsp_model: bool,
    rsp_relax_initial_model: bool,
    used_other_rsp_build_model: bool,
    used_other_rsp_linear_analysis: bool,
) -> Result<(), String> {
    use spyres_next_star::receipts::ReceiptValue;
    let at = "crates/spyres-next-lab/src/star_run.rs:1168";
    rc.take(
        "create_rsp_model",
        ReceiptValue::Bool(create_rsp_model),
        "run_rsp",
        at,
    );
    rc.take(
        "rsp_relax_initial_model",
        ReceiptValue::Bool(rsp_relax_initial_model),
        "run_rsp",
        at,
    );
    rc.take(
        "use_other_rsp_build_model",
        ReceiptValue::Bool(used_other_rsp_build_model),
        "run_rsp",
        at,
    );
    rc.take(
        "use_other_rsp_linear_analysis",
        ReceiptValue::Bool(used_other_rsp_linear_analysis),
        "run_rsp",
        at,
    );
    rc.verify_after_step1().map(|_| ()).map_err(|violations| {
        format!(
            "RSP receipt check failed:\n{}",
            spyres_next_star::receipts::format_violations(&violations)
        )
    })
}

/// Runs an RSP case (`create_rsp_model = .true.` or RSP `load_saved_model`)
/// through `spyres-next-rsp` (`#2407`), writing `LOGS/history.data`,
/// `steps.tsv`, `run.txt`, and any requested terminal `.mod`, and printing any
/// period / energy-conservation verdict from `hooks`.
#[allow(clippy::too_many_lines)]
fn run_rsp(
    rsp: &crate::intake::start::RspSpec,
    case: &crate::intake::CaseConfig,
    mut hooks: Option<Box<dyn StarHooks>>,
    inlist_dir: Option<&Path>,
    out: &Path,
    arg_max_steps: u64,
    t_main: std::time::Instant,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::intake::start::RspStartMode;
    use spyres_next_rsp::driver::RspRunner;
    use spyres_next_rsp::envelope::{build_envelope, DerivedConsts};
    use spyres_next_rsp::lina::run_lina;
    use spyres_next_rsp::micro::RspMicro;
    use spyres_next_rsp::mod_io::read_rsp_mod;
    use spyres_next_star::consts::{L_SUN, R_SUN};
    use std::fmt::Write as _;
    use std::sync::Arc;

    const SEC_PER_DAY: f64 = 86_400.0;
    const SEC_PER_YEAR: f64 = 365.25 * SEC_PER_DAY;
    const HIST_COLS: [&str; 16] = [
        "model_number",
        "star_age",
        "star_age_day",
        "num_zones",
        "log_L",
        "log_Teff",
        "log_R",
        "rsp_period_in_days",
        "rsp_num_periods",
        "rsp_GREKM_avg_abs",
        "rsp_DeltaR",
        "rsp_DeltaMag",
        "rel_E_err",
        "log_rel_run_E_err",
        "num_retries",
        "num_iters",
    ];

    std::fs::create_dir_all(out.join("LOGS"))?;
    // Only these four are followed on the RSP path so far; the others are
    // named in `run.txt`, not silently passed (`#2432`).
    let (followed, not_followed): (Vec<_>, Vec<_>) =
        case.receipt_expectations().into_iter().partition(|e| {
            matches!(
                e.name.as_str(),
                "create_rsp_model"
                    | "rsp_relax_initial_model"
                    | "use_other_rsp_build_model"
                    | "use_other_rsp_linear_analysis"
                    | "required_termination_code_string"
            )
        });
    let rsp_has_req_setting = followed.iter().any(|e| {
        e.group == "star_job" && e.name == "required_termination_code_string"
    });
    let rsp_rc = spyres_next_star::receipts::ReceiptHandle::new(followed);
    let is_create_rsp = matches!(rsp.start_mode, RspStartMode::Create);
    let (mut runner, net_name) = match &rsp.start_mode {
        RspStartMode::Create => {
            let species = spyres_next_micro::species_of_net_in_dir(
                &rsp.net_name,
                inlist_dir,
            )?;
            let cat = spyres_chem::NuclideCatalog::builtin_ref();
            let mut chem_ids = Vec::with_capacity(species.len());
            for sp in &species {
                let cid = cat.get_nuclide_index(&sp.name).ok_or_else(|| {
                    format!(
                        "network '{}': unknown isotope '{}'",
                        rsp.net_name, sp.name
                    )
                })?;
                chem_ids.push(cid);
            }
            chem_ids.sort_unstable();
            let micro = Arc::new(RspMicro::new_with_eos(
                chem_ids,
                &rsp.params,
                rsp.use_pc,
                rsp.use_skye,
            )?);
            if let Some(h) = hooks.as_deref_mut() {
                let mut build_one =
                    |teff: f64, lum_lsun: f64| -> Result<(f64, f64), String> {
                        let mut p = rsp.params.clone();
                        p.teff = teff;
                        p.lum = lum_lsun;
                        p.nmodes = p.nmodes.max(1);
                        let env = build_envelope(&p, &micro)
                            .map_err(|e| format!("{e}"))?;
                        let dc = DerivedConsts::from_params(&p, env.nz);
                        let lina = run_lina(&env, &micro, &p, &dc)
                            .map_err(|e| format!("{e}"))?;
                        let period_sec =
                            lina.periods_sec.first().copied().ok_or_else(
                                || "LINA returned no periods".to_owned(),
                            )?;
                        let growth_rate =
                            lina.growth_rates.first().copied().ok_or_else(
                                || "LINA returned no growth rates".to_owned(),
                            )?;
                        Ok((period_sec, growth_rate))
                    };
                if let Some(lines) =
                    h.rsp_build_model(inlist_dir, out, &mut build_one)?
                {
                    check_rsp_receipts(
                        &rsp_rc,
                        is_create_rsp,
                        rsp.params.relax_initial_model,
                        true,
                        h.uses_rsp_linear_analysis(),
                    )?;
                    for line in &lines {
                        println!("{line}");
                    }
                    let wall_s = t_main.elapsed().as_secs_f64();
                    let mut run_txt = String::new();
                    let _ = writeln!(run_txt, "mode: rsp (spyres-next-rsp)");
                    let _ = writeln!(run_txt, "stop: other_rsp_build_model");
                    let _ = writeln!(run_txt, "wall_s: {wall_s:.3}");
                    for line in rsp_rc.summary_lines() {
                        let _ = writeln!(run_txt, "{line}");
                    }
                    for line in &lines {
                        let _ = writeln!(run_txt, "{line}");
                    }
                    let _ = writeln!(run_txt, "\n{}", case.report.summary());
                    write_unreceipted_warnings(&mut run_txt, &case.report);
                    std::fs::write(out.join("run.txt"), &run_txt)?;
                    return Ok(());
                }
            }
            let used_lina_hook = hooks
                .as_deref()
                .is_some_and(|h| h.uses_rsp_linear_analysis());
            check_rsp_receipts(
                &rsp_rc,
                is_create_rsp,
                rsp.params.relax_initial_model,
                false,
                used_lina_hook,
            )?;
            let runner = match hooks.as_deref_mut() {
                Some(h) if h.uses_rsp_linear_analysis() => {
                    RspRunner::with_shared_micro_and_linear_analysis(
                        rsp.params.clone(),
                        micro,
                        Some(
                            |st: &spyres_next_rsp::state::RspState,
                             m: &RspMicro,
                             p: &spyres_next_rsp::params::RspParams| {
                                let pulse =
                                    spyres_next_rsp::pulse_gyre::export_gyre_pulse_data(
                                        st, m,
                                    )?;
                                let req =
                                    spyres_next_star::hooks::RspLinearAnalysisRequest {
                                        case_dir: inlist_dir,
                                        out_dir: out,
                                        nz: st.nz,
                                        global_data: &pulse.global_data,
                                        point_data: &pulse.point_data,
                                        schema: pulse.schema,
                                        mode_for_setting_periodlin: p
                                            .mode_for_setting_periodlin,
                                    };
                                h.rsp_linear_analysis(&req).map_err(
                                    spyres_next_rsp::envelope::EnvelopeError::InvalidInput,
                                )
                            },
                        ),
                    )?
                }
                _ => RspRunner::with_shared_micro(rsp.params.clone(), micro)?,
            };
            (runner, rsp.net_name.clone())
        }
        RspStartMode::Load(path) => {
            check_rsp_receipts(
                &rsp_rc,
                is_create_rsp,
                rsp.params.relax_initial_model,
                false,
                false,
            )?;
            let mod_data = read_rsp_mod(path)?;
            let net = mod_data.net_name.clone();
            let micro =
                Arc::new(RspMicro::from_mod_data(&mod_data, &rsp.params)?);
            let r = RspRunner::from_mod(
                rsp.params.clone(),
                micro,
                &mod_data,
                rsp.reset_age_yr,
                rsp.reset_model_number,
                rsp.reset_cum_e_err,
            )?;
            (r, net)
        }
    };

    let lina_nmodes = runner
        .lina()
        .periods_sec
        .len()
        .min(runner.lina().growth_rates.len());
    let lina_f0 = lina_fundamental_mode(runner.lina());
    if let Some(lina_table) = format_lina_period_growth(runner.lina()) {
        std::fs::write(out.join("LOGS/LINA_period_growth.data"), lina_table)?;
    }
    if let Some((lina_p0_d, lina_g0)) = lina_f0 {
        println!("lina_period_d_f0 {lina_p0_d:.16e}");
        println!("lina_growth_rate_f0 {lina_g0:.16e}");
    }

    let max_steps = match (arg_max_steps, rsp.max_model_number) {
        (0, 0) => usize::MAX,
        (a, 0) => usize::try_from(a).unwrap_or(usize::MAX),
        (0, m) => usize::try_from(m).unwrap_or(usize::MAX),
        (a, m) => usize::try_from(a.min(m)).unwrap_or(usize::MAX),
    };
    let stop_periods = rsp.stop_periods.or(rsp.params.max_num_periods);

    let mut hist = String::new();
    let _ = writeln!(hist, "{:>12} {:>12}", "version_number", "26.4.1");
    let _ = writeln!(hist, "{:>12}", "1");
    let _ = writeln!(hist, "{:>12}", "spyres-next-rsp");
    let _ = writeln!(hist);
    for idx in 0..HIST_COLS.len() {
        if idx > 0 {
            hist.push(' ');
        }
        let _ = write!(hist, "{:>20}", idx + 1);
    }
    hist.push('\n');
    for (idx, col) in HIST_COLS.iter().enumerate() {
        if idx > 0 {
            hist.push(' ');
        }
        let _ = write!(hist, "{col:>20}");
    }
    hist.push('\n');

    let write_hist_row = |buf: &mut String,
                          st: &spyres_next_rsp::state::RspState,
                          iters: usize| {
        let log_l = spyres_math::log10((st.lum[0] / L_SUN).max(1.0e-99));
        let log_teff = spyres_math::log10(st.teff.max(1.0e-99));
        let log_r = spyres_math::log10((st.r[0] / R_SUN).max(1.0e-99));
        let log_run_e = if st.rel_run_e_err.abs() > 0.0 {
            spyres_math::log10(st.rel_run_e_err.abs())
        } else {
            -99.0
        };
        let _ = writeln!(
            buf,
            "{:>20} {:>20.12e} {:>20.12e} {:>20} {:>20.12e} {:>20.12e} \
                 {:>20.12e} {:>20.12e} {:>20} {:>20.12e} {:>20.12e} {:>20.12e} \
                 {:>20.12e} {:>20.12e} {:>20} {:>20}",
            st.model_number,
            st.time_sec / SEC_PER_YEAR,
            st.time_sec / SEC_PER_DAY,
            st.nz,
            log_l,
            log_teff,
            log_r,
            st.period / SEC_PER_DAY,
            st.num_periods,
            st.grekm_avg_abs,
            st.delta_r,
            st.delta_mag,
            st.rel_e_err,
            log_run_e,
            st.total_retries,
            iters,
        );
    };

    let mut steps_tsv = String::from(
        "model\tdt\titers\tretries\tteff\trel_E_err\trel_run_E_err\n",
    );
    let mut hist_file = std::io::BufWriter::new(std::fs::File::create(
        out.join("LOGS/history.data"),
    )?);
    let mut last_flush = std::time::Instant::now();
    let stop_flag = install_stop_handler();
    let flush_interval = std::time::Duration::from_secs(10);
    {
        use std::io::Write as _;
        hist_file.write_all(hist.as_bytes())?;
        hist_file.flush()?;
        hist.clear();
    }
    let init_st = runner.state();
    write_hist_row(&mut hist, init_st, 0);
    {
        use std::io::Write as _;
        hist_file.write_all(hist.as_bytes())?;
        hist_file.flush()?;
        hist.clear();
    }
    let mut last_written_model = Some(init_st.model_number);
    let mut streamed_rows = 0u64;

    let mut stop_reason = String::from("max_model_number");
    let mut total_iters = 0usize;
    let mut total_retries = 0usize;
    let hist_int = rsp.history_interval.max(1);

    loop {
        if stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
            stop_reason = format!(
                "stopped from outside at model {}",
                runner.state().model_number
            );
            break;
        }
        if runner.state().model_number >= max_steps {
            break;
        }
        let rep = runner.step()?;
        total_iters += rep.iters;
        total_retries += rep.retries;
        let _ = writeln!(
            steps_tsv,
            "{}\t{:.17e}\t{}\t{}\t{:.17e}\t{:.17e}\t{:.17e}",
            rep.model_number,
            rep.dt,
            rep.iters,
            rep.retries,
            rep.teff,
            rep.rel_e_err,
            rep.rel_run_e_err
        );
        if rep.model_number % hist_int == 0 {
            use std::io::Write as _;
            write_hist_row(&mut hist, runner.state(), rep.iters);
            hist_file.write_all(hist.as_bytes())?;
            hist.clear();
            streamed_rows += 1;
            if streamed_rows == 1 || last_flush.elapsed() >= flush_interval {
                hist_file.flush()?;
                last_flush = std::time::Instant::now();
            }
            last_written_model = Some(rep.model_number);
        }
        if let Some(sp) = stop_periods {
            if rep.num_periods >= sp {
                stop_reason = format!("rsp_num_periods >= {sp}");
                break;
            }
        }
        if let Some(mp) = rsp.params.max_num_periods {
            if rep.num_periods >= mp {
                stop_reason = format!("RSP_max_num_periods >= {mp}");
                break;
            }
        }
    }

    let st = runner.state();
    {
        use std::io::Write as _;
        if last_written_model != Some(st.model_number) {
            write_hist_row(&mut hist, st, total_iters);
            hist_file.write_all(hist.as_bytes())?;
            hist.clear();
        }
        hist_file.flush()?;
    }
    std::fs::write(out.join("steps.tsv"), &steps_tsv)?;

    let period_d = st.period / SEC_PER_DAY;
    let rel_run_e_err = st.rel_run_e_err;
    let reached_target_periods =
        stop_periods.is_none_or(|sp| st.num_periods >= sp);
    let verdict = if reached_target_periods {
        hooks.and_then(|h| {
            h.rsp_verdict(period_d, rsp.target_period_days, rel_run_e_err)
        })
    } else {
        None
    };

    if let Some(ref v) = verdict {
        println!("rel_run_E_err {rel_run_e_err:.16e}");
        println!("{v}");
    }

    let wall_s = t_main.elapsed().as_secs_f64();
    let mut run_txt = String::new();
    let _ = writeln!(run_txt, "mode: rsp (spyres-next-rsp)");
    let _ = writeln!(run_txt, "stop: {stop_reason}");
    let _ = writeln!(run_txt, "steps: {}", st.model_number);
    let _ = writeln!(run_txt, "total_iters: {total_iters}");
    let _ = writeln!(run_txt, "total_retries: {total_retries}");
    let _ = writeln!(run_txt, "num_periods: {}", st.num_periods);
    let _ = writeln!(run_txt, "period_d: {period_d:.12}");
    let _ = writeln!(run_txt, "growth: {:.12e}", st.grekm_avg_abs);
    if let Some((lina_p0_d, lina_g0)) = lina_f0 {
        let _ = writeln!(run_txt, "lina_nmodes: {lina_nmodes}");
        let _ = writeln!(run_txt, "lina_period_d_f0: {lina_p0_d:.16e}");
        let _ = writeln!(run_txt, "lina_growth_rate_f0: {lina_g0:.16e}");
    }
    if st.period_lin > 0.0 {
        let period_lin_d = st.period_lin / SEC_PER_DAY;
        let _ = writeln!(run_txt, "period_lin_d: {period_lin_d:.16e}");
    }
    let _ = writeln!(run_txt, "delta_r: {:.12e}", st.delta_r);
    let _ = writeln!(run_txt, "delta_mag: {:.12e}", st.delta_mag);
    let _ = writeln!(run_txt, "rel_e_err: {:.12e}", st.rel_e_err);
    let _ = writeln!(run_txt, "rel_run_e_err: {rel_run_e_err:.16e}");
    let _ = writeln!(run_txt, "wall_s: {wall_s:.3}");
    if let Some(target) = rsp.target_period_days {
        let _ = writeln!(run_txt, "target_period_days: {target:.16}");
    }
    if let Some(ref v) = verdict {
        let _ = writeln!(run_txt, "verdict: {v}");
    }
    let rsp_case = std::env::var("STAR_CASE_NAME")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "rsp".to_owned());
    let rsp_ending = verdict.as_ref().map(|v| {
        let ok = spyres_next_star::hooks::require_good_verdict(
            "rsp",
            &stop_reason,
            Some(v.as_str()),
        )
        .is_ok();
        spyres_next_star::hooks::Ending {
            values: vec![
                ("period_d", period_d),
                ("rel_run_e_err", rel_run_e_err),
            ],
            lines: vec![v.clone()],
            verdict: if ok {
                spyres_next_star::hooks::CheckVerdict::Passed
            } else {
                spyres_next_star::hooks::CheckVerdict::Failed
            },
        }
    });
    let mut req_codes = case.required_termination_codes();
    if req_codes.is_empty() && rsp_has_req_setting {
        req_codes.push(String::new());
    }
    rsp_rc.take(
        "required_termination_code_string",
        spyres_next_star::receipts::ReceiptValue::Present,
        "run_rsp",
        "crates/spyres-next-lab/src/star_run.rs:1785",
    );
    let rsp_own_line = format_own_check_line_with_required(
        &rsp_case,
        spyres_next_star::run::StopKind::CaseHook,
        rsp_ending.as_ref(),
        None,
        &stop_reason,
        &req_codes,
    );
    let _ = writeln!(run_txt, "{rsp_own_line}");
    println!("{rsp_own_line}");
    for line in rsp_rc.summary_lines() {
        let _ = writeln!(run_txt, "{line}");
    }
    if !not_followed.is_empty() {
        let names: Vec<&str> =
            not_followed.iter().map(|e| e.name.as_str()).collect();
        let _ = writeln!(
            run_txt,
            "WARNING [CFG_UNRECEIPTED_SETTING] not yet followed on the RSP \
             path: {}",
            names.join(", ")
        );
    }
    if rsp.save_model_when_terminate {
        if let Some(ref name) = rsp.save_model_filename {
            runner.save_mod(&out.join(name), &net_name)?;
            let _ =
                writeln!(run_txt, "save_model_when_terminate: wrote {name}");
        } else {
            return Err(
                "save_model_when_terminate = .true. requires a defined \
                 save_model_filename"
                    .into(),
            );
        }
    }
    let _ = writeln!(run_txt, "\n{}", case.report.summary());
    write_unreceipted_warnings(&mut run_txt, &case.report);
    std::fs::write(out.join("run.txt"), &run_txt)?;
    if verdict.is_some() || stop_periods.is_some() {
        spyres_next_star::hooks::require_good_verdict(
            "rsp verdict failed",
            &stop_reason,
            verdict.as_deref(),
        )?;
    }
    Ok(())
}

/// As [`run`], in a case run (`STAR_INLISTS`) with the case's hooks from
/// `hooks_for`: their declaration is applied in the intake before refusals
/// are judged ([`crate::intake::CaseConfig::apply_declaration`]), and they
/// run in the evolution ([`spyres_next_star::run::evolve_hooked`]).
///
/// The three default-candidate `STAR_*` switches shared across `star_run`,
/// `binary_run`, `astero_run`, and `multi_stars_run`.
pub const DEFAULT_CANDIDATE_STAR_ENV: &[&str] =
    &["STAR_BURN_ROW", "STAR_BURN_ROW_SLOPES", "STAR_DYNAMICAL_DT"];

/// The three opt-in mesh-planner `STAR_*` switches shared across `star_run`,
/// `binary_run`, `astero_run`, and `multi_stars_run`.
pub const MESH_SMOOTH_STAR_ENV: &[&str] = &[
    "STAR_MESH_PLANNER",
    "STAR_MESH_SMOOTH_CAP",
    "STAR_MESH_SMOOTH_SCALE",
];

fn apply_mesh_planner_env(
    env: &Env,
    cfg: &mut StarConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(p) =
        env.word("STAR_MESH_PLANNER", &["targets", "mesa", "smooth"])?
    {
        cfg.mesh_mesa_planner = p == "mesa";
        cfg.mesh_smooth_planner = p == "smooth";
        if p == "smooth" {
            // `0.72 = mean cell against largest cell, chosen on four stars`
            // (MESA bounds max change per cell whereas `n = round(I(M))` sets
            // average cell size); `1.25` is the matching upward ratio cap.
            // Explicit `STAR_MESH_SMOOTH_SCALE` / `STAR_MESH_SMOOTH_CAP` below
            // override either default.
            cfg.mesh_smooth_delta_scale = 0.72;
            cfg.mesh_smooth_target_ratio_cap = Some(1.25);
        } else {
            cfg.mesh_smooth_delta_scale = 1.0;
            cfg.mesh_smooth_target_ratio_cap = None;
        }
    }
    // `STAR_MESH_SMOOTH_SCALE=<scale>` (lab): target-size multiplier override
    // for `STAR_MESH_PLANNER=smooth` (`0.72` by default under `smooth`, `1.0`
    // otherwise; 0.72 = mean cell against largest cell, chosen on four stars).
    if let Some(s) = env.num::<f64>("STAR_MESH_SMOOTH_SCALE")? {
        if !(s.is_finite() && s > 0.0) {
            return Err(
                format!("STAR_MESH_SMOOTH_SCALE={s}: expected > 0").into()
            );
        }
        cfg.mesh_smooth_delta_scale = s;
    }
    // `STAR_MESH_SMOOTH_CAP=<ratio>` (lab): upward target-ratio cap override
    // inside unpinned smooth-planner segments (`Some(1.25)` by default under
    // `smooth`, `None` otherwise).
    if let Some(r) = env.num::<f64>("STAR_MESH_SMOOTH_CAP")? {
        if !(r.is_finite() && r > 1.0) {
            return Err(
                format!("STAR_MESH_SMOOTH_CAP={r}: expected > 1").into()
            );
        }
        cfg.mesh_smooth_target_ratio_cap = Some(r);
    }
    Ok(())
}

fn apply_mesh_planner_env_pairs(
    pairs: &[(&str, &str)],
    cfg: &mut StarConfig,
) -> Result<(), String> {
    let filtered: Vec<(String, String)> = pairs
        .iter()
        .filter(|(k, _)| MESH_SMOOTH_STAR_ENV.contains(k))
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    if filtered.is_empty() {
        return Ok(());
    }
    let env = Env::from_owned_pairs(filtered)?;
    apply_mesh_planner_env(&env, cfg).map_err(|e| e.to_string())
}

/// Reads only [`MESH_SMOOTH_STAR_ENV`] (`STAR_MESH_PLANNER`,
/// `STAR_MESH_SMOOTH_CAP`, `STAR_MESH_SMOOTH_SCALE`) from the process
/// environment using the exact validation logic of `apply_env`. Leaves `cfg`
/// untouched when none of those three variables are set.
///
/// # Errors
/// Returns a string describing any invalid value.
pub fn apply_mesh_planner_env_from_process(
    cfg: &mut StarConfig,
) -> Result<(), String> {
    let mut pairs = Vec::new();
    for &key in MESH_SMOOTH_STAR_ENV {
        if let Some(val) = std::env::var_os(key) {
            let val = val
                .into_string()
                .map_err(|_| format!("{key}: value is not UTF-8"))?;
            pairs.push((key, val));
        }
    }
    if pairs.is_empty() {
        return Ok(());
    }
    let borrowed: Vec<(&str, &str)> =
        pairs.iter().map(|(k, v)| (*k, v.as_str())).collect();
    apply_mesh_planner_env_pairs(&borrowed, cfg)
}

/// The opt-in mix-heat `STAR_*` switch shared across `star_run`,
/// `binary_run`, `astero_run`, and `multi_stars_run`.
pub const MIX_HEAT_STAR_ENV: &[&str] =
    &["STAR_MIX_CARRIES_HEAT", "STAR_MIX_HEAT_CHECK_HALF_E"];

fn apply_mix_carries_heat_env_pairs(
    pairs: &[(&str, &str)],
    cfg: &mut StarConfig,
) -> Result<(), String> {
    let filtered: Vec<(String, String)> = pairs
        .iter()
        .filter(|(k, _)| MIX_HEAT_STAR_ENV.contains(k))
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    if filtered.is_empty() {
        return Ok(());
    }
    let env = Env::from_owned_pairs(filtered)?;
    cfg.mix_carries_heat =
        env.flag("STAR_MIX_CARRIES_HEAT", cfg.mix_carries_heat)?;
    Ok(())
}

/// Reads only [`MIX_HEAT_STAR_ENV`] (`STAR_MIX_CARRIES_HEAT`) from the
/// process environment using the exact validation logic of `apply_env`.
/// Leaves `cfg` untouched when unset.
///
/// # Errors
/// Returns a string describing any invalid value.
pub fn apply_mix_carries_heat_env_from_process(
    cfg: &mut StarConfig,
) -> Result<(), String> {
    let mut pairs = Vec::new();
    for &key in MIX_HEAT_STAR_ENV {
        if let Some(val) = std::env::var_os(key) {
            let val = val
                .into_string()
                .map_err(|_| format!("{key}: value is not UTF-8"))?;
            pairs.push((key, val));
        }
    }
    if pairs.is_empty() {
        return Ok(());
    }
    let borrowed: Vec<(&str, &str)> =
        pairs.iter().map(|(k, v)| (*k, v.as_str())).collect();
    apply_mix_carries_heat_env_pairs(&borrowed, cfg)
}

/// The `STAR_SPECIES_D` switch shared across `star_run`, `binary_run`,
/// `astero_run`, and `multi_stars_run`.
pub const SPECIES_D_STAR_ENV: &[&str] = &["STAR_SPECIES_D"];

fn apply_species_d_env_pairs(
    pairs: &[(&str, &str)],
    cfg: &mut StarConfig,
) -> Result<(), String> {
    let raw = pairs
        .iter()
        .rev()
        .find(|(k, _)| *k == "STAR_SPECIES_D")
        .map(|(_, v)| *v);
    let follow = match raw {
        None => return Ok(()),
        Some("start") => false,
        Some("follow") => true,
        Some(other) => {
            return Err(format!(
                "STAR_SPECIES_D: expected 'start' or 'follow', got '{other}'"
            ));
        }
    };
    if let Some(run) = cfg.rotation_run.as_mut() {
        run.species_d_follow = follow;
    }
    Ok(())
}

/// Reads only [`SPECIES_D_STAR_ENV`] (`STAR_SPECIES_D=start|follow`) from the
/// process environment, validating the value even when rotation is off and
/// leaving `cfg.rotation_run` at its default (`follow`) when unset.
///
/// # Errors
/// Returns a string describing any invalid value.
pub fn apply_species_d_env_from_process(
    cfg: &mut StarConfig,
) -> Result<(), String> {
    let Some(val) = std::env::var_os("STAR_SPECIES_D") else {
        return Ok(());
    };
    let val = val
        .into_string()
        .map_err(|_| "STAR_SPECIES_D: value is not UTF-8".to_owned())?;
    apply_species_d_env_pairs(&[("STAR_SPECIES_D", val.as_str())], cfg)
}

/// Formats the active `species_d_follow` setting for inclusion in `run.txt`.
#[must_use]
pub fn format_species_d_settings(cfg: &StarConfig) -> String {
    let mode = match cfg.rotation_run.as_ref() {
        Some(run) if !run.species_d_follow => "start",
        _ => "follow",
    };
    format!("species_d_follow: {mode}")
}

/// The accuracy-dial `STAR_*` switches shared across `star_run`, `binary_run`,
/// `astero_run`, and `multi_stars_run`.
pub const ACCURACY_STAR_ENV: &[&str] = &[
    "STAR_ACCURACY",
    "STAR_ACCURACY_STEPS",
    "STAR_ACCURACY_LAYERS",
    "STAR_ACCURACY_SOLVER",
];

fn parse_accuracy_env_val(
    name: &str,
    raw: &str,
) -> Result<spyres_next_engine::dial::Accuracy, String> {
    let v: f64 = raw.parse().map_err(|_| {
        format!("{name}: expected 0.5, 1, 2, 4, or 8, got '{raw}'")
    })?;
    spyres_next_engine::dial::Accuracy::from_factor(v)
        .map_err(|e| format!("{name}: {e}"))
}

fn parse_accuracy_env_pairs(
    pairs: &[(&str, &str)],
) -> Result<
    (
        spyres_next_engine::dial::Accuracy,
        spyres_next_star::accuracy::AccuracyFactors,
    ),
    String,
> {
    let find = |key: &str| {
        pairs.iter().rev().find(|(k, _)| *k == key).map(|(_, v)| *v)
    };
    let primary = match find("STAR_ACCURACY") {
        Some(raw) => parse_accuracy_env_val("STAR_ACCURACY", raw)?,
        None => spyres_next_engine::dial::Accuracy::One,
    };
    let mut factors =
        spyres_next_star::accuracy::AccuracyFactors::uniform(primary);
    if let Some(raw) = find("STAR_ACCURACY_STEPS") {
        factors.steps = parse_accuracy_env_val("STAR_ACCURACY_STEPS", raw)?;
    }
    if let Some(raw) = find("STAR_ACCURACY_LAYERS") {
        factors.layers = parse_accuracy_env_val("STAR_ACCURACY_LAYERS", raw)?;
    }
    if let Some(raw) = find("STAR_ACCURACY_SOLVER") {
        factors.solver = parse_accuracy_env_val("STAR_ACCURACY_SOLVER", raw)?;
    }
    Ok((primary, factors))
}

fn apply_accuracy_env_pairs(
    pairs: &[(&str, &str)],
    cfg: &mut StarConfig,
) -> Result<Option<spyres_next_star::accuracy::AccuracyReport>, String> {
    let (primary, factors) = parse_accuracy_env_pairs(pairs)?;
    cfg.accuracy = factors;
    spyres_next_star::accuracy::apply_accuracy_dial_with_primary(cfg, primary)
        .map_err(|e| e.to_string())
}

/// Reads [`ACCURACY_STAR_ENV`] from the process environment and returns
/// `(asked_primary, factors)` without mutating a [`StarConfig`].
///
/// # Errors
/// Returns a string describing any non-UTF-8 or invalid accuracy factor.
pub fn parse_accuracy_env_from_process() -> Result<
    (
        spyres_next_engine::dial::Accuracy,
        spyres_next_star::accuracy::AccuracyFactors,
    ),
    String,
> {
    let mut owned: Vec<(&'static str, String)> = Vec::new();
    for &key in ACCURACY_STAR_ENV {
        if let Some(val) = std::env::var_os(key) {
            let s = val
                .into_string()
                .map_err(|_| format!("{key}: value is not UTF-8"))?;
            owned.push((key, s));
        }
    }
    let pairs: Vec<(&str, &str)> =
        owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
    parse_accuracy_env_pairs(&pairs)
}

/// Reads [`ACCURACY_STAR_ENV`] from the process environment, sets
/// `cfg.accuracy`, and applies the dial once to `cfg`.
///
/// # Errors
/// Returns a string describing any invalid factor or refused control.
pub fn apply_accuracy_env_from_process(
    cfg: &mut StarConfig,
) -> Result<Option<spyres_next_star::accuracy::AccuracyReport>, String> {
    let (primary, factors) = parse_accuracy_env_from_process()?;
    cfg.accuracy = factors;
    spyres_next_star::accuracy::apply_accuracy_dial_with_primary(cfg, primary)
        .map_err(|e| e.to_string())
}

/// Formats the active `neu_mean` rule for inclusion in `run.txt`.
#[must_use]
pub fn format_neu_mean_settings(cfg: &StarConfig) -> String {
    match (cfg.neu_mean, cfg.time_scheme) {
        (true, spyres_next_star::physics::TimeScheme::Bdf2) => {
            "neu_mean: true (end on BDF2 steps, mean on first-order fallbacks)"
                .to_owned()
        }
        (true, _) => "neu_mean: true (mean on backward Euler steps)".to_owned(),
        (false, _) => "neu_mean: false (end value)".to_owned(),
    }
}

/// Formats the active mix-heat setting for inclusion in `run.txt`.
#[must_use]
pub fn format_mix_carries_heat_settings(cfg: &StarConfig) -> String {
    format!("mix_carries_heat: {}", cfg.mix_carries_heat)
}

/// Formats the active mesh-planner settings for inclusion in `run.txt`.
#[must_use]
pub fn format_mesh_planner_settings(cfg: &StarConfig) -> String {
    format!(
        "star_mesh_planner_switches: mesa={} smooth={} smooth_cap={:?} smooth_scale={}",
        cfg.mesh_mesa_planner,
        cfg.mesh_smooth_planner,
        cfg.mesh_smooth_target_ratio_cap,
        cfg.mesh_smooth_delta_scale
    )
}

fn apply_burn_row_env(
    env: &Env,
    cfg: &mut StarConfig,
    explicit_corrector_env: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let num = |k: &str| env.f64(k);
    match env.raw("STAR_BURN_ROW").as_deref() {
        None | Some("") | Some("default") => {
            if cfg.mesa_limits
                && cfg.coupled_composition
                && cfg.burn_composition
                && !cfg.time_lte
                && !cfg.burn_lte
                && !explicit_corrector_env
            {
                if !cfg.burn_row_compose {
                    cfg.enable_burn_row_compose(8);
                }
                if let CorrectorPass::Response(ref mut r) = cfg.corrector {
                    if let Some(t) = num("STAR_RESPONSE_PASS_ABOVE")? {
                        r.second_pass_above = t;
                    }
                    if let Some(t) = num("STAR_RESPONSE_REJECT_EST")? {
                        r.reject_est_above = t;
                    }
                    if let Some(t) = num("STAR_RESPONSE_REJECT_CLIP")? {
                        r.reject_clip_above = t;
                    }
                    if let Some(t) = num("STAR_RESPONSE_EST_ORDER")? {
                        r.est_order = t;
                    }
                    if let Some(t) = num("STAR_RESPONSE_REGROW")? {
                        r.regrow_factor = t;
                    }
                }
                if let Some(sweeps) =
                    env.num::<usize>("STAR_BURN_ROW_SWEEPS")?
                {
                    if sweeps < 2 {
                        return Err(format!(
                            "STAR_BURN_ROW_SWEEPS={sweeps}: must be >= 2"
                        )
                        .into());
                    }
                    cfg.passes = sweeps;
                }
                if let Some(cell_tol) = num("STAR_BURN_ROW_CELL_TOL")? {
                    if !cell_tol.is_finite() || cell_tol < 0.0 {
                        return Err(format!(
                            "STAR_BURN_ROW_CELL_TOL={cell_tol}: must be finite >= 0"
                        )
                        .into());
                    }
                    cfg.burn_row_cell_tol = cell_tol;
                }
                if let Some(l1_tol) = num("STAR_BURN_ROW_L1_TOL")? {
                    if !l1_tol.is_finite() || l1_tol < 0.0 {
                        return Err(format!(
                            "STAR_BURN_ROW_L1_TOL={l1_tol}: must be finite >= 0"
                        )
                        .into());
                    }
                    cfg.burn_row_l1_tol = l1_tol;
                }
                if let Some(tm) = env.num::<u64>("STAR_BURN_ROW_TRACE_MODEL")? {
                    cfg.burn_row_trace_model = Some(tm);
                }
            } else if !explicit_corrector_env && cfg.burn_row_compose {
                cfg.burn_row_compose = false;
                cfg.burn_row_coupled = false;
                if matches!(cfg.corrector, CorrectorPass::Response(_)) {
                    cfg.corrector = CorrectorPass::HeldD;
                }
                if env.raw("STAR_PASSES").is_none() {
                    cfg.passes = 2;
                }
            }
        }
        Some("compose") => {
            let mut r =
                spyres_next_star::recipe::StarConfig::response_burn_row();
            if let Some(t) = num("STAR_RESPONSE_PASS_ABOVE")? {
                r.second_pass_above = t;
            }
            if let Some(t) = num("STAR_RESPONSE_REJECT_EST")? {
                r.reject_est_above = t;
            }
            if let Some(t) = num("STAR_RESPONSE_REJECT_CLIP")? {
                r.reject_clip_above = t;
            }
            if let Some(t) = num("STAR_RESPONSE_EST_ORDER")? {
                r.est_order = t;
            }
            if let Some(t) = num("STAR_RESPONSE_REGROW")? {
                r.regrow_factor = t;
            }
            let sweeps = env.num::<usize>("STAR_BURN_ROW_SWEEPS")?.unwrap_or(8);
            if sweeps < 2 {
                return Err(format!(
                    "STAR_BURN_ROW_SWEEPS={sweeps}: must be >= 2"
                )
                .into());
            }
            let cell_tol = num("STAR_BURN_ROW_CELL_TOL")?
                .unwrap_or(spyres_next_star::response::BURN_ROW_GAP_TOL);
            if !cell_tol.is_finite() || cell_tol < 0.0 {
                return Err(format!(
                    "STAR_BURN_ROW_CELL_TOL={cell_tol}: must be finite >= 0"
                )
                .into());
            }
            let l1_tol = num("STAR_BURN_ROW_L1_TOL")?
                .unwrap_or(spyres_next_star::response::BURN_ROW_L1_TOL);
            if !l1_tol.is_finite() || l1_tol < 0.0 {
                return Err(format!(
                    "STAR_BURN_ROW_L1_TOL={l1_tol}: must be finite >= 0"
                )
                .into());
            }
            cfg.corrector = CorrectorPass::Response(r);
            cfg.burn_row_compose = true;
            cfg.burn_row_coupled = true;
            cfg.burn_row_cell_tol = cell_tol;
            cfg.burn_row_l1_tol = l1_tol;
            cfg.burn_row_trace_model =
                env.num::<u64>("STAR_BURN_ROW_TRACE_MODEL")?;
            cfg.passes = sweeps;
        }
        Some("mesa" | "off") => {
            cfg.burn_row_compose = false;
            cfg.burn_row_coupled = false;
            cfg.corrector = CorrectorPass::HeldD;
            if env.raw("STAR_PASSES").is_none() {
                cfg.passes = 2;
            }
        }
        Some(other) => {
            return Err(format!(
                "STAR_BURN_ROW={other}: expected compose, default, mesa, or off"
            )
            .into());
        }
    }
    Ok(())
}

fn apply_burn_row_slopes_env(
    env: &Env,
    cfg: &mut StarConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(w) = env.word("STAR_BURN_ROW_SLOPES", &["cell", "coupled"])? {
        cfg.burn_row_coupled = w == "coupled";
        if cfg.burn_row_coupled && !cfg.burn_row_compose {
            return Err("STAR_BURN_ROW_SLOPES=coupled needs \
                 STAR_BURN_ROW=compose"
                .into());
        }
    }
    Ok(())
}

fn apply_dynamical_dt_env(
    env: &Env,
    cfg: &mut StarConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let factor = env.f64("STAR_DYNAMICAL_DT")?;
    let gamma = env.f64("STAR_DYNAMICAL_DT_GAMMA")?;
    match (factor, gamma) {
        (None, None) => {}
        (Some(0.0), None) => {
            cfg.dynamical_cap = None;
        }
        (Some(f), g) if f > 0.0 && f.is_finite() => {
            if !cfg.mesa_limits {
                return Err("STAR_DYNAMICAL_DT needs the MESA step \
                            limits (STAR_MESA_LIMITS=1)"
                    .into());
            }
            cfg.dynamical_cap =
                Some(spyres_next_star::mesa_limits::DynamicalCap {
                    factor: f,
                    gamma_threshold: g.unwrap_or(1e-3),
                });
        }
        _ => {
            return Err("STAR_DYNAMICAL_DT: a finite number >= 0 (0 turns \
                        the cap off), and STAR_DYNAMICAL_DT_GAMMA only \
                        together with a value > 0"
                .into());
        }
    }
    Ok(())
}

fn apply_default_candidate_env_pairs(
    pairs: &[(&str, &str)],
    cfg: &mut StarConfig,
) -> Result<(), String> {
    let filtered: Vec<(String, String)> = pairs
        .iter()
        .filter(|(k, _)| DEFAULT_CANDIDATE_STAR_ENV.contains(k))
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    if filtered.is_empty() {
        return Ok(());
    }
    let env = Env::from_owned_pairs(filtered)?;
    if env.raw("STAR_BURN_ROW").is_some() {
        apply_burn_row_env(&env, cfg, false).map_err(|e| e.to_string())?;
    }
    if env.raw("STAR_BURN_ROW_SLOPES").is_some() {
        apply_burn_row_slopes_env(&env, cfg).map_err(|e| e.to_string())?;
    }
    if env.raw("STAR_DYNAMICAL_DT").is_some() {
        apply_dynamical_dt_env(&env, cfg).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Reads only [`DEFAULT_CANDIDATE_STAR_ENV`] (`STAR_BURN_ROW`,
/// `STAR_BURN_ROW_SLOPES`, `STAR_DYNAMICAL_DT`) from the process environment
/// using the exact validation logic of `apply_env`. Leaves `cfg` untouched
/// when none of those three variables are set.
///
/// # Errors
/// Returns a string describing any invalid value or unmet prerequisite.
pub fn apply_default_candidate_env(cfg: &mut StarConfig) -> Result<(), String> {
    let mut pairs = Vec::new();
    for &key in DEFAULT_CANDIDATE_STAR_ENV {
        if let Some(val) = std::env::var_os(key) {
            let val = val
                .into_string()
                .map_err(|_| format!("{key}: value is not UTF-8"))?;
            pairs.push((key, val));
        }
    }
    if pairs.is_empty() {
        return Ok(());
    }
    let borrowed: Vec<(&str, &str)> =
        pairs.iter().map(|(k, v)| (*k, v.as_str())).collect();
    apply_default_candidate_env_pairs(&borrowed, cfg)
}

/// Formats the active values of the three default-candidate switches for
/// inclusion in `run.txt`.
#[must_use]
pub fn format_default_candidate_settings(cfg: &StarConfig) -> String {
    format!(
        "star_defaults_switches: burn_row_compose={} burn_row_coupled={} dynamical_cap={:?}",
        cfg.burn_row_compose, cfg.burn_row_coupled, cfg.dynamical_cap
    )
}

fn reject_unread_star_env_in<I, S>(
    vars: I,
    allowed: &[&str],
) -> Result<(), String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut unread: Vec<String> = vars
        .into_iter()
        .map(|k| k.as_ref().to_owned())
        .filter(|k| k.starts_with("STAR_") && !allowed.contains(&k.as_str()))
        .collect();
    if unread.is_empty() {
        return Ok(());
    }
    unread.sort();
    unread.dedup();
    Err(format!(
        "unread STAR_* environment variable(s) for this runner: {} (allowed: {})",
        unread.join(", "),
        allowed.join(", ")
    ))
}

/// Refuses any `STAR_*` variable present in the process environment that is
/// not listed in `allowed`, naming every unread variable.
///
/// # Errors
/// Returns an error listing the unread `STAR_*` variable names.
pub fn reject_unread_star_env(allowed: &[&str]) -> Result<(), String> {
    let keys: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .collect();
    reject_unread_star_env_in(keys, allowed)
}

/// Multi-star caller overrides for [`run_with_multi_star`].
#[derive(Debug, Clone)]
pub struct MultiStarOverride {
    /// Inlist header path for this star (replaces `STAR_INLISTS`).
    pub inlist: std::path::PathBuf,
    /// Output directory for this star.
    pub out_dir: std::path::PathBuf,
    /// Evolution mode (`"own-dt"`, etc.).
    pub mode: String,
    /// Hard step ceiling per star.
    pub max_steps: u64,
    /// Age (`yr`) at which the star stops with `forced_stop`
    /// (`multi_stars_extras.inc`).
    pub stopping_age_yr: f64,
    /// Notice lines written verbatim to `run.txt` preamble.
    pub notices: Vec<String>,
}

/// Summary returned by [`run_with_multi_star`].
#[derive(Debug, Clone)]
pub struct MultiStarRunOutcome {
    /// Final stellar age (`yr`).
    pub end_age_yr: f64,
    /// Number of accepted steps.
    pub steps: u64,
    /// Termination code (`"forced_stop"` when stopped by `stopping_age_yr`).
    pub stop: String,
}

/// # Errors
/// As [`run`], and when `hooks_for` fails.
pub fn run_with(
    hooks_for: Option<&HooksFor>,
) -> Result<(), Box<dyn std::error::Error>> {
    let _ = run_inner(hooks_for, None)?;
    Ok(())
}

/// Runs one star under `&multi_stars_job` with explicit inlist, output
/// directory, `stopping_age_yr`, and preamble notices (without mutating
/// process environment variables).
///
/// # Errors
/// As [`run_with`].
pub fn run_with_multi_star(
    multi: &MultiStarOverride,
    hooks_for: Option<&HooksFor>,
) -> Result<MultiStarRunOutcome, Box<dyn std::error::Error>> {
    run_inner(hooks_for, Some(multi))?
        .ok_or_else(|| "multi_star run returned no outcome".into())
}

/// Whether the heat handed to the structure in a step is its two-step sum
/// `due` (erg) to `1e-10`. Equal sums are, also zero where nothing burns.
fn two_step_closed(handed: f64, due: f64) -> bool {
    handed == due || ((handed - due) / due).abs() <= 1e-10
}

fn run_inner(
    hooks_for: Option<&HooksFor>,
    multi: Option<&MultiStarOverride>,
) -> Result<Option<MultiStarRunOutcome>, Box<dyn std::error::Error>> {
    let mut hooks: Option<Box<dyn StarHooks>> = None;
    let t_main = std::time::Instant::now();
    // Every `STAR_*` variable is checked before anything else: an unknown
    // name, or later a value that cannot be read, stops the run.
    if multi.is_some() {
        reject_unread_star_env(UNIFIED_STAR_ENV)?;
    }
    let env = Env::new()?;
    let (a, dir_buf, out_buf, mode_buf, arg_max_steps, inlists) = if let Some(
        m,
    ) = multi
    {
        (
            Vec::new(),
            std::path::PathBuf::from("-"),
            m.out_dir.clone(),
            m.mode.clone(),
            m.max_steps,
            Some(m.inlist.to_string_lossy().into_owned()),
        )
    } else {
        let a: Vec<String> = std::env::args().collect();
        if a.len() < 5 {
            return Err("usage: star_run <snapshot dir> <out dir> <mode> <max steps> [xc_stop] [net] [zbase] [alpha]".into());
        }
        let max_steps: u64 = a[4].parse()?;
        (
            a[..].to_vec(),
            std::path::PathBuf::from(&a[1]),
            std::path::PathBuf::from(&a[2]),
            a[3].clone(),
            max_steps,
            env.raw("STAR_INLISTS"),
        )
    };
    let dir = dir_buf.as_path();
    let out = out_buf.as_path();
    let run_txt_path = out.join("run.txt");
    let relax_stop_flag = install_stop_handler();
    let mut relax_log: Vec<String> = Vec::new();
    let mode = mode_buf.as_str();
    // `STAR_INLISTS=<header inlist>` (`#2225`, L-v030-case-physics): the
    // run takes its physics, step rule and stop conditions from the case,
    // with MESA's defaults from the test-inputs bundle (or `MESA_DIR`).
    // Everything the engine does not do stops the run unless named in
    // `STAR_ALLOW_MISSING=<name,...>`: full control names (no patterns),
    // or a `STAR_*` variable that overrides case physics.
    let allow: Vec<String> = env
        .raw("STAR_ALLOW_MISSING")
        .map(|v| {
            v.split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let case_label = inlists.as_deref().map_or_else(
        || {
            env.raw("STAR_CASE_NAME")
                .unwrap_or_else(|| "unknown".to_owned())
        },
        |h| {
            crate::intake::start::case_name(
                Path::new(h),
                env.raw("STAR_CASE_NAME").as_deref(),
            )
        },
    );
    let mut case = match &inlists {
        None => {
            if !allow.is_empty() {
                return Err(
                    "STAR_ALLOW_MISSING acts only with STAR_INLISTS".into()
                );
            }
            if env.vars.contains_key("STAR_TDC") {
                return Err("STAR_TDC acts only with STAR_INLISTS".into());
            }
            None
        }
        Some(header) => {
            if a.len() > 5 {
                return Err("with STAR_INLISTS, xc_stop, net, zbase and alpha come from the case: give only <snapshot dir> <out dir> <mode> <max steps>".into());
            }
            let controls: Vec<String> = allow
                .iter()
                .filter(|n| !n.starts_with("STAR_"))
                .cloned()
                .collect();
            // The case's MLT_option = 'TDC', asked for or MESA's default,
            // runs the time-dependent convection kernel (`#2225`, P4);
            // `STAR_TDC=0` refuses it, as before the kernel was the
            // default.
            let tdc = env.flag("STAR_TDC", true)?;
            let mut read = crate::intake::CaseConfig::read_with(
                Path::new(header),
                &spyres_utils::resolve_mesa_test_inputs_dir(),
                tdc,
            )?;
            if let Some(f) = hooks_for {
                // The case as the start check names it: `STAR_CASE_NAME`
                // for copied case files, else the header's directory.
                let name = crate::intake::start::case_name(
                    Path::new(header),
                    env.raw("STAR_CASE_NAME").as_deref(),
                );
                hooks = f(&name, &read.report)?;
                if let Some(h) = &hooks {
                    let overrides = h.control_overrides();
                    let torque = crate::intake::decl_handles_other_torque(
                        h.declaration(),
                    );
                    let inactive = h.inactive_extras_calls();
                    if !overrides.is_empty() || torque || !inactive.is_empty() {
                        read = crate::intake::CaseConfig::read_with_hooks_and_overrides(
                            Path::new(header),
                            &spyres_utils::resolve_mesa_test_inputs_dir(),
                            tdc,
                            torque,
                            inactive,
                            &overrides,
                        )?;
                    }
                    read.apply_declaration(h.declaration())?;
                    if h.other_overshooting_scheme().is_some() {
                        read.accept_other_overshoot(
                            Path::new(header),
                            &spyres_utils::resolve_mesa_test_inputs_dir(),
                        )?;
                    }
                }
            }
            let live_dangerously = env.flag("STAR_LIVE_DANGEROUSLY", false)?;
            let declared_extra =
                hooks.as_deref().map_or(&[][..], StarHooks::extra_namelists);
            let extra_notes = match Path::new(header).parent() {
                Some(case_dir) => scan_extra_namelists(
                    case_dir,
                    declared_extra,
                    multi.is_some(),
                )?,
                None => Vec::new(),
            };
            let _ = extra_notes;
            let mut accept_ids = std::collections::BTreeSet::new();
            let mut allow_controls = Vec::new();
            for item in &controls {
                if item.to_ascii_uppercase().starts_with("CFG_") {
                    accept_ids.insert(item.to_ascii_uppercase());
                } else {
                    allow_controls.push(item.clone());
                }
            }
            let policy = crate::intake::levels::Policy {
                accept_ids,
                live_dangerously,
            };
            let judged = read.judge_with_policy(&allow_controls, &policy)?;
            crate::intake::levels::emit_intake_warnings_stderr(
                &policy,
                &judged.report.warnings,
            );
            Some(judged)
        }
    };
    if let Some(c) = &case {
        let inlist_dir = inlists.as_deref().and_then(|h| Path::new(h).parent());
        if let Some(rsp) =
            crate::intake::start::parse_rsp_start(&c.report, inlist_dir)?
        {
            emit_unreceipted_warnings_stderr(&c.report);
            return run_rsp(
                &rsp,
                c,
                hooks,
                inlist_dir,
                out,
                arg_max_steps,
                t_main,
            )
            .map(|()| None);
        }
    }
    // `STAR_START=capture|mod|zams|prems|initial_model`. Unset, a case
    // starts as its own files ask, in MESA's order
    // ([`crate::intake::start::default_start`]); the frozen engine's
    // capture only when asked for, or with `STAR_START_LATE` (`#2205`).
    let explicit_start = env.word(
        "STAR_START",
        &["capture", "mod", "zams", "prems", "initial_model"],
    )?;
    let start_late = env.flag("STAR_START_LATE", false)?;
    let (chosen_start, start_why) = match (explicit_start.as_deref(), &case) {
        (Some(s), _) => (s, format!("STAR_START={s}")),
        (None, Some(_)) if start_late => (
            "capture",
            "STAR_START_LATE: the frozen engine's capture".to_owned(),
        ),
        (None, Some(c)) => {
            let (s, why) = crate::intake::start::default_start(&c.report)?;
            (s, format!("the case's own start: {why}"))
        }
        (None, None) => ("capture", "no case".to_owned()),
    };
    if chosen_start == "mod" && case.is_none() {
        return Err("STAR_START=mod requires STAR_INLISTS".into());
    }
    if chosen_start == "zams" && case.is_none() {
        return Err("STAR_START=zams requires STAR_INLISTS".into());
    }
    if chosen_start == "prems" && case.is_none() {
        return Err("STAR_START=prems requires STAR_INLISTS".into());
    }
    if chosen_start == "initial_model" && case.is_none() {
        return Err("STAR_START=initial_model requires STAR_INLISTS".into());
    }
    if chosen_start == "mod" && start_late {
        return Err("STAR_START_LATE cannot be used with STAR_START=mod".into());
    }
    if chosen_start == "zams" && start_late {
        return Err(
            "STAR_START_LATE cannot be used with STAR_START=zams".into()
        );
    }
    if chosen_start == "prems" && start_late {
        return Err(
            "STAR_START_LATE cannot be used with STAR_START=prems".into()
        );
    }
    if chosen_start == "initial_model" && start_late {
        return Err(
            "STAR_START_LATE cannot be used with STAR_START=initial_model"
                .into(),
        );
    }
    let mesa_dir = spyres_utils::resolve_mesa_test_inputs_dir();
    let start_source = match (&case, &inlists) {
        (Some(c), Some(_)) if chosen_start == "mod" => {
            let built = hooks.as_ref().is_some_and(|h| h.builds_start_model());
            let spec = crate::intake::start::validate_saved_mod_start(
                &c.report,
                c.start_model.as_ref(),
                built,
            )?;
            let note = if built {
                format!(
                    "model built by the case's extras ({})",
                    spec.path.display()
                )
            } else {
                format!("saved model {}", spec.path.display())
            };
            Some(crate::intake::start::StartSource::SavedMod { spec, note })
        }
        (Some(c), Some(header)) if chosen_start == "zams" => {
            let req = c.zams_start()?;
            let spec = crate::intake::start::validate_zams_start(
                Path::new(header),
                &c.report,
                req.as_ref(),
                &mesa_dir,
            )?;
            let note = format!(
                "default ZAMS model {} (M={}, Z={}, Y={})",
                spec.path.display(),
                spec.spec.initial_mass,
                spec.spec.initial_z,
                spec.spec.initial_y
            );
            Some(crate::intake::start::StartSource::Zams { spec, note })
        }
        (Some(c), Some(_)) if chosen_start == "prems" => {
            let req = c
                .pre_ms_start()?
                .ok_or("STAR_START=prems requires create_pre_main_sequence_model = .true.")?;
            let note = format!(
                "pre-main-sequence model (M={}, Z={}, Y={}, relax_steps={}, rad_core={})",
                req.spec.initial_mass,
                req.spec.initial_z,
                req.spec.initial_y,
                req.spec.pre_ms_relax_num_steps,
                req.spec.pre_ms_relax_to_start_radiative_core
            );
            Some(crate::intake::start::StartSource::PreMs {
                req: Box::new(req),
                note,
            })
        }
        (Some(c), Some(_)) if chosen_start == "initial_model" => {
            let req = c.initial_model_start()?.ok_or(
                "STAR_START=initial_model requires create_initial_model = \
                 .true.",
            )?;
            let note = format!(
                "initial model (M={} g, R={} cm, Z={}, relax_steps={})",
                req.spec.mass_g,
                req.spec.radius_cm,
                req.spec.initial_z,
                req.spec.relax_num_steps
            );
            Some(crate::intake::start::StartSource::InitialModel {
                req: Box::new(req),
                note,
            })
        }
        (Some(c), Some(header)) => {
            let note = crate::intake::start::check_capture(
                Path::new(header),
                env.raw("STAR_CASE_NAME").as_deref(),
                start_late,
                dir,
                &c.report,
            )?;
            Some(crate::intake::start::StartSource::Capture {
                dir: dir.to_path_buf(),
                first_model: 1,
                note,
            })
        }
        _ => {
            for k in ["STAR_CASE_NAME", "STAR_START_LATE"] {
                if env.vars.contains_key(k) {
                    return Err(
                        format!("{k} acts only with STAR_INLISTS").into()
                    );
                }
            }
            None
        }
    };
    let start_note = start_source.as_ref().map(|s| match s {
        crate::intake::start::StartSource::Capture { note, .. }
        | crate::intake::start::StartSource::SavedMod { note, .. }
        | crate::intake::start::StartSource::Zams { note, .. }
        | crate::intake::start::StartSource::PreMs { note, .. }
        | crate::intake::start::StartSource::InitialModel { note, .. } => {
            note.clone()
        }
    });
    let native_start = is_first_model_of_run(start_source.as_ref());
    let native_start_label = match &start_source {
        Some(crate::intake::start::StartSource::Zams { .. }) => {
            "STAR_START=zams"
        }
        Some(crate::intake::start::StartSource::PreMs { .. }) => {
            "STAR_START=prems"
        }
        Some(crate::intake::start::StartSource::InitialModel { .. }) => {
            "STAR_START=initial_model"
        }
        _ => "STAR_START=mod",
    };
    // In a case run, a `STAR_*` variable that overrides the case's physics
    // stops the run unless allowed by name.
    if case.is_some() {
        for k in CASE_OVERRIDES {
            if env.vars.contains_key(*k) && !allow.iter().any(|n| n == k) {
                return Err(format!(
                    "{k} overrides the case's physics: name it in STAR_ALLOW_MISSING to run anyway"
                )
                .into());
            }
        }
        for n in allow.iter().filter(|n| n.starts_with("STAR_")) {
            if !CASE_OVERRIDES.contains(&n.as_str())
                || !env.vars.contains_key(n)
            {
                return Err(format!(
                    "STAR_ALLOW_MISSING names {n}, which is not a case override set in this run"
                )
                .into());
            }
        }
    }
    let (mut cfg, xc_stop) = match &case {
        // The case's central limits are in its stop table.
        Some(c) => {
            let mut cfg = c.config.clone();
            let exps = c.receipt_expectations();
            if !exps.is_empty() {
                let has_req_term = exps.iter().any(|e| {
                    e.group == "star_job"
                        && e.name == "required_termination_code_string"
                });
                let rc = spyres_next_star::receipts::ReceiptHandle::new(exps);
                if has_req_term {
                    rc.wait(
                        "required_termination_code_string",
                        "after_evolve",
                        "run_with",
                        "crates/spyres-next-lab/src/star_run.rs:4126",
                    );
                }
                cfg.receipts = Some(rc);
            }
            (cfg, -1.0)
        }
        None => {
            let xc_stop: f64 = a.get(5).map_or(Ok(0.5), |s| s.parse())?;
            let net = a.get(6).map_or("basic.net", String::as_str);
            let zbase: f64 = a.get(7).map_or(Ok(0.02), |s| s.parse())?;
            let alpha: f64 = a.get(8).map_or(Ok(1.89), |s| s.parse())?;
            (StarConfig::new(net, zbase, alpha), xc_stop)
        }
    };
    // MESA's limits as the intake set them, for the first step of a loaded
    // model: the overrides below do not change it.
    let intake_limits = cfg.mesa_controls.clone();
    // `control[-lte][:target]`: own error control with the change measure
    // or the local-error estimate, and an optional time tolerance.
    let (kind, target) = mode
        .split_once(':')
        .map_or((mode, None), |(k, t)| (k, Some(t)));
    if case.is_some() && (target.is_some() || kind.contains("-lte")) {
        return Err(format!(
            "mode {mode}: a case run takes its step rule from the case (control or frozen-dt[/N])"
        )
        .into());
    }
    if let Some(t) = target {
        cfg.varcontrol_target = t.parse()?;
    }
    // `+noedge`: diagnostic, cells within 2 of the core edge left out of
    // the estimates.
    let kind = if let Some(k) = kind.strip_suffix("+noedge") {
        spyres_next_star::diag::set_edge_exclusion(2);
        k
    } else {
        kind
    };
    cfg.time_lte = kind.ends_with("-lte");
    // With local-error estimates the burn target is an error in mass
    // fraction (relative above X = 1, the centre floor 0.01), like the time
    // target; the change limit 0.02 is not an error.
    cfg.burn_lte = cfg.time_lte;
    if cfg.burn_lte {
        cfg.burn_target = cfg.varcontrol_target;
    }
    // `frozen-dt/N`: every frozen step split into N equal steps.
    let (kind, split) = match kind.split_once('/') {
        None => (kind, 1usize),
        Some((k, n)) => (
            k,
            n.parse().ok().filter(|n| *n >= 1).ok_or_else(|| {
                format!("mode {mode}: /{n} is not a count >= 1")
            })?,
        ),
    };
    let frozen_dt = match kind.trim_end_matches("-lte") {
        "frozen-dt" => true,
        "control" => false,
        _ => return Err(format!("unknown mode {mode}").into()),
    };
    // Canonical engine defaults shared across all four runners (`case_run`,
    // `binary_run`, `astero_run`, `multi_stars_run`).
    let runner_kind = if multi.is_some() {
        StarRunnerKind::MultiStar
    } else {
        StarRunnerKind::Case
    };
    let (core_edge_use, core_edge_note) =
        apply_run_start_config(case.as_mut(), &env, &mut cfg)?;
    let user_shortcut_warnings =
        case.as_ref().map(|c| user_set_shortcuts(&c.report));
    if let Some(warnings) = &user_shortcut_warnings {
        for w in warnings {
            eprintln!("{w}");
        }
    }
    if let Some(c) = &case {
        emit_unreceipted_warnings_stderr(&c.report);
    }
    if let (Some(c), Some(note)) = (case.as_ref(), core_edge_note.as_ref()) {
        let user_pred = c.report.lines.iter().any(|l| {
            l.group == "controls"
                && l.name.starts_with("predictive_mix(")
                && l.source != "default"
        });
        if user_pred {
            eprintln!("WARNING [CFG_SHORTCUT_USER_SET] {note}");
        }
    }
    let num = |k: &str| env.f64(k);
    let on = |k: &str| env.flag(k, false);
    // The start is loaded, built and relaxed after the `STAR_*` overrides,
    // so the relaxes run under the same controls as the run (`#2225`).
    // The capture's first model (`# first_model:` in its step dump; 1 when
    // absent): the run starts from its snapshot and the frozen schedule
    // from its step. When starting natively from a `.mod` or default ZAMS
    // catalog, we load the model here so `first_model` and `dts` need no
    // capture directory.
    // A relaxation of the loaded model ran: MESA's
    // `doing_first_model_of_run` (`init.f90:921`) was cleared by the first
    // relax step (`evolve.f90:2366`), so the run's own first step remeshes
    // (`evolve.f90:1883`).
    let mut relaxed_start = false;
    // MESA keeps the last relax step's `mixing_type` for the run's first
    // remesh (`evolve.f90:1883`, `mesh_plan.f90`): the relaxes and the run
    // share one face table for MESA's planner and merge decision.
    if cfg.mesa_faces.is_none() {
        cfg.mesa_faces = Some(spyres_next_star::remesh::MesaFaces::default());
    }
    // Pre-evolve relaxes build their config on demand from the current `cfg`
    // (after `cfg.set_network(&mod_net)` and any other mutations) with the
    // case's `other_cgrav` attached, keeping `cfg.cgrav` untouched so
    // `evolve_hooked` installs `hooks.cgrav()` itself without tripping the
    // double-source check (`run.rs:5476`).
    let hook_cgrav = hooks
        .as_deref()
        .and_then(StarHooks::cgrav)
        .filter(|_| cfg.cgrav.is_none())
        .map(spyres_next_star::cgrav::Cgrav::new);
    let with_hook_cgrav = |base: &StarConfig| -> StarConfig {
        let mut c = base.clone();
        if let Some(cg) = &hook_cgrav {
            c.cgrav = Some(cg.clone());
        }
        c
    };
    let loaded_mod = match &start_source {
        Some(crate::intake::start::StartSource::SavedMod { spec, .. }) => {
            // The model the case's `extras_controls` builds in place of the
            // file (MESA writes it to the file, then loads it).
            let built = match hooks.as_deref_mut() {
                Some(h) => h.start_model(&cfg, &spec.overrides)?,
                None => None,
            };
            let mod_net = match &built {
                Some(lm) => lm.header.net_name.clone(),
                None => {
                    spyres_next_star::init_mod::read_mod_net_name(&spec.path)?
                }
            };
            let mut loaded = if let Some(lm) = built {
                if spec.overrides.net_change {
                    return Err("a start model built by the case's extras \
                                with a change of network is not done"
                        .into());
                }
                cfg.set_network(&mod_net);
                let sp = Species::of_net_in_dir(
                    &cfg.net_name,
                    cfg.special_rates.dir.as_deref(),
                )
                .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
                // MESA's `star_write_model` of the built model, under the
                // name the star job then loads.
                let name = spec
                    .path
                    .file_name()
                    .ok_or("the saved model's path has no file name")?;
                let mut meta = spyres_next_star::write_mod::ModMeta::new(
                    &mod_net,
                    lm.header.initial_z,
                );
                meta.teff = lm.header.teff;
                std::fs::create_dir_all(out)?;
                spyres_next_star::write_mod::write_mod_file(
                    &out.join(name),
                    &lm.state,
                    &sp,
                    &meta,
                )?;
                lm
            } else if !spec.overrides.net_change {
                cfg.set_network(&mod_net);
                let sp = Species::of_net_in_dir(
                    &cfg.net_name,
                    cfg.special_rates.dir.as_deref(),
                )
                .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
                spyres_next_star::init_mod::load_mod_file(
                    &spec.path,
                    &sp,
                    &spec.overrides,
                )?
            } else if mod_net != cfg.net_name {
                let target_sp = Species::of_net_in_dir(
                    &cfg.net_name,
                    cfg.special_rates.dir.as_deref(),
                )
                .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
                let old_sp = Species::of_net_in_dir(
                    &mod_net,
                    cfg.special_rates.dir.as_deref(),
                )
                .map_err(|e| format!("network {mod_net}: {e}"))?;
                let no_change_ov = spyres_next_star::init_mod::StartOverrides {
                    net_change: false,
                    ..spec.overrides
                };
                let mut lm = spyres_next_star::init_mod::load_mod_file(
                    &spec.path,
                    &old_sp,
                    &no_change_ov,
                )?;
                let mut old_cfg = cfg.clone();
                old_cfg.set_network(&mod_net);
                let old_micro = spyres_next_star::run::Micro::new(&old_cfg)?;
                let (derived, _) = old_micro.evaluate(&lm.state)?;
                let mlt_d = spyres_next_star::init_mod::net_change_mlt_d(
                    &lm.state,
                    &derived,
                    old_cfg.conv,
                );
                spyres_next_star::init_mod::apply_net_change(
                    &mut lm,
                    &old_sp,
                    &target_sp,
                    &cfg.net_name,
                    &spec.overrides,
                    &mlt_d,
                )?;
                lm
            } else {
                let sp = Species::of_net_in_dir(
                    &cfg.net_name,
                    cfg.special_rates.dir.as_deref(),
                )
                .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
                spyres_next_star::init_mod::load_mod_file(
                    &spec.path,
                    &sp,
                    &spec.overrides,
                )?
            };
            // Record `years_for_initial_dt` for EVERY SavedMod path —
            // including built starts from `hooks.start_model()` — before any
            // relax `post_dt` rescaling can change `loaded.state.dt`.
            if let Some(entropy) =
                spec.overrides.remove_initial_center_by_entropy
            {
                let sp = Species::of_net_in_dir(
                    &cfg.net_name,
                    cfg.special_rates.dir.as_deref(),
                )
                .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
                let adjust_l = spec
                    .overrides
                    .remove_center_adjust_l_center
                    .unwrap_or(true);
                let zero_v = spec
                    .overrides
                    .remove_center_set_zero_v_center
                    .unwrap_or(false);
                spyres_next_star::init_mod::remove_initial_center_by_entropy(
                    &mut loaded,
                    &sp,
                    entropy,
                    adjust_l,
                    zero_v,
                    cfg.eos_config(),
                )?;
            }
            if cfg.set_v_center.is_none() && loaded.header.v_center != 0.0 {
                cfg.set_v_center = Some(loaded.header.v_center);
            }
            spyres_next_star::init_mod::apply_start_overrides_with_receipts(
                &mut loaded,
                &spec.overrides,
                cfg.receipts.as_ref(),
            );
            if let Some(c) = &case {
                let sp = Species::of_net_in_dir(
                    &cfg.net_name,
                    cfg.special_rates.dir.as_deref(),
                )
                .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
                apply_replace_initial_element(&c.report, &mut loaded, &sp)?;
            }
            if let Some(rc) = &cfg.receipts {
                use spyres_next_star::receipts::ReceiptValue;
                let at = "crates/spyres-next-lab/src/star_run.rs:1995";
                rc.take(
                    "load_saved_model",
                    ReceiptValue::Bool(true),
                    "star_run",
                    at,
                );
                rc.take(
                    "load_model_filename",
                    ReceiptValue::Present,
                    "star_run",
                    at,
                );
            }
            let has_prof_relax = spec.profile_relaxes.composition.is_some()
                || spec.profile_relaxes.angular_momentum.is_some()
                || spec.profile_relaxes.entropy.is_some();
            if has_prof_relax {
                init_start_rotation_if_needed(&cfg, &mut loaded.state)?;
            }
            if let Some(rc_spec) = &spec.profile_relaxes.composition {
                relaxed_start |= run_relax_composition(
                    &with_hook_cgrav(&cfg),
                    rc_spec,
                    &mut loaded,
                    !relaxed_start,
                    &run_txt_path,
                    &relax_stop_flag,
                    &mut relax_log,
                )?;
            }
            if let Some(rx) = &spec.relax_to_xaccrete {
                use spyres_next_star::relax::RelaxOp as _;
                let sp = Species::of_net_in_dir(
                    &cfg.net_name,
                    cfg.special_rates.dir.as_deref(),
                )
                .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
                let xa = rx.accretion.xa(&sp).map_err(|e| e.to_string())?;
                let mut op = spyres_next_star::relax_ops::RelaxToXaccrete::new(
                    rx.num_steps,
                    xa,
                )?;
                // The loaded model is the first model of the run: the
                // relax's first step does not remesh (`evolve.f90:1883`).
                let mut rcfg =
                    crate::intake::start::relax_config(&with_hook_cgrav(&cfg));
                rcfg.first_model_of_run = !relaxed_start;
                let (ro, _) = spyres_next_star::relax::relax_live::<Exact>(
                    &rcfg,
                    loaded.state,
                    &mut op,
                    Some(&run_txt_path),
                    Some(&relax_stop_flag),
                )?;
                relax_log.extend(ro.progress_lines);
                relaxed_start |= ro.steps > 0;
                eprintln!(
                    "relax {}: {} steps, wall {:.2} s ({}); second attempts {} ({} converged)",
                    op.name(),
                    ro.steps,
                    ro.wall_s,
                    ro.stop,
                    ro.second_attempts.0,
                    ro.second_attempts.1
                );
                loaded.state = ro.final_state;
                loaded.dt_next = Some(loaded.state.dt);
            }
            if let Some(rj) = &spec.profile_relaxes.angular_momentum {
                relaxed_start |= run_relax_angular_momentum(
                    &with_hook_cgrav(&cfg),
                    rj,
                    &mut loaded,
                    !relaxed_start,
                    &run_txt_path,
                    &relax_stop_flag,
                    &mut relax_log,
                )?;
            }
            if let Some(re) = &spec.profile_relaxes.entropy {
                relaxed_start |= run_relax_entropy(
                    &with_hook_cgrav(&cfg),
                    re,
                    &mut loaded,
                    !relaxed_start,
                    &run_txt_path,
                    &relax_stop_flag,
                    &mut relax_log,
                )?;
            }
            if let Some(rz) = &spec.relax_z {
                use spyres_next_star::relax::RelaxOp as _;
                let mut op = spyres_next_star::relax_ops::RelaxZ::new(
                    rz.new_z, rz.dlnz, rz.minq, rz.maxq,
                );
                let mut rcfg =
                    crate::intake::start::relax_config(&with_hook_cgrav(&cfg));
                rcfg.first_model_of_run = !relaxed_start;
                let (ro, _) = spyres_next_star::relax::relax_live::<Exact>(
                    &rcfg,
                    loaded.state,
                    &mut op,
                    Some(&run_txt_path),
                    Some(&relax_stop_flag),
                )?;
                relax_log.extend(ro.progress_lines);
                relaxed_start |= ro.steps > 0;
                eprintln!(
                    "relax {}: {} steps, wall {:.2} s ({}); second attempts {} ({} converged)",
                    op.name(),
                    ro.steps,
                    ro.wall_s,
                    ro.stop,
                    ro.second_attempts.0,
                    ro.second_attempts.1
                );
                loaded.state = ro.final_state;
                loaded.dt_next = Some(loaded.state.dt);
            }
            if let Some(ry) = &spec.relax_y {
                use spyres_next_star::relax::RelaxOp as _;
                let mut op = spyres_next_star::relax_ops::RelaxY::new(
                    ry.new_y, ry.dy, ry.minq, ry.maxq,
                );
                let mut rcfg =
                    crate::intake::start::relax_config(&with_hook_cgrav(&cfg));
                rcfg.first_model_of_run = !relaxed_start;
                let (ro, _) = spyres_next_star::relax::relax_live::<Exact>(
                    &rcfg,
                    loaded.state,
                    &mut op,
                    Some(&run_txt_path),
                    Some(&relax_stop_flag),
                )?;
                relax_log.extend(ro.progress_lines);
                relaxed_start |= ro.steps > 0;
                eprintln!(
                    "relax {}: {} steps, wall {:.2} s ({}); second attempts {} ({} converged)",
                    op.name(),
                    ro.steps,
                    ro.wall_s,
                    ro.stop,
                    ro.second_attempts.0,
                    ro.second_attempts.1
                );
                loaded.state = ro.final_state;
                loaded.dt_next = Some(loaded.state.dt);
            }
            if let Some(rm) = &spec.relax_mass {
                use spyres_next_star::relax::RelaxOp as _;
                let target_msun = match rm.new_mass {
                    Some(m) => m,
                    None => {
                        let sp = Species::of_net_in_dir(
                            &cfg.net_name,
                            cfg.special_rates.dir.as_deref(),
                        )
                        .map_err(|e| {
                            format!("network {}: {e}", cfg.net_name)
                        })?;
                        spyres_next_star::relax_ops::RelaxMass::target_for_remove_h_env(
                            &loaded.state,
                            &sp,
                            rm.remove_h_env_extra.unwrap_or(5e-3),
                            cfg.report,
                        )?
                    }
                };
                let start_msun = (loaded.state.inner.m
                    + loaded.state.dm.iter().sum::<f64>())
                    / spyres_next_star::consts::M_SUN;
                crate::intake::start::check_relax_mass_accretion(
                    rm,
                    start_msun,
                    target_msun,
                )?;
                let mut op = spyres_next_star::relax_ops::RelaxMass::new(
                    target_msun,
                    rm.lg_max_abs_mdot,
                );
                op.rho_from_volume = rm.rho_from_volume;
                // The loaded model is the first model of the run: the
                // relax's first step does not remesh (`evolve.f90:1883`).
                let mut rcfg =
                    crate::intake::start::relax_config(&with_hook_cgrav(&cfg));
                rcfg.first_model_of_run = !relaxed_start;
                let (ro, _) = spyres_next_star::relax::relax_live::<Exact>(
                    &rcfg,
                    loaded.state,
                    &mut op,
                    Some(&run_txt_path),
                    Some(&relax_stop_flag),
                )?;
                relax_log.extend(ro.progress_lines);
                relaxed_start |= ro.steps > 0;
                eprintln!(
                    "relax {}: {} steps, wall {:.2} s ({}); second attempts {} ({} converged)",
                    op.name(),
                    ro.steps,
                    ro.wall_s,
                    ro.stop,
                    ro.second_attempts.0,
                    ro.second_attempts.1
                );
                loaded.state = ro.final_state;
                loaded.dt_next = Some(loaded.state.dt);
            }
            if let Some(ms) = &spec.relax_mass_scale {
                use spyres_next_star::relax::RelaxOp as _;
                let mut op = spyres_next_star::relax_ops::RelaxMassScale::new(
                    ms.new_mass,
                    ms.dlgm_per_step,
                    ms.change_mass_years_for_dt,
                );
                op.rho_from_volume = ms.rho_from_volume;
                // A start already at `new_mass` relaxes nothing
                // (`relax.f90:2219-2224`, [`RelaxOp::skip`]).
                let mut rcfg =
                    crate::intake::start::relax_config(&with_hook_cgrav(&cfg));
                rcfg.first_model_of_run = !relaxed_start;
                let (ro, _) = spyres_next_star::relax::relax_live::<Exact>(
                    &rcfg,
                    loaded.state,
                    &mut op,
                    Some(&run_txt_path),
                    Some(&relax_stop_flag),
                )?;
                relax_log.extend(ro.progress_lines);
                relaxed_start |= ro.steps > 0;
                eprintln!(
                    "relax {}: {} steps, wall {:.2} s ({}); second attempts {} ({} converged)",
                    op.name(),
                    ro.steps,
                    ro.wall_s,
                    ro.stop,
                    ro.second_attempts.0,
                    ro.second_attempts.1
                );
                loaded.state = ro.final_state;
                loaded.dt_next = Some(loaded.state.dt);
            }
            relaxed_start |= relax_surface(
                &with_hook_cgrav(&cfg),
                &spec.relax_surface,
                &mut loaded,
                !relaxed_start,
                &run_txt_path,
                &relax_stop_flag,
                &mut relax_log,
            )?;
            Some(loaded)
        }
        Some(crate::intake::start::StartSource::Zams { spec, .. }) => {
            let sp = Species::of_net_in_dir(
                &cfg.net_name,
                cfg.special_rates.dir.as_deref(),
            )
            .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
            let mut lm = spyres_next_star::init_zams::load_zams_file(
                &spec.path, &sp, &spec.spec,
            )?;
            spyres_next_star::init_mod::apply_start_overrides_with_receipts(
                &mut lm,
                &spec.spec.overrides,
                cfg.receipts.as_ref(),
            );
            let mut zams_relaxed = false;
            let has_prof_relax = spec.profile_relaxes.composition.is_some()
                || spec.profile_relaxes.angular_momentum.is_some()
                || spec.profile_relaxes.entropy.is_some();
            if has_prof_relax {
                init_start_rotation_if_needed(&cfg, &mut lm.state)?;
            }
            if let Some(rc_spec) = &spec.profile_relaxes.composition {
                zams_relaxed |= run_relax_composition(
                    &with_hook_cgrav(&cfg),
                    rc_spec,
                    &mut lm,
                    !zams_relaxed,
                    &run_txt_path,
                    &relax_stop_flag,
                    &mut relax_log,
                )?;
            }
            if let Some(rj) = &spec.profile_relaxes.angular_momentum {
                zams_relaxed |= run_relax_angular_momentum(
                    &with_hook_cgrav(&cfg),
                    rj,
                    &mut lm,
                    !zams_relaxed,
                    &run_txt_path,
                    &relax_stop_flag,
                    &mut relax_log,
                )?;
            }
            if let Some(re) = &spec.profile_relaxes.entropy {
                let _ = run_relax_entropy(
                    &with_hook_cgrav(&cfg),
                    re,
                    &mut lm,
                    !zams_relaxed,
                    &run_txt_path,
                    &relax_stop_flag,
                    &mut relax_log,
                )?;
            }
            if let Some(c) = &case {
                apply_replace_initial_element(&c.report, &mut lm, &sp)?;
            }
            Some(lm)
        }
        Some(crate::intake::start::StartSource::Capture { .. })
        | Some(crate::intake::start::StartSource::PreMs { .. })
        | Some(crate::intake::start::StartSource::InitialModel { .. })
        | None => None,
    };
    if let Some(lm) = &loaded_mod {
        spyres_next_star::run::guard_inner_boundary(
            &lm.state.inner,
            lm.header.v_center,
        )?;
    }
    let loaded_prems = match &start_source {
        Some(crate::intake::start::StartSource::PreMs { req, .. }) => {
            Some(crate::intake::start::build_and_relax_pre_ms(
                &with_hook_cgrav(&cfg),
                req,
            )?)
        }
        Some(crate::intake::start::StartSource::InitialModel {
            req, ..
        }) => {
            if let Some(h) =
                hooks.as_deref_mut().filter(|h| h.builds_start_model())
            {
                let mut lm = h.start_model(&cfg, &req.spec.overrides)?.ok_or(
                    "use_other_build_initial_model hook returned None",
                )?;
                spyres_next_star::init_mod::apply_start_overrides_with_receipts(
                    &mut lm,
                    &req.spec.overrides,
                    cfg.receipts.as_ref(),
                );
                if let Some(rc) = &cfg.receipts {
                    rc.take(
                        "create_initial_model",
                        spyres_next_star::receipts::ReceiptValue::Bool(true),
                        "star_run",
                        "crates/spyres-next-lab/src/star_run.rs:2455",
                    );
                }
                Some(lm.state)
            } else {
                let (st, stats) =
                    crate::intake::start::build_and_relax_initial_model(
                        &with_hook_cgrav(&cfg),
                        req,
                    )?;
                eprintln!(
                    "create_initial_model: converged in {} shoots, {} FastEos \
                     evals, {} zones",
                    stats.shoots, stats.eos_evals, stats.built_zones
                );
                if let Some(rc) = &cfg.receipts {
                    rc.take(
                        "create_initial_model",
                        spyres_next_star::receipts::ReceiptValue::Bool(true),
                        "star_run",
                        "crates/spyres-next-lab/src/star_run.rs:2170",
                    );
                }
                Some(st)
            }
        }
        _ => None,
    };
    let first_model: u64 = if let Some(lm) = &loaded_mod {
        lm.state.model_number + 1
    } else if let Some(st) = &loaded_prems {
        st.model_number + 1
    } else {
        std::fs::read_to_string(dir.join("stepdump.txt"))
            .ok()
            .and_then(|t| {
                t.lines().find_map(|l| {
                    l.strip_prefix("# first_model:")
                        .and_then(|v| v.trim().parse().ok())
                })
            })
            .unwrap_or(1)
    };
    // MESA stops once the model number reaches `max_model_number`; a
    // non-negative `steps_to_take_before_terminate` sets it to the start
    // model's number plus the steps (`run_star_support.f90:2014-2019`).
    let model_limit = case.as_ref().and_then(|c| {
        c.stops
            .steps_to_take_before_terminate
            .map(|n| first_model.saturating_sub(1).saturating_add(n))
            .or(c.stops.max_model_number)
    });
    let model_limit_steps =
        model_limit.map(|m| max_steps_for_model_limit(first_model, m));
    let max_steps = match model_limit_steps {
        Some(ms) => arg_max_steps.min(ms),
        None => arg_max_steps,
    };
    let dts: Vec<f64> = if let Some(lm) = &loaded_mod {
        if mode.starts_with("frozen-dt") {
            if dir == Path::new("-") && env.raw("STAR_DT_HISTORY").is_none() {
                return Err(format!(
                    "{native_start_label} with mode frozen-dt requires STAR_DT_HISTORY (or a capture dir)"
                )
                .into());
            }
            frozen_dts(&env, dir, first_model)?
        } else if env.raw("STAR_DT_HISTORY").is_some() {
            frozen_dts(&env, dir, first_model)?
        } else {
            let dt =
                crate::intake::start::initial_dt_for_mod(lm, &intake_limits);
            vec![dt]
        }
    } else if let Some(st) = &loaded_prems {
        if mode.starts_with("frozen-dt") || env.raw("STAR_DT_HISTORY").is_some()
        {
            frozen_dts(&env, dir, first_model)?
        } else {
            vec![st.dt]
        }
    } else {
        frozen_dts(&env, dir, first_model)?
    };
    if frozen_dt {
        cfg.schedule = dts
            .iter()
            .flat_map(|d| std::iter::repeat_n(d / split as f64, split))
            .collect();
    }
    // The network's species: the capture must hold the same species in
    // the same order.
    let species =
        Species::of_net_in_dir(&cfg.net_name, cfg.special_rates.dir.as_deref())
            .map_err(|e| format!("network {}: {e}", cfg.net_name))?;
    // The species of the network the run is on: they change with the
    // network ([`spyres_next_star::extend_net`]).
    let species_now = std::cell::RefCell::new(species.clone());
    // Always record the last step's face values so the end profile
    // includes `mixing_type` without requiring `STAR_FACE_LOG=1`.
    let _ = on("STAR_FACE_LOG")?;
    let face_log: Option<spyres_next_star::mixing::FaceLog> =
        Some(spyres_next_star::mixing::FaceLog::default());
    cfg.face_log.clone_from(&face_log);
    let start_initial_z = loaded_mod.as_ref().map(|lm| lm.header.initial_z);
    let start_energy_err = loaded_mod
        .as_ref()
        .map_or(0.0, |lm| lm.cumulative_energy_error);
    let start_has_mlt_vc = loaded_mod
        .as_ref()
        .map(|lm| lm.has_mlt_vc)
        .or_else(|| loaded_prems.as_ref().map(|_| false));
    // A saved model or default ZAMS catalog starts a run: MESA does not remesh
    // before its first step (`star/private/evolve.f90:1883`); a captured state
    // is taken later in a run and is remeshed as any step.
    cfg.first_model_of_run =
        is_first_model_of_run(start_source.as_ref()) && !relaxed_start;
    if let Some(cut) = cfg.star_cut.as_mut() {
        if cut.zams_catalog_path.is_none() {
            cut.zams_catalog_path = Some(
                mesa_dir
                    .join("data")
                    .join("star_data")
                    .join("zams_models")
                    .join("zams_z2m2_y28.data"),
            );
        }
    }
    let mut start = match (loaded_mod, loaded_prems) {
        (Some(lm), _) => lm.state,
        (None, Some(st)) => st,
        (None, None) => load_start_for(dir, first_model, &species)?,
    };
    // MESA `set_rotation_flag(id, .false.)` (`set_flags.f90:748-804`,
    // `run_star_support.f90:2131-2134`): zeroes `omega`, `j_rot`, `D_omega`,
    // `am_nu_rot` and disables `w_div_wc_flag` and `j_rot_flag`.
    if let Some(c) = case.as_ref() {
        let (off, change, change_init) =
            crate::intake::rotation::report_turns_rotation_off(&c.report);
        if off {
            start.j_rot = None;
            cfg.rotation = None;
            cfg.rotation_run = None;
            if let Some(rc) = &cfg.receipts {
                use spyres_next_star::receipts::ReceiptValue;
                let at = "crates/spyres-next-lab/src/star_run.rs:2300";
                rc.take(
                    "new_rotation_flag",
                    ReceiptValue::Bool(false),
                    "star_run",
                    at,
                );
                if change {
                    rc.take(
                        "change_rotation_flag",
                        ReceiptValue::Bool(true),
                        "star_run",
                        at,
                    );
                }
                if change_init {
                    rc.take(
                        "change_initial_rotation_flag",
                        ReceiptValue::Bool(true),
                        "star_run",
                        at,
                    );
                }
            }
        }
    }
    // A start state with angular momentum is evolved only when the intake
    // turned rotation on from the start (`#2225`); otherwise it stops the
    // run, as the engine will not drop it (rotation plan S0).
    if start.j_rot.is_some() && cfg.rotation_run.is_none() {
        return Err(format!(
            "the start state of {} carries j_rot: the engine does not evolve rotation and will not drop it [{}; not allowable]",
            dir.display(),
            crate::intake::rotation::START_KEY
        )
        .into());
    }
    // Rotation evolved (`#2225`): the case turns it on and gives the start
    // its uniform rotation (`run_star_support.f90:2131-2165`).
    // `STAR_ST_FOLLOW=0` (`#2394`): the rotational coefficients of the
    // start of the try for the whole transport, as MESA, in place of the
    // default coefficients that follow omega within it (`st_follow`).
    if let Some(run) = cfg.rotation_run.as_mut() {
        run.st_follow = env.flag("STAR_ST_FOLLOW", run.st_follow)?;
    }
    if let Some(raw) = env.vars.get("STAR_SPECIES_D").map(String::as_str) {
        apply_species_d_env_pairs(&[("STAR_SPECIES_D", raw)], &mut cfg)?;
    }
    if let (Some(run), Some((rot, _))) = (&cfg.rotation_run, cfg.rotation) {
        let already_started = start.j_rot.is_some() && run.start.is_some();
        if !already_started {
            let omega_crit = if start.j_rot.is_none()
            && run.near_zams.is_none()
            && matches!(
                run.start,
                Some(
                    spyres_next_star::rotation_run::UniformOmega::OmegaDivOmegaCrit(
                        _
                    )
                )
            ) {
            let micro = spyres_next_star::run::Micro::new(&cfg)?;
            Some(spyres_next_star::rotation_run::eval_start_omega_crit(
                &cfg,
                &start,
                &species,
                &micro.kap,
                &rot.controls,
            )?)
        } else {
            None
        };
            run.start_rotation_with_omega_crit(
                &mut start,
                &rot.controls,
                omega_crit,
                cfg.receipts.as_ref(),
            )?;
            if let Some(rs) = run.relax_start {
                start = run_relax_uniform_omega(
                    &cfg,
                    rs.target,
                    rs.num_steps,
                    rs.max_yrs_dt,
                    start,
                )?;
                if let Some(rc) = &cfg.receipts {
                    use spyres_next_star::receipts::ReceiptValue;
                    let at = "crates/spyres-next-lab/src/star_run.rs:3250";
                    rc.take(
                        "relax_initial_omega_div_omega_crit",
                        ReceiptValue::Bool(true),
                        "star_run",
                        at,
                    );
                    if let spyres_next_star::relax_omega::OmegaTarget::OmegaDivOmegaCrit(w) = rs.target {
                        rc.take(
                            "new_omega_div_omega_crit",
                            ReceiptValue::Float(w),
                            "star_run",
                            at,
                        );
                    }
                }
            }
        }
    }
    // Time-dependent convection starts from the captured state's speeds
    // after MESA's first evaluation of the step, not from its
    // `mlt_vc_old`, which only a saved model holds (`#2225`). On
    // `STAR_START=mod`, `init_mod` already attached `MLT_VC` iff file_type
    // bit 5 was set; on `STAR_START=zams`, `init_zams` omits `MLT_VC`.
    if !native_start
        && matches!(cfg.conv.option, spyres_next_star::mlt::MltOption::Tdc(_))
    {
        let v = spyres_next_star::run::load_speeds(dir, first_model)?;
        spyres_next_star::conv_speed::store(&mut start, v);
    }
    // `STAR_VELOCITY=1` (lab, `#2225`): start with face velocities, all
    // zero, as MESA's `set_v_flag` inserts them (`set_flags.f90:116`),
    // when the start has none; `STAR_VELOCITY=0`: start without them,
    // whatever the start and the case ask for. Velocities need
    // `STAR_ENERGY_FORM=total` or a case in the total-energy form.
    if env.vars.contains_key("STAR_VELOCITY") {
        if on("STAR_VELOCITY")? {
            if start.vel.is_none() {
                start.vel = Some(vec![0.0; start.n_zones()]);
            }
        } else {
            start.vel = None;
            cfg.v_flag = None;
        }
    }
    // `STAR_REFINE=N` (lab): split every starting cell into N cells.
    if let Some(n) = env.num::<usize>("STAR_REFINE")? {
        start = spyres_next_star::refine::refine(&start, n)?;
    }
    // `STAR_SHIFT=f` (lab, `#2222`): move every face whose mass from the
    // centre lies in (0.03, 0.3) Msun inward by `f` of the cell below it,
    // keeping the cell count, then remap the start state conservatively.
    if let Some(f) = num("STAR_SHIFT")? {
        let micro = spyres_next_star::run::Micro::new(&cfg)?;
        let mut mesh = spyres_next_star::remesh::StarMesh::new(
            spyres_next_star::wind_mesh::WindMesh::new(false),
            &micro.eos,
            std::sync::Arc::clone(&micro.net),
            true,
        );
        let nz = start.n_zones();
        let total: f64 = start.dm.iter().sum();
        // Faces from the surface: face k is the outer face of cell k.
        let mut q = vec![0.0; nz + 1];
        for k in 0..nz {
            q[k + 1] = q[k] + start.dm[k];
        }
        let msun = 1.988_409_870_698_051e33;
        let mut moved = vec![false; nz + 1];
        for k in 1..nz {
            let m_centre = (total - q[k]) / msun;
            if m_centre > 0.03 && m_centre < 0.3 && f != 0.0 {
                q[k] += f * start.dm[k];
                moved[k] = true;
            }
        }
        // Cells with neither face moved keep their mass bit for bit.
        let new_dm: Vec<f64> = (0..nz)
            .map(|k| {
                if moved[k] || moved[k + 1] {
                    q[k + 1] - q[k]
                } else {
                    start.dm[k]
                }
            })
            .collect();
        eprintln!(
            "shift: {} faces moved by {f} of the cell below",
            moved.iter().filter(|m| **m).count()
        );
        start = mesh.remap_to_masses(&start, &new_dm)?;
    }
    start.dt = cfg.schedule.first().copied().unwrap_or(dts[0]);
    std::fs::create_dir_all(out.join("LOGS"))?;
    // `STAR_PROFILE_INTERVAL=N`: a profile of the start, of every model
    // whose number is a multiple of N and of the last model; when unset,
    // only the end profile is written (`profiles/profile_<end>.tsv`).
    let profile_interval = env.num::<u64>("STAR_PROFILE_INTERVAL")?;
    if profile_interval == Some(0) {
        return Err("STAR_PROFILE_INTERVAL: must be at least 1".into());
    }
    let save_mod_every = parse_save_mod_every(
        env.vars.get("STAR_SAVE_MOD_EVERY").map(String::as_str),
    )?;
    std::fs::create_dir_all(out.join("profiles"))?;
    // The diagnostics column of steps.tsv reads the lab records.
    spyres_next_star::diag::enable(true);
    spyres_next_star::diag::set_he4_index(
        species.names().iter().position(|n| n == "he4"),
    );
    let mut steps_tsv = String::from(
        "model\tdt_s\twall_s\ttries\titerations\tresiduals\tjacobians\tprovider_zones\tburn_substeps\tlimiting\tratio",
    );
    for (i, name) in spyres_next_micro::timers::NAMES.iter().enumerate() {
        let unit = if spyres_next_micro::timers::is_count(i) {
            "n"
        } else {
            "ms"
        };
        let _ = write!(steps_tsv, "\t{name}_{unit}");
    }
    steps_tsv.push_str("\trow_ms\trow_guarded\trow_sampled\trow_sample_eps\trow_sample_micro\tstep_energy_err\tremap_dE_int\tremap_dE_grav\tremap_dm\tremap_dX\tnuc_struct_erg\tnuc_comp_erg\tpost_ms\trow_glc_calls\ttile_n\ttile_cpu_ms\ttile_wall_ms\teval_backoffs\tJ_rel_err\tdiagnostics\n");
    let mut steps_flushed_len = 0_usize;
    let mut steps_file = std::fs::File::create(out.join("steps.tsv"))
        .ok()
        .map(std::io::BufWriter::new);
    let mut live_energy_tsv = String::new();
    let mut live_energy_flushed_len = 0_usize;
    let mut live_energy_file = if cfg.energy_check {
        if cfg.row_micro != spyres_next_star::rowmicro::RowMicro::Fresh {
            let _ = writeln!(
                live_energy_tsv,
                "# error_signed and error_abs are not computed (NaN) under row microphysics {:?}; only Fresh computes them. NaN there is not a failure.",
                cfg.row_micro
            );
        }
        live_energy_tsv.push_str("model\tconservative_signed\tconservative_abs\terror_signed\terror_abs\tunmeasured\tremap_signed\tremap_abs\tnuc_struct_erg\tnuc_ledger_erg\tledger_gap_rel\tledger_gap_abs_rel\tnuc_neu_erg\n");
        std::fs::File::create(out.join("energy.tsv"))
            .ok()
            .map(std::io::BufWriter::new)
    } else {
        None
    };
    let mut live_energy_acc = (
        0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0_usize, 0.0_f64, 0.0_f64,
    );
    let mut live_ledger_acc = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut live_steps_seen = 0_u64;
    let write_profile = |s: &spyres_next_engine::state::State,
                         force: bool,
                         brunt_n2_comp: Option<&[f64]>,
                         eps_nuc: Option<&[f64]>|
     -> std::io::Result<()> {
        if !force && profile_interval.is_none() {
            return Ok(());
        }
        let faces = face_log
            .as_ref()
            .and_then(|f| f.0.lock().ok().map(|v| v.clone()))
            .filter(|v| v.len() == s.n_zones());
        let t = format_profile_tsv(
            s,
            &species_now.borrow(),
            brunt_n2_comp,
            eps_nuc,
            face_log.is_some(),
            faces.as_deref(),
        );
        std::fs::write(
            out.join(format!("profiles/profile_{}.tsv", s.model_number)),
            t,
        )
    };
    write_profile(&start, false, None, None)?;
    // The run record: arguments, the resolved settings and the `STAR_*`
    // environment as given, written to `run.txt` and (without blanks or
    // quotes, one header column each) into the history header.
    let mut record: Vec<(String, String)> = vec![
        ("recipe".into(), "first-star-v0".into()),
        ("mode".into(), mode.to_owned()),
        ("capture".into(), dir.display().to_string()),
        ("first_model".into(), first_model.to_string()),
        ("start_model_number".into(), start.model_number.to_string()),
        ("start_age".into(), format!("{:?}", start.age)),
        (
            "capture_window".into(),
            match &start_source {
                Some(crate::intake::start::StartSource::SavedMod {
                    ..
                }) => "saved_mod".to_owned(),
                Some(crate::intake::start::StartSource::Zams { .. }) => {
                    "zams".to_owned()
                }
                Some(crate::intake::start::StartSource::PreMs { .. }) => {
                    "prems".to_owned()
                }
                Some(crate::intake::start::StartSource::InitialModel {
                    ..
                }) => "initial_model".to_owned(),
                Some(crate::intake::start::StartSource::Capture { .. })
                | None => std::fs::read_to_string(dir.join("manifest.toml"))
                    .map_or_else(
                        |_| "no manifest".to_owned(),
                        |m| crate::intake::start::capture_window(&m),
                    ),
            },
        ),
        ("max_steps".into(), max_steps.to_string()),
        ("xc_stop".into(), format!("{xc_stop:?}")),
        (
            "inlists_read".into(),
            inlists.clone().unwrap_or_else(|| "none".into()),
        ),
        (
            "allowed_missing".into(),
            if allow.is_empty() {
                "none".into()
            } else {
                allow.join(",")
            },
        ),
    ];
    match &start_source {
        Some(crate::intake::start::StartSource::SavedMod { spec, .. }) => {
            record.push(("start_source".into(), "saved_mod".into()));
            record.push(("start_path".into(), spec.path.display().to_string()));
            record.push((
                "start_has_mlt_vc".into(),
                start_has_mlt_vc.unwrap_or(false).to_string(),
            ));
        }
        Some(crate::intake::start::StartSource::Zams { spec, .. }) => {
            record.push(("start_source".into(), "zams".into()));
            record.push(("start_path".into(), spec.path.display().to_string()));
            record.push((
                "start_has_mlt_vc".into(),
                start_has_mlt_vc.unwrap_or(false).to_string(),
            ));
        }
        Some(crate::intake::start::StartSource::PreMs { .. }) => {
            record.push(("start_source".into(), "prems".into()));
            record.push((
                "start_has_mlt_vc".into(),
                start_has_mlt_vc.unwrap_or(false).to_string(),
            ));
        }
        Some(crate::intake::start::StartSource::InitialModel { .. }) => {
            record.push(("start_source".into(), "initial_model".into()));
            record.push((
                "start_has_mlt_vc".into(),
                start_has_mlt_vc.unwrap_or(false).to_string(),
            ));
        }
        Some(crate::intake::start::StartSource::Capture { .. }) | None => {}
    }
    record.extend(cfg.settings().into_iter().map(|(k, v)| (k.to_owned(), v)));
    let header: Vec<(String, String)> = record
        .iter()
        .map(|(k, v)| {
            let v: String = v
                .chars()
                .filter(|c| !c.is_whitespace())
                .map(|c| if c == '"' { '\'' } else { c })
                .collect();
            (k.clone(), v)
        })
        .collect();
    let mut preamble = String::new();
    if let Some(n) = save_mod_every {
        let _ = writeln!(preamble, "save_mod_every: {n}");
    }
    if let Some(c) = &case {
        preamble.push_str(&c.report.summary());
        let _ = writeln!(
            preamble,
            "case start chosen: {chosen_start}, by {start_why}"
        );
        if let Some(n) = &start_note {
            let _ = writeln!(preamble, "case start: {n}");
        }
        for l in c.report.lines.iter().filter(|l| l.name == "mlt_option") {
            let _ = writeln!(
                preamble,
                "case convection: MLT_option = {} ({}): {}",
                l.value,
                l.source,
                l.class.note()
            );
        }
        let star_allowed: Vec<&str> = allow
            .iter()
            .filter(|n| n.starts_with("STAR_"))
            .map(String::as_str)
            .collect();
        if !star_allowed.is_empty() {
            let _ = writeln!(
                preamble,
                "case physics overridden by STAR_ variables (allowed): {}",
                star_allowed.join(", ")
            );
        }
        if kind.starts_with("frozen-dt") {
            let _ = writeln!(
                preamble,
                "case step rule not followed: diagnostic mode {mode} (the capture's steps, not MESA's limits)"
            );
        }
        std::fs::create_dir_all(out)?;
        let mut intake_txt = c.report.full();
        if let Some(case_dir) =
            inlists.as_deref().and_then(|h| Path::new(h).parent())
        {
            let declared_extra =
                hooks.as_deref().map_or(&[][..], StarHooks::extra_namelists);
            for note in
                scan_extra_namelists(case_dir, declared_extra, multi.is_some())?
            {
                intake_txt.push_str(&note);
                intake_txt.push('\n');
            }
        }
        std::fs::write(out.join("intake.txt"), intake_txt)?;
    }
    let _ = writeln!(
        preamble,
        "defaults: unified (runner = {})",
        runner_kind.label()
    );
    if let Some(n) = &core_edge_use {
        let _ = writeln!(preamble, "{n}");
    }
    if let Some(n) = &core_edge_note {
        let _ = writeln!(preamble, "{n}");
    }
    for n in cfg.mesa_controls.default_departures_note() {
        let _ = writeln!(preamble, "{n}");
    }
    preamble.push_str("settings:\n");
    for (k, v) in &record {
        let _ = writeln!(preamble, "  {k} = {v}");
    }
    let _ = writeln!(preamble, "environment:");
    if env.vars.is_empty() {
        let _ = writeln!(preamble, "  (no STAR_ variable set)");
    }
    for (k, v) in &env.vars {
        let _ = writeln!(preamble, "  {k}={v}");
    }
    // `STAR_PRELOAD=1` (lab): the full HELM table (454 MB) is read here, so
    // its one-off load stays out of the steps' wall times. Off by default:
    // a run that never needs the table should not pay for it.
    if env.flag("STAR_PRELOAD", false)? {
        let t0 = std::time::Instant::now();
        spyres_next_eos::FastEos::ht()?;
        let _ = writeln!(
            preamble,
            "HELM table preloaded before the first step in {:.3} s \
             (not in the wall time below)",
            t0.elapsed().as_secs_f64()
        );
    }
    // Structure, composition solve at the end rates, fuel spent (erg).
    let mut nuc_sums = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut two_step = (0.0_f64, 0.0_f64, 0_u64);
    let mut burn_gap_worst: (f64, f64, u64) = (0.0, 0.0, 0);
    let mut crossed_radiative: Vec<(u64, String)> = Vec::new();
    let mut pending_outside: Vec<(usize, f64)> = Vec::new();
    // Heat ledger (`#2226`): the rest-mass energy the composition change of
    // each accepted step releases, `sum_k dm_k sum_i X_ik Q_i / (A_i m_u)`
    // with `Q_i` the nuclide's binding (from its mass excess), minus the
    // burn's nuclear neutrino energy, against the nuclear energy the
    // structure counted; per accepted step `(model, structure, ledger)` in
    // erg, summed into `energy.tsv`.
    let cat = spyres_chem::NuclideCatalog::builtin_ref();
    let q_of = |sp: &Species| -> Result<Vec<f64>, String> {
        sp.names()
            .iter()
            .zip(sp.a())
            .map(|(n, a)| {
                let id = cat.get_nuclide_index(n).ok_or_else(|| {
                    format!("species {n} not in the catalogue")
                })?;
                let q = cat.get_q(id).map_err(|e| e.to_string())?;
                Ok(q / a * spyres_next_star::consts::AVO * 1.602_176_634e-6)
            })
            .collect()
    };
    let q_per_a = std::cell::RefCell::new(q_of(&species)?);
    let cell_binding_q = |s: &spyres_next_engine::state::State| -> Vec<f64> {
        let q_per_a = q_per_a.borrow();
        (0..s.n_zones())
            .map(|k| {
                q_per_a
                    .iter()
                    .enumerate()
                    .map(|(i, q)| s.x.get(i, k) * q)
                    .sum::<f64>()
            })
            .collect()
    };
    let binding_from = |dm: &[f64], q: &[f64]| -> f64 {
        dm.iter().zip(q).map(|(m, qk)| m * qk).sum()
    };
    let mut prev_dm = start.dm.clone();
    let mut prev_q = cell_binding_q(&start);
    let mut prev_binding = binding_from(&prev_dm, &prev_q);
    let mut heat_ledger: Vec<(u64, f64, f64, f64)> = Vec::new();
    let mut omitted_post_cut_notes: Vec<String> = Vec::new();
    let mut post_sum = 0.0_f64;
    // With face velocities (`#2225`): per step the kinetic energy and the
    // energy check, in `kinetic.tsv`, and the face velocities of every
    // accepted state, in `faces/<model>.tsv`.
    let kinetic = |s: &spyres_next_engine::state::State| {
        s.vel
            .as_deref()
            .map(|v| spyres_next_star::velocity::kinetic_energy(&s.dm, v))
    };
    let mut prev_ke = kinetic(&start);
    let mut kinetic_tsv = String::from(
        "model\tdt_s\tke_erg\td_ke_erg\tstep_err_erg\tconservative_err_erg\tledger_pred_erg\tledger_actual_erg\n",
    );
    if prev_ke.is_some() {
        std::fs::create_dir_all(out.join("faces"))?;
    }
    // The `initial_z` a saved model records: the one the loaded model was made
    // with (`read_model.f90:366`), else the case's own. It is not `Zbase`.
    let saved_initial_z = start_initial_z
        .or_else(|| case.as_ref().and_then(|c| c.initial_z()))
        .unwrap_or(cfg.zbase);
    let save_model = match &case {
        Some(c) => c.save_model_spec()?,
        None => None,
    };
    let save_mod_path = save_model.as_ref().map(|sm| {
        let p = std::path::Path::new(&sm.filename);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            out.join(p)
        }
    });
    let mut save_model_err: Option<String> = None;
    // MESA's `s% omega` (`j_rot / i_rot`) for the `.mod` writer of a
    // rotating star; `None` without `j_rot`, and a state with `j_rot` but
    // no rotation controls is refused by the writer.
    let rot_controls = cfg.rotation.as_ref().map(|(r, _)| r.controls);
    let mod_omega = |s: &spyres_next_engine::state::State| {
        rot_controls.and_then(|c| {
            spyres_next_star::rotation::state_omega::<Exact>(s, &c)
        })
    };
    let mut prev_nz_mod = start.n_zones();
    let mut prev_mass_mod: f64 = start.inner.m + start.dm.iter().sum::<f64>();
    let mut prev_nz_term = prev_nz_mod;
    let mut prev_mass_term = prev_mass_mod;
    // MESA's `cumulative_energy_error` (its default absolute sum of the
    // total-energy balance, `evolve.f90:1356-1361`), going on from the
    // loaded model's.
    // A cell: the step closure adds to it and a near-ZAMS rotation start
    // sets it between two runs.
    let cum_energy_err = std::cell::Cell::new(start_energy_err);
    // MESA's `extend_net` (`auto_extend_net`, `run_star_support.f90:
    // 579-582, 1804-1886`): the run changes its network as MESA's does; on
    // the first step on a new network the outputs take its species.
    cfg.extend_net = match &case {
        Some(c) => c.extend_net(saved_initial_z)?,
        None => None,
    };
    cfg.adjust_net = match (&case, inlists.as_deref()) {
        (Some(c), Some(hdr)) => {
            let case_dir = Path::new(hdr)
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            c.adjust_net(case_dir)?
        }
        _ => None,
    };
    // Apply the Accuracy dial once after all intake/env/rotation setup and
    // before cloning `first_cfg` for near-ZAMS rotation starts or borrowing
    // `cfg` inside closures.
    let accuracy_pairs: Vec<(&str, &str)> = ACCURACY_STAR_ENV
        .iter()
        .filter_map(|&k| env.vars.get(k).map(|v| (k, v.as_str())))
        .collect();
    let accuracy_report = apply_accuracy_env_pairs(&accuracy_pairs, &mut cfg)?;
    let net_now = std::cell::RefCell::new(cfg.net_name.clone());
    let mut net_err: Option<String> = None;
    let mut follow_net = |rec: &spyres_next_star::run::StepRecord| {
        if !rec.net_changed || net_err.is_some() {
            return;
        }
        let next = resolve_net_change(
            &cfg,
            &net_now.borrow(),
            rec.new_net_name.as_deref(),
            rec.new_net_dir.as_deref(),
        );
        let changed = next
            .ok_or_else(|| {
                format!(
                    "the network changed after {}, which has no successor",
                    net_now.borrow()
                )
            })
            .and_then(|(to, dir, label)| {
                let sp = Species::of_net_in_dir(&to, dir.as_deref())
                    .map_err(|e| format!("network {to}: {e}"))?;
                *q_per_a.borrow_mut() = q_of(&sp)?;
                eprintln!(
                    "new net = {to} ({} species) before model {} ({label})",
                    sp.n(),
                    rec.model
                );
                spyres_next_star::diag::set_he4_index(
                    sp.names().iter().position(|n| n == "he4"),
                );
                *species_now.borrow_mut() = sp;
                *net_now.borrow_mut() = to;
                Ok(())
            });
        if let Err(e) = changed {
            net_err = Some(e);
        }
    };
    // A near-ZAMS rotation start: the run goes without rotation up to the
    // step that reaches the limit, relaxes the rotation there and goes on
    // with it (`run_star_support.f90:752-757`, [`near_zams_rotation`]).
    let near_zams = cfg.rotation_run.as_ref().and_then(|r| r.near_zams);
    let first_cfg = near_zams.map(|nz| {
        let mut c = cfg.clone();
        c.rotation = None;
        c.rotation_run = None;
        c.near_zams_rotation = Some(nz.lnuc_div_l_zams_limit);
        c
    });
    let signal_stop = install_stop_handler();
    let run_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
        signal_stop.load(std::sync::atomic::Ordering::Relaxed),
    ));
    if let Some(w) = stop_handler_warning() {
        eprintln!("{w}");
        let _ = writeln!(preamble, "{w}");
    }
    if let Some(m) = multi {
        for line in &m.notices {
            let _ = writeln!(preamble, "{line}");
        }
    }
    let stopped_at_age = std::cell::Cell::new(false);
    let last_age_yr = std::cell::Cell::new(0.0_f64);
    let last_steps = std::cell::Cell::new(0_u64);
    let colors_writer: Option<crate::colors_out::ColorsWriter> = match &inlists
    {
        Some(h) => {
            let hp = Path::new(h);
            match crate::colors_out::parse_colors_namelist(hp)? {
                Some(cs) => {
                    let cw = crate::colors_out::ColorsWriter::load(
                        &cs,
                        hp.parent(),
                        &mesa_dir.display().to_string(),
                    )?;
                    eprintln!(
                        "colors: loaded {} columns ({})",
                        cw.column_names().len(),
                        cw.column_names().join(", ")
                    );
                    let _ = writeln!(
                        preamble,
                        "colors: loaded {} columns ({})",
                        cw.column_names().len(),
                        cw.column_names().join(", ")
                    );
                    Some(cw)
                }
                None => None,
            }
        }
        None => None,
    };
    let colors_start_vals: Option<Vec<f64>> = match &colors_writer {
        Some(cw) => Some(cw.eval_state(
            &start,
            &species_now.borrow(),
            start.model_number,
            false,
        )?),
        None => None,
    };
    let mut history_stream_raw = HistoryStream::new(
        out.join("LOGS/history.data"),
        header.clone(),
        std::time::Duration::from_secs(10),
    );
    if let Some(cw) = &colors_writer {
        history_stream_raw.set_extra_columns(cw.column_names().to_vec());
    }
    let history_stream = std::cell::RefCell::new(history_stream_raw);
    let colors_err = std::cell::RefCell::new(None::<String>);
    let mut on_start = |row: &spyres_next_star::run::HistoryRow| {
        let extra = colors_start_vals.as_deref().unwrap_or(&[]);
        if history_stream
            .borrow_mut()
            .write_row_with_extra(row, extra)
            .is_err()
        {
            run_stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let mut on_step =
        |row: &spyres_next_star::run::HistoryRow,
         rec: &spyres_next_star::run::StepRecord,
         st: &spyres_next_engine::state::State| {
            if signal_stop.load(std::sync::atomic::Ordering::Relaxed) {
                run_stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            let extra_buf = if let Some(cw) = &colors_writer {
                let write_csv = cw.make_csv
                    && profile_interval
                        .is_none_or(|n| st.model_number.is_multiple_of(n));
                match cw.eval_state(
                    st,
                    &species_now.borrow(),
                    st.model_number,
                    write_csv,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        *colors_err.borrow_mut() = Some(e);
                        run_stop
                            .store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                }
            } else {
                Vec::new()
            };
            if history_stream
                .borrow_mut()
                .write_row_with_extras(row, &extra_buf, &rec.extra_history)
                .is_err()
            {
                run_stop.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            last_age_yr.set(row.star_age);
            last_steps.set(last_steps.get() + 1);
            if multi.is_some_and(|m| row.star_age >= m.stopping_age_yr) {
                stopped_at_age.set(true);
                run_stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            follow_net(rec);
            let t_write = std::time::Instant::now();
            if let (Some(ke), Some(v)) = (kinetic(st), st.vel.as_deref()) {
                let (e, l) = (
                    rec.energy.unwrap_or((f64::NAN, f64::NAN, f64::NAN)),
                    rec.ledger
                        .map_or((f64::NAN, f64::NAN), |l| (l.pred, l.actual)),
                );
                let _ = writeln!(
                kinetic_tsv,
                "{}\t{:.6e}\t{:.15e}\t{:.15e}\t{:.15e}\t{:.15e}\t{:.15e}\t{:.15e}",
                st.model_number,
                rec.dt,
                ke,
                ke - prev_ke.unwrap_or(f64::NAN),
                rec.dt * e.0,
                rec.dt * e.1,
                l.0,
                l.1
            );
                prev_ke = Some(ke);
                // Faces from the surface: mass outside the face (g),
                // radius (cm), velocity (cm s^-1).
                let mut f = String::from("k\tm_ext_g\tr_cm\tv_cm_s\n");
                let mut ext = 0.0;
                for (k, vk) in v.iter().enumerate() {
                    let _ = writeln!(
                        f,
                        "{k}\t{ext:.17e}\t{:.17e}\t{vk:.17e}",
                        Exact::exp(st.ln_r[k])
                    );
                    ext += st.dm[k];
                }
                let _ = std::fs::write(
                    out.join(format!("faces/{}.tsv", st.model_number)),
                    f,
                );
            }
            if profile_interval
                .is_some_and(|n| st.model_number.is_multiple_of(n))
            {
                let _ = write_profile(st, false, None, None);
            }
            let w = &rec.work;
            let _ = writeln!(
                steps_tsv,
                "{}\t{:.6e}\t{:.4}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{:.4e}",
                rec.model,
                rec.dt,
                rec.wall_s,
                w.tries,
                w.iterations,
                w.residuals,
                w.jacobians,
                w.provider_zones,
                w.burn_substeps,
                rec.limiting.0,
                rec.limiting.1
            );
            steps_tsv.pop();
            for (i, v) in rec.timers.into_iter().enumerate() {
                if spyres_next_micro::timers::is_count(i) {
                    let _ = write!(steps_tsv, "\t{v}");
                } else {
                    let _ = write!(steps_tsv, "\t{:.3}", v as f64 * 1e-6);
                }
            }
            let sh = rec.row.1.unwrap_or_default();
            let _ = write!(
                steps_tsv,
                "\t{:.3}\t{}\t{}\t{:.3e}\t{:.3e}",
                rec.row.0 * 1e3,
                sh.guarded,
                sh.sampled,
                sh.sample_eps,
                sh.sample_micro
            );
            let rb = rec.remap.unwrap_or_default();
            let _ = write!(
                steps_tsv,
                "\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}",
                rec.energy.map_or(f64::NAN, |e| e.1 * rec.dt),
                rb.d_e_int,
                rb.d_e_grav,
                rb.d_mass,
                rb.d_species
            );
            // The energy the structure counted as nuclear over the step,
            // the accepted state's nuclear heating (with the split burn's
            // average in the cells burned alone) times dt, against the
            // energy of the composition change the burn made.
            let e_struct = rec.nuc_heating * rec.dt;
            let e_comp = cfg.safeguards.tally().burn_energy_last;
            // What the composition lost: not the end rates times dt in a
            // step of second-order burning (`#2226`).
            let e_fuel = cfg.safeguards.tally().burn_fuel_last;
            let q_now = cell_binding_q(st);
            let b_now = binding_from(&st.dm, &q_now);
            if rec.after_start_job {
                // Re-anchor cumulative energy books after an in-loop start
                // job (`do_relax_to_star_cut`) so the removed envelope is not
                // charged to nuclear burning.
                omitted_post_cut_notes.push(format_omitted_post_cut_step(
                    st.model_number,
                    e_struct,
                    b_now,
                ));
                prev_dm = st.dm.clone();
                prev_q = q_now;
                prev_binding = b_now;
                live_steps_seen += 1;
            } else {
                nuc_sums.0 += e_struct;
                nuc_sums.1 += e_comp;
                nuc_sums.2 += e_fuel;
                if cfg.bdf2_fuel_heat {
                    let t = cfg.safeguards.tally();
                    let (handed, due) = (t.burn_handed_last, t.burn_due_last);
                    two_step.0 += due;
                    two_step.1 += (handed - due).abs();
                    two_step.2 += u64::from(!two_step_closed(handed, due));
                }
                let gap = e_struct - e_comp;
                let gap_rel = if e_comp.abs() > 0.0 {
                    gap.abs() / e_comp.abs()
                } else if gap.abs() > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                };
                if gap_rel > burn_gap_worst.0
                    || (gap_rel == 0.0 && gap.abs() > burn_gap_worst.1.abs())
                {
                    burn_gap_worst = (gap_rel, gap, st.model_number);
                }
                let mass_now: f64 = st.dm.iter().sum();
                let accrete_q = cfg
                    .accretion
                    .as_ref()
                    .and_then(|acc| acc.xa(&species_now.borrow()).ok())
                    .map(|xa| {
                        let qp = q_per_a.borrow();
                        xa.iter()
                            .zip(qp.iter())
                            .map(|(x, qi)| x * qi)
                            .sum::<f64>()
                    })
                    .unwrap_or_else(|| prev_q.first().copied().unwrap_or(0.0));
                let dm_binding =
                    mass_change_binding(&prev_dm, &prev_q, mass_now, accrete_q);
                let e_neu = cfg.safeguards.tally().burn_fuel_neu_last;
                let e_ledger = b_now - prev_binding - dm_binding - e_neu;
                heat_ledger.push((st.model_number, e_struct, e_ledger, e_neu));
                live_steps_seen += 1;
                if cfg.energy_check {
                    if let Some(b) = rec.remap {
                        live_energy_acc.6 += b.d_e_int + b.d_e_grav;
                        live_energy_acc.7 += (b.d_e_int + b.d_e_grav).abs();
                    }
                    if let Some(e) = rec.energy {
                        if e.1.is_nan() {
                            live_energy_acc.5 += 1;
                        } else {
                            live_energy_acc.0 += rec.dt * e.1;
                            live_energy_acc.1 += rec.dt * e.1.abs();
                            live_energy_acc.2 += rec.dt * e.0;
                            live_energy_acc.3 += rec.dt * e.0.abs();
                            live_energy_acc.4 += rec.dt * e.2;
                        }
                    }
                    live_ledger_acc.0 += e_struct;
                    live_ledger_acc.1 += e_ledger;
                    live_ledger_acc.2 += (e_struct - e_ledger).abs();
                    live_ledger_acc.3 += e_neu;
                    if live_steps_seen.is_multiple_of(10) {
                        let (cs, ca, es, ea, er, un, rs, ra) = live_energy_acc;
                        let (ls, ll, la, ln) = live_ledger_acc;
                        let _ = writeln!(
                            live_energy_tsv,
                            "{}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{un}\t{:.3e}\t{:.3e}\t{ls:.6e}\t{ll:.6e}\t{:.3e}\t{:.3e}\t{ln:.6e}",
                            rec.model,
                            cs / er,
                            ca / er,
                            es / er,
                            ea / er,
                            rs / er,
                            ra / er,
                            ls / ll - 1.0,
                            la / ll
                        );
                    }
                }
                prev_dm = st.dm.clone();
                prev_q = q_now;
                prev_binding = b_now;
            }
            let _ = write!(steps_tsv, "\t{e_struct:.6e}\t{e_fuel:.6e}");
            // The row's work after engine.step (rec.post_s) and this
            // callback's writing up to here; what is left of it (one line
            // of text and the progress line) is negligible.
            let post = rec.post_s + t_write.elapsed().as_secs_f64();
            post_sum += post;
            let _ =
                write!(steps_tsv, "\t{:.3}\t{}", post * 1e3, rec.row_glc_calls);
            let _ = write!(
                steps_tsv,
                "\t{}\t{:.3}\t{:.3}\t{}",
                rec.tiles.count,
                rec.tiles.cpu_s * 1e3,
                rec.tiles.wall_s * 1e3,
                rec.eval_backoffs
            );
            // With rotation, the step's relative angular-momentum error
            // `(J_end - (J_start - J_lost)) / J_start`; nan without.
            let j_err = rec
                .angular_momentum
                .map_or(f64::NAN, |(j0, lost, j1)| (j1 - (j0 - lost)) / j0);
            let _ = write!(steps_tsv, "\t{j_err:.3e}");
            let core_g = row.mass_conv_core * spyres_next_star::consts::M_SUN;
            for (idx, m_kout_g) in pending_outside.drain(..) {
                let took_in = if core_g >= m_kout_g { "yes" } else { "no" };
                crossed_radiative[idx].1.push_str(&format!(
                    "; next_took_in={took_in} (next_m={} core_g={core_g:.6e} vs m_kout={m_kout_g:.6e})",
                    st.model_number
                ));
            }
            let d: Vec<String> = spyres_next_star::diag::take()
                .into_iter()
                .map(|(k, v)| {
                    if k == "edge_crossed_radiative" {
                        let idx = crossed_radiative.len();
                        if v.contains("(2) outside_stable=FAIL") {
                            if let Some(rest) = v.split("m_kout=").nth(1) {
                                if let Some(tok) =
                                    rest.split_whitespace().next()
                                {
                                    if let Ok(m_g) = tok.parse::<f64>() {
                                        pending_outside.push((idx, m_g));
                                    }
                                }
                            }
                        }
                        crossed_radiative.push((st.model_number, v.clone()));
                    }
                    format!("{k}: {v}")
                })
                .collect();
            let _ = write!(steps_tsv, "\t{}", d.join("; "));
            steps_tsv.push('\n');
            eprintln!(
            "model {:4} dt {:.3e} yr  log_L {:.6} log_Teff {:.6} Xc {:.6} its {} tries {} wall {:.2} s",
            row.model_number, rec.dt / spyres_next_star::consts::YEAR, row.log_l, row.log_teff,
            row.center_h1, w.iterations, w.tries, rec.wall_s
        );
            if let Some(why) =
                d.iter().find_map(|e| e.strip_prefix("rejected: "))
            {
                eprintln!("  rejected tries: {why}");
            }
            if let Some(tr) =
                d.iter().find_map(|e| e.strip_prefix("burn_row_trace: "))
            {
                eprintln!("  burn_row_trace: {tr}");
            }
            if let Some((_, conservative, _)) = rec.energy {
                cum_energy_err
                    .set(cum_energy_err.get() + (conservative * rec.dt).abs());
            }
            if let (Some(sm), Some(path)) =
                (save_model.as_ref(), save_mod_path.as_ref())
            {
                if sm.model_number == Some(st.model_number)
                    && save_model_err.is_none()
                {
                    let net_name = net_now.borrow().clone();
                    let mut meta = spyres_next_star::write_mod::ModMeta::new(
                        &net_name,
                        saved_initial_z,
                    );
                    meta.teff = Exact::exp10(row.log_teff);
                    meta.tau_factor = run_tau_factor(&cfg);
                    meta.v_center = cfg.set_v_center.unwrap_or(0.0);
                    meta.total_energy = rec.total_energy;
                    meta.cumulative_energy_error = cum_energy_err.get();
                    meta.num_retries =
                        i64::try_from(row.num_retries).unwrap_or(i64::MAX);
                    // Departure from MESA (#2386, `write_model.f90:73`): the
                    // previous-model block is written after every step,
                    // also when the mesh changed, where MESA writes it
                    // only with an unchanged zone count. A late model,
                    // remeshed every step, then restarts from the run's
                    // next step (4.2 s on the late 20 Msun model) instead
                    // of the mass-based first step (`init.f90:932`, about
                    // 200 yr). MESA's reader takes the block only for the
                    // first step (`read_model.f90:458-459`) and replaces
                    // the `previous n_shells` it reads by the zone count
                    // before any use (`evolve_support.f90:81`), so a file
                    // with a different count still loads in MESA.
                    meta.prev =
                        Some(spyres_next_star::write_mod::PrevModelFooter {
                            n_shells: prev_nz_mod,
                            mass_g: prev_mass_mod,
                            dt_s: rec.dt,
                            dt_next_s: st.dt,
                        });
                    let omega = mod_omega(st);
                    meta.omega = omega.as_deref();
                    if let Err(e) = spyres_next_star::write_mod::write_mod_file(
                        path,
                        st,
                        &species_now.borrow(),
                        &meta,
                    ) {
                        save_model_err = Some(e.to_string());
                    }
                }
            }
            if let Some(every) = save_mod_every {
                if st.model_number.is_multiple_of(every) {
                    let net_name = net_now.borrow().clone();
                    let mut meta = spyres_next_star::write_mod::ModMeta::new(
                        &net_name,
                        saved_initial_z,
                    );
                    meta.teff = Exact::exp10(row.log_teff);
                    meta.tau_factor = run_tau_factor(&cfg);
                    meta.v_center = cfg.set_v_center.unwrap_or(0.0);
                    meta.total_energy = rec.total_energy;
                    meta.cumulative_energy_error = cum_energy_err.get();
                    meta.num_retries =
                        i64::try_from(row.num_retries).unwrap_or(i64::MAX);
                    meta.prev =
                        Some(spyres_next_star::write_mod::PrevModelFooter {
                            n_shells: prev_nz_mod,
                            mass_g: prev_mass_mod,
                            dt_s: rec.dt,
                            dt_next_s: st.dt,
                        });
                    let omega = mod_omega(st);
                    meta.omega = omega.as_deref();
                    if let Err(e) = save_checkpoint_mod(
                        out,
                        st,
                        &species_now.borrow(),
                        &meta,
                    ) {
                        eprintln!(
                            "warning: failed to write checkpoint mod_{}: {e}",
                            st.model_number
                        );
                    }
                }
            }
            prev_nz_term = prev_nz_mod;
            prev_mass_term = prev_mass_mod;
            prev_nz_mod = st.n_zones();
            prev_mass_mod = st.inner.m + st.dm.iter().sum::<f64>();
            let sig_stop = run_stop.load(std::sync::atomic::Ordering::Relaxed);
            if live_steps_seen.is_multiple_of(10) || sig_stop {
                flush_live_append(
                    &mut steps_file,
                    &steps_tsv,
                    &mut steps_flushed_len,
                );
                if cfg.energy_check {
                    if sig_stop && !live_steps_seen.is_multiple_of(10) {
                        let (cs, ca, es, ea, er, un, rs, ra) = live_energy_acc;
                        let (ls, ll, la, ln) = live_ledger_acc;
                        let _ = writeln!(
                            live_energy_tsv,
                            "{}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{un}\t{:.3e}\t{:.3e}\t{ls:.6e}\t{ll:.6e}\t{:.3e}\t{:.3e}\t{ln:.6e}",
                            rec.model,
                            cs / er,
                            ca / er,
                            es / er,
                            ea / er,
                            rs / er,
                            ra / er,
                            ls / ll - 1.0,
                            la / ll
                        );
                    }
                    flush_live_append(
                        &mut live_energy_file,
                        &live_energy_tsv,
                        &mut live_energy_flushed_len,
                    );
                }
                let status = if sig_stop {
                    let net_name = net_now.borrow().clone();
                    let mut meta = spyres_next_star::write_mod::ModMeta::new(
                        &net_name,
                        saved_initial_z,
                    );
                    meta.teff = Exact::exp10(row.log_teff);
                    meta.tau_factor = run_tau_factor(&cfg);
                    meta.v_center = cfg.set_v_center.unwrap_or(0.0);
                    meta.total_energy = rec.total_energy;
                    meta.cumulative_energy_error = cum_energy_err.get();
                    meta.num_retries =
                        i64::try_from(row.num_retries).unwrap_or(i64::MAX);
                    meta.prev =
                        Some(spyres_next_star::write_mod::PrevModelFooter {
                            n_shells: prev_nz_term,
                            mass_g: prev_mass_term,
                            dt_s: rec.dt,
                            dt_next_s: st.dt,
                        });
                    let omega = mod_omega(st);
                    meta.omega = omega.as_deref();
                    if let Err(e) = spyres_next_star::write_mod::write_mod_file(
                        &out.join("final.mod"),
                        st,
                        &species_now.borrow(),
                        &meta,
                    ) {
                        eprintln!(
                            "warning: failed to write final.mod on signal: {e}"
                        );
                    }
                    "SIGTERM/SIGINT"
                } else {
                    "running"
                };
                let mut live_txt = preamble.clone();
                let _ = writeln!(
                    live_txt,
                    "\nlive status: {status}\nsteps: {live_steps_seen}\nmodel: {}\ndt_yr: {:.6e}\nage_yr: {:.6e}\nlog_L: {:.6}\nlog_Teff: {:.6}\ncenter_h1: {:.6}\nits: {}\ntries: {}\nwall_s: {:.2}",
                    row.model_number,
                    rec.dt / spyres_next_star::consts::YEAR,
                    st.age / spyres_next_star::consts::YEAR,
                    row.log_l,
                    row.log_teff,
                    row.center_h1,
                    w.iterations,
                    w.tries,
                    rec.wall_s
                );
                let _ = write_file_atomic(&out.join("run.txt"), &live_txt);
            }
        };
    let mut res = match evolve_hooked_stoppable::<Exact>(
        first_cfg.as_ref().unwrap_or(&cfg),
        start,
        xc_stop,
        max_steps,
        &mut on_start,
        &mut on_step,
        hooks.as_deref_mut().map(|h| h as &mut dyn StarHooks),
        Some(run_stop.as_ref()),
    ) {
        Ok(r) => r,
        Err(e) => {
            if matches!(e, spyres_next_star::StarError::Hook(_)) {
                let msg = e.to_string();
                let own = format_own_check_line(
                    &case_label,
                    spyres_next_star::run::StopKind::CaseHook,
                    None,
                    Some(&msg),
                );
                println!("{own}");
            }
            return Err(e.into());
        }
    };
    if let (Some(nz), spyres_next_star::run::StopKind::NearZamsRotation) =
        (near_zams, res.stop_kind)
    {
        if !run_stop.load(std::sync::atomic::Ordering::Relaxed) {
            eprintln!("{}", res.stop);
            // On the network the run is on now, not the one it began with.
            let mut rest_cfg = cfg.clone();
            if !res.net_changes.is_empty() {
                rest_cfg.set_network(&net_now.borrow());
            }
            let relaxed =
                near_zams_rotation(&rest_cfg, &nz, res.final_state.clone())?;
            // What crosses the join: `spyres_next_star::run::Continued`.
            let new_e_err = nz.cumulative_energy_error.ok_or(
                "a near-ZAMS rotation start needs \
                 set_cumulative_energy_error_each_relax (relax.f90:4153-4154)",
            )?;
            cum_energy_err.set(new_e_err);
            if let Some(rc) = &cfg.receipts {
                rc.take(
                    "new_cumulative_energy_error",
                    spyres_next_star::receipts::ReceiptValue::Float(new_e_err),
                    "star_run",
                    "crates/spyres-next-lab/src/star_run.rs:3003",
                );
            }
            rest_cfg.first_model_of_run = false;
            rest_cfg.continued = Some(spyres_next_star::run::Continued {
                run_retries: res.history.iter().map(|r| r.num_retries).sum(),
                cumulative_energy_error: new_e_err,
            });
            let left = max_steps.saturating_sub(res.steps.len() as u64);
            let next = evolve_hooked_stoppable::<Exact>(
                &rest_cfg,
                relaxed,
                xc_stop,
                left,
                |_| {},
                &mut on_step,
                hooks.as_deref_mut().map(|h| h as &mut dyn StarHooks),
                Some(run_stop.as_ref()),
            )?;
            res = res.append(next);
        }
    }
    drop(on_step);
    flush_live_append(&mut steps_file, &steps_tsv, &mut steps_flushed_len);
    drop(steps_file);
    if cfg.energy_check {
        flush_live_append(
            &mut live_energy_file,
            &live_energy_tsv,
            &mut live_energy_flushed_len,
        );
    }
    drop(live_energy_file);
    let _ = on_start;
    history_stream.borrow_mut().finish()?;
    if let Some(e) = colors_err.into_inner() {
        return Err(e.into());
    }
    if let Some(e) = net_err {
        return Err(e.into());
    }
    write_profile(
        &res.final_state,
        true,
        res.brunt_n2_comp.as_deref(),
        res.end_eps_nuc.as_deref(),
    )?;
    write_hook_output_files(out, &res.hook_output_files)?;
    // The case's history columns this run does not write, by name in
    // `intake.txt` and as a count in the log: a missing output does not
    // change the star, so it is no refusal (`#2225`).
    if let (Some(c), Some(header)) = (&case, &inlists) {
        let mut written =
            spyres_next_star::run::history_columns(res.history.first());
        let stream_extra_owned: Vec<String> =
            history_stream.borrow().all_extra_column_names();
        for col in &stream_extra_owned {
            written.push(col.as_str());
        }
        let missing = crate::intake::history_columns_not_written(
            &c.report,
            Path::new(header),
            &mesa_dir,
            &written,
        )?;
        let mut text = std::fs::read_to_string(out.join("intake.txt"))?;
        let _ = writeln!(
            text,
            "history columns the case lists and the run does not write ({}):",
            missing.len()
        );
        for m in &missing {
            let _ = writeln!(text, "  not written: history column {m}");
        }
        std::fs::write(out.join("intake.txt"), text)?;
        eprintln!(
            "history: {} of the case's history columns not written (named in intake.txt)",
            missing.len()
        );
    }
    std::fs::write(out.join("steps.tsv"), steps_tsv)?;
    if prev_ke.is_some() {
        std::fs::write(out.join("kinetic.tsv"), kinetic_tsv)?;
    }
    if let Some(err) = save_model_err {
        return Err(err.into());
    }
    if let (Some(sm), Some(path)) =
        (save_model.as_ref(), save_mod_path.as_ref())
    {
        if sm.when_terminate {
            let net_name = net_now.borrow().clone();
            let mut meta = spyres_next_star::write_mod::ModMeta::new(
                &net_name,
                saved_initial_z,
            );
            meta.tau_factor = run_tau_factor(&cfg);
            meta.v_center = cfg.set_v_center.unwrap_or(0.0);
            if let Some(row) = res.history.last() {
                meta.teff = Exact::exp10(row.log_teff);
                meta.num_retries =
                    i64::try_from(row.num_retries).unwrap_or(i64::MAX);
            }
            if let Some(rec) = res.steps.last() {
                meta.total_energy = rec.total_energy;
                meta.cumulative_energy_error = cum_energy_err.get();
                // Departure from MESA (#2386, `write_model.f90:73`), as for
                // `save_model_number`: the block also after a remesh.
                meta.prev =
                    Some(spyres_next_star::write_mod::PrevModelFooter {
                        n_shells: prev_nz_term,
                        mass_g: prev_mass_term,
                        dt_s: rec.dt,
                        dt_next_s: res.final_state.dt,
                    });
            }
            let omega = mod_omega(&res.final_state);
            meta.omega = omega.as_deref();
            spyres_next_star::write_mod::write_mod_file(
                path,
                &res.final_state,
                &species_now.borrow(),
                &meta,
            )
            .map_err(|e| e.to_string())?;
            if let Some(rc) = &cfg.receipts {
                use spyres_next_star::receipts::ReceiptValue;
                let at = "crates/spyres-next-lab/src/star_run.rs:3102";
                rc.take(
                    "save_model_when_terminate",
                    ReceiptValue::Bool(true),
                    "star_run",
                    at,
                );
                rc.take(
                    "save_model_filename",
                    ReceiptValue::Present,
                    "star_run",
                    at,
                );
            }
        }
    }
    let w = &res.work;
    let mut txt = format!("engine: {}\n{preamble}", crate::ENGINE_STAMP);
    if let Some(why) = &res.fast_eos_off_reason {
        eprintln!("{why}");
        let _ = writeln!(txt, "{why}");
    }
    if res.smooth_blur_bypassed {
        let _ = writeln!(
            txt,
            "skye_smooth_blur: bypassed (non-default EosConfig uses frozen unsmoothed min(dF_liq, dF_sol))"
        );
    }
    if let Some(why) = &res.brunt_n2_comp_err {
        eprintln!("warning: brunt_N2_composition_term skipped: {why}");
        let _ = writeln!(txt, "brunt_N2_composition_term: skipped ({why})");
    }
    // A prescribed step the run did not take (#2226): in a case run
    // MESA's step limits act as rails and cut a frozen schedule, and a
    // retry shortens a step; either way the run is off the schedule.
    let off: Vec<u64> = res
        .steps
        .iter()
        .zip(&cfg.schedule)
        .filter(|(r, d)| (r.dt - **d).abs() > 1e-12 * d.abs())
        .map(|(r, _)| r.model)
        .collect();
    if let Some(first) = off.first() {
        let _ = writeln!(
            txt,
            "WARNING: {} of {} prescribed steps were not taken as \
             prescribed (first at model {first}): step limits act as rails \
             on a frozen schedule (STAR_MESA_LIMITS=0 turns MESA's off), \
             and retries shorten steps",
            off.len(),
            res.steps.len().min(cfg.schedule.len())
        );
    }
    let step_wall: f64 = res.steps.iter().map(|r| r.wall_s).sum();
    let mut tot = [0u64; spyres_next_micro::timers::N_SLOTS];
    for r in &res.steps {
        for (t, v) in tot.iter_mut().zip(r.timers) {
            *t += v;
        }
    }
    let run_s = t_main.elapsed().as_secs_f64();
    let boot = res.startup;
    let startup_s = boot.micro_s + boot.tables_s;
    let _ = writeln!(
        txt,
        "run time: {run_s:.3} s = start-up {startup_s:.3} s + engine.step \
         {step_wall:.3} s + rows {post_sum:.3} s (post_ms: row \
         microphysics, energy balance, composition term, convection, \
         writing) + other start and end {:.3} s",
        run_s - startup_s - step_wall - post_sum
    );
    let _ = writeln!(
        txt,
        "start-up before the first step: microphysics built in {:.3} s; \
         {} FreeEOS tables opened and checked in {:.3} s on a pool of {} thread(s)",
        boot.micro_s, boot.tables, boot.tables_s, boot.threads
    );
    let tiles_all = spyres_next_eos::store::tile_reads();
    let mut tiles_steps = spyres_next_eos::store::TileReads::default();
    for r in &res.steps {
        tiles_steps.count += r.tiles.count;
        tiles_steps.cpu_s += r.tiles.cpu_s;
        tiles_steps.wall_s += r.tiles.wall_s;
    }
    let _ = writeln!(
        txt,
        "FreeEOS tile reads (each tile read, hashed and decoded once): {} \
         in the run, {:.3} s summed over threads, {:.3} s wall; in \
         engine.step {} ({:.3} s summed, {:.3} s wall, {:.1}% of \
         engine.step)",
        tiles_all.count,
        tiles_all.cpu_s,
        tiles_all.wall_s,
        tiles_steps.count,
        tiles_steps.cpu_s,
        tiles_steps.wall_s,
        100.0 * tiles_steps.wall_s / step_wall
    );
    let _ = writeln!(
        txt,
        "time in engine.step: {step_wall:.3} s over {} steps",
        res.steps.len()
    );
    for (i, (name, ns)) in
        spyres_next_micro::timers::NAMES.iter().zip(tot).enumerate()
    {
        if spyres_next_micro::timers::is_count(i) {
            let _ = writeln!(txt, "  {name:>9}: {ns} (count)");
            continue;
        }
        let s = ns as f64 * 1e-9;
        let _ = writeln!(
            txt,
            "  {name:>9}: {s:8.3} s  {:5.1}%",
            100.0 * s / step_wall
        );
    }
    let _ = writeln!(txt, "  (compose includes its own network calls; eos includes start-of-step energy; nested scopes double count)");
    let zone_steps: u64 = (1..res.history.len())
        .map(|i| res.history[i].num_zones as u64)
        .sum();
    let mut ct = [0u64; spyres_next_micro::timers::N_COUNTS];
    for r in &res.steps {
        for (t, v) in ct.iter_mut().zip(r.counts) {
            *t += v;
        }
    }
    let _ = write!(
        txt,
        "zone evaluations per zone-step (total over {zone_steps} zone-steps):"
    );
    for (name, n) in spyres_next_micro::timers::COUNT_NAMES.iter().zip(ct) {
        #[allow(clippy::cast_precision_loss)] // counts stay below 2^52
        let _ = write!(
            txt,
            " {name} {:.3} ({n})",
            n as f64 / zone_steps.max(1) as f64
        );
    }
    let _ = writeln!(txt);
    // Energy balance over the run (`#2225`): signed and absolute sums of
    // dt * error against the energy radiated, sum dt * L_surf.
    let (mut e_sum, mut e_abs, mut e_rad) = (0.0, 0.0, 0.0);
    let (mut c_sum, mut c_abs) = (0.0, 0.0);
    // Steps across a remesh are not measured (`NaN`, `#2222`): left out of
    // the sums and counted.
    let mut unmeasured = 0_usize;
    for (r, e) in res.steps.iter().filter_map(|r| r.energy.map(|e| (r, e))) {
        // The first balance is `NaN` on every step of a shifted row (it
        // needs an EOS batch, `#2225`); the conservative one only across a
        // remesh.
        if e.1.is_nan() {
            unmeasured += 1;
            continue;
        }
        e_sum += r.dt * e.0;
        e_abs += r.dt * e.0.abs();
        c_sum += r.dt * e.1;
        c_abs += r.dt * e.1.abs();
        e_rad += r.dt * e.2;
    }
    // Row microphysics (`#2225`): zones the guard evaluated afresh, the
    // sample's largest disagreement and the time spent.
    {
        let rows: Vec<_> = res.steps.iter().filter_map(|r| r.row.1).collect();
        let row_s: f64 = res.steps.iter().map(|r| r.row.0).sum();
        let _ = writeln!(
            txt,
            "row microphysics: {:?}; {:.3} ms per step",
            cfg.row_micro,
            1e3 * row_s / res.steps.len().max(1) as f64
        );
        if !rows.is_empty() {
            let guarded: usize = rows.iter().map(|r| r.guarded).sum();
            let sampled: usize = rows.iter().map(|r| r.sampled).sum();
            let worst_eps =
                rows.iter().map(|r| r.sample_eps).fold(0.0, f64::max);
            let worst_micro =
                rows.iter().map(|r| r.sample_micro).fold(0.0, f64::max);
            let _ = writeln!(
                txt,
                "row shift: {guarded} zones evaluated afresh by the guard over {} steps ({zone_steps} zone-steps); {sampled} sampled; largest sample disagreement: eps_nuc (dm-weighted) {worst_eps:.3e}, e/ln P/kap {worst_micro:.3e}",
                rows.len()
            );
        }
    }
    if cfg.energy_check {
        // Totals every 10 steps and at the end, in energy.tsv.
        let mut t = String::new();
        if cfg.row_micro != spyres_next_star::rowmicro::RowMicro::Fresh {
            // The first balance needs the energy at the start density and
            // temperature with the end composition, evaluated only under
            // fresh row microphysics (`Micro::energy_balance_with`).
            let _ = writeln!(
                t,
                "# error_signed and error_abs are not computed (NaN) under row microphysics {:?}; only Fresh computes them. NaN there is not a failure.",
                cfg.row_micro
            );
        }
        t.push_str("model\tconservative_signed\tconservative_abs\terror_signed\terror_abs\tunmeasured\tremap_signed\tremap_abs\tnuc_struct_erg\tnuc_ledger_erg\tledger_gap_rel\tledger_gap_abs_rel\tnuc_neu_erg\n");
        // Heat ledger sums to each model (`#2226`): the structure's and
        // the ledger's nuclear energy, their signed relative difference,
        // the sum of per-step absolute differences over the ledger, and the
        // cumulative reaction neutrino energy.
        let ledger_at: std::collections::HashMap<u64, (f64, f64, f64, f64)> = {
            let (mut s_s, mut s_l, mut s_a, mut s_n) = (0.0, 0.0, 0.0, 0.0);
            heat_ledger
                .iter()
                .map(|&(m, es, el, en)| {
                    s_s += es;
                    s_l += el;
                    s_a += (es - el).abs();
                    s_n += en;
                    (m, (s_s, s_l, s_a, s_n))
                })
                .collect()
        };
        let (mut cs, mut ca, mut es, mut ea, mut er, mut un) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0_usize);
        let (mut rs, mut ra) = (0.0, 0.0);
        for (i, r) in res.steps.iter().enumerate() {
            if let Some(b) = r.remap {
                rs += b.d_e_int + b.d_e_grav;
                ra += (b.d_e_int + b.d_e_grav).abs();
            }
            if let Some(e) = r.energy {
                if e.1.is_nan() {
                    un += 1;
                } else {
                    cs += r.dt * e.1;
                    ca += r.dt * e.1.abs();
                    es += r.dt * e.0;
                    ea += r.dt * e.0.abs();
                    er += r.dt * e.2;
                }
            }
            if (i + 1) % 10 == 0 || i + 1 == res.steps.len() {
                let (ls, ll, la, ln) = ledger_at
                    .get(&r.model)
                    .copied()
                    .unwrap_or((f64::NAN, f64::NAN, f64::NAN, f64::NAN));
                let _ = writeln!(
                    t,
                    "{}\t{:.3e}\t{:.3e}\t{:.3e}\t{:.3e}\t{un}\t{:.3e}\t{:.3e}\t{ls:.6e}\t{ll:.6e}\t{:.3e}\t{:.3e}\t{ln:.6e}",
                    r.model,
                    cs / er,
                    ca / er,
                    es / er,
                    ea / er,
                    rs / er,
                    ra / er,
                    ls / ll - 1.0,
                    la / ll
                );
            }
        }
        std::fs::write(out.join("energy.tsv"), t)?;
        // Ledger of the kept material's total energy (total-energy form):
        // the sum over steps of the change from the fluxes and from the
        // states, over the energy radiated.
        let (mut lp, mut la, mut ld, mut nl) = (0.0, 0.0, 0.0, 0_usize);
        let (mut lr, mut prev_l) = (0.0, 0.0);
        for r in &res.steps {
            if let Some(l) = r.ledger {
                lp += l.pred;
                la += l.actual;
                ld += (l.pred - l.actual).abs();
                // The recurrence: the previous step's own ledger value.
                let ln = (l.flux_dt + l.b * prev_l) / l.a;
                lr += ln;
                prev_l = ln;
                nl += 1;
            } else {
                prev_l = 0.0;
            }
        }
        if nl > 0 {
            let _ = writeln!(
                txt,
                "energy ledger over {nl} steps / energy radiated: from the states {:.6e}; from the fluxes with the held changes {:.6e} (difference {:.3e}, sum of |step differences| {:.3e}); by the recurrence {:.6e} (difference {:.3e})",
                la / er,
                lp / er,
                (lp - la) / er,
                ld / er,
                lr / er,
                (lr - la) / er
            );
        }
        if cfg.time_scheme == spyres_next_star::physics::TimeScheme::Bdf2 {
            let mut why: Vec<(&str, usize)> = Vec::new();
            for r in &res.steps {
                let k = r.scheme.unwrap_or("no record");
                match why.iter_mut().find(|(n, _)| *n == k) {
                    Some(e) => e.1 += 1,
                    None => why.push((k, 1)),
                }
            }
            let _ = writeln!(txt, "time scheme by step: {why:?}");
            let _ = writeln!(
                txt,
                "whole-step fall back to first order: no history, dt over {} times the last, or cells whose heat change turned sign hold over {} of it",
                spyres_next_star::physics::BDF2_MAX_RATIO,
                cfg.bdf_flip_share
            );
        }
        if cfg.bdf2_fuel_heat {
            let _ = writeln!(
                txt,
                "two-step heat: due {:.6e} erg, handed off by {:.3e} erg in \
                 all steps added without sign, steps off by more than 1e-10: {}",
                two_step.0, two_step.1, two_step.2
            );
            let t = cfg.safeguards.tally();
            let [none, other, mesh] = t.burn_end_missed;
            let _ = writeln!(
                txt,
                "abundance change judged by the burning's end rate: {} tries, \
                 by the plain change for want of the try's own burning \
                 record: {} (no record {none}, another try's {other}, \
                 another mesh's {mesh}; first models {:?})",
                t.burn_end_judged,
                none + other + mesh,
                t.burn_end_missed_models
            );
        }
        if cfg.bdf2_burn_core_h {
            let mut counts: Vec<(&str, usize)> = Vec::new();
            for step in &res.steps {
                let word = step.core_edge.unwrap_or("off");
                match counts.iter_mut().find(|(seen, _)| *seen == word) {
                    Some(entry) => entry.1 += 1,
                    None => counts.push((word, 1)),
                }
            }
            let _ = writeln!(txt, "core edge by step: {counts:?}");
        }
        if res.steps.iter().any(|r| r.burn_scheme.is_some()) {
            let mut why: Vec<(&str, usize)> = Vec::new();
            let mut differ = 0;
            for r in &res.steps {
                let k = r.burn_scheme.unwrap_or("no record");
                match why.iter_mut().find(|(n, _)| *n == k) {
                    Some(e) => e.1 += 1,
                    None => why.push((k, 1)),
                }
                // An energy row without a record runs backward Euler.
                if let Some(b) = r.burn_scheme {
                    let e = r.scheme.unwrap_or("off");
                    differ += usize::from((e == "bdf2") != (b == "bdf2"));
                }
            }
            let _ = writeln!(txt, "burn scheme by step: {why:?}");
            let _ = writeln!(
                txt,
                "rows differ (energy and burn, one bdf2 and one not): {differ}"
            );
        }
        let _ = writeln!(
            txt,
            "energy error / energy radiated (NaN unless STAR_ROW=fresh): signed {:.3e} absolute {:.3e}",
            e_sum / e_rad,
            e_abs / e_rad
        );
        let _ = writeln!(
            txt,
            "conservative energy error / energy radiated: signed {:.3e} absolute {:.3e}",
            c_sum / e_rad,
            c_abs / e_rad
        );
        let _ = writeln!(
            txt,
            "  (the step's balance starts from the remapped state on steps that begin with a remesh; newton_target {:e} sets this balance and log L)",
            cfg.newton_target
        );
        if unmeasured > 0 {
            let _ = writeln!(
                txt,
                "energy balance not measured on {unmeasured} steps (left out of both sums)"
            );
        }
        let remaps: Vec<_> = res.steps.iter().filter_map(|r| r.remap).collect();
        if !remaps.is_empty() {
            let sum =
                |f: &dyn Fn(&spyres_next_star::run::RemapBalance) -> f64| {
                    remaps.iter().map(f).sum::<f64>()
                };
            let max =
                |f: &dyn Fn(&spyres_next_star::run::RemapBalance) -> f64| {
                    remaps.iter().map(|b| f(b).abs()).fold(0.0_f64, f64::max)
                };
            let _ = writeln!(
                txt,
                "energy error of the remaps / energy radiated over {} remaps: signed {:.3e} absolute {:.3e} (internal {:.3e}, of it the plan's energy target {:.3e} and absolute internal {:.3e}; gravitational {:.3e}); largest per remap {:.3e}; mass change per remap at most {:.3e}, species {:.3e} of the star's mass",
                remaps.len(),
                sum(&|b| b.d_e_int + b.d_e_grav) / e_rad,
                sum(&|b| (b.d_e_int + b.d_e_grav).abs()) / e_rad,
                sum(&|b| b.d_e_int) / e_rad,
                sum(&|b| b.d_e_target) / e_rad,
                sum(&|b| b.d_e_int.abs()) / e_rad,
                sum(&|b| b.d_e_grav) / e_rad,
                max(&|b| b.d_e_int + b.d_e_grav) / e_rad,
                max(&|b| b.d_mass),
                max(&|b| b.d_species)
            );
            // With face velocities: MESA's `do_v` keeps the kinetic energy
            // to 1e-7, apart from the internal and gravitational balance.
            if remaps.iter().any(|b| b.d_e_kin != 0.0) {
                let _ = writeln!(
                    txt,
                    "kinetic energy change of the remaps / energy radiated: signed {:.3e}, largest per remap {:.3e}",
                    sum(&|b| b.d_e_kin) / e_rad,
                    max(&|b| b.d_e_kin) / e_rad
                );
            }
        }
    }
    let _ = writeln!(txt, "mode {mode}; stop: {}", res.stop);
    let mut req_codes = case
        .as_ref()
        .map(crate::intake::CaseConfig::required_termination_codes)
        .unwrap_or_default();
    let has_req_setting = case.as_ref().is_some_and(|c| {
        c.receipt_expectations().iter().any(|e| {
            e.group == "star_job"
                && e.name == "required_termination_code_string"
        })
    });
    if req_codes.is_empty() && has_req_setting {
        req_codes.push(String::new());
    }
    if let Some(rc) = &cfg.receipts {
        rc.take(
            "required_termination_code_string",
            spyres_next_star::receipts::ReceiptValue::Present,
            "run_with",
            "crates/spyres-next-lab/src/star_run.rs:4070",
        );
    }
    let own_stop = effective_own_check_stop(
        res.stop_kind,
        &res.stop,
        model_limit_steps,
        arg_max_steps,
    );
    let own_line = if stopped_at_age.get() {
        format!(
            "own_check {} good - forced_stop (stopping_age)",
            sanitize_own_check_token(&case_label)
        )
    } else {
        format_own_check_line_with_hook_code(
            &case_label,
            res.stop_kind,
            res.ending.as_ref(),
            None,
            own_stop,
            res.hook_termination_code,
            &req_codes,
        )
    };
    let _ = writeln!(txt, "{own_line}");
    // What the case's `extras_after_evolve` reports: its values, and its
    // own lines about them (such as upstream's check against expected
    // values), as upstream prints them; not a judgement of the run.
    if res.stop_kind == spyres_next_star::run::StopKind::External {
        let _ = writeln!(txt, "after_evolve: not judged: stopped from outside");
    } else if let Some(e) = &res.ending {
        let v: Vec<String> =
            e.values.iter().map(|(k, x)| format!("{k} {x:e}")).collect();
        let _ = writeln!(txt, "after_evolve: {}", v.join(", "));
        for l in &e.lines {
            let _ = writeln!(txt, "after_evolve says: {l}");
        }
    }
    let _ = writeln!(txt, "steps {} tries {} iterations {} residuals {} jacobians {} factorizations {} provider_zones {} burn_substeps {}",
        w.steps, w.tries, w.iterations, w.residuals, w.jacobians, w.factorizations, w.provider_zones, w.burn_substeps);
    let _ = writeln!(
        txt,
        "split_fallback cells {} steps {} max_sum_drift {:.3e}",
        res.split_fallback.0, res.split_fallback.1, res.split_max_sum_drift
    );
    let _ = writeln!(
        txt,
        "wasted tries {} iterations {}",
        res.wasted.tries, res.wasted.iterations
    );
    let r = &res.retries;
    let _ = writeln!(
        txt,
        "rejected tries {} (budget {}, solve failure {}, evaluation failure {}, event {}, hook {})",
        r.total(),
        r.budget,
        r.solve,
        r.evaluation,
        r.event,
        r.hook
    );
    // MESA does not count a redo in `num_retries`; the history column
    // still does (as a hook rejection), so the record names them.
    let _ = writeln!(
        txt,
        "redos {} (compare_to_target, do_one_utils.f90:1427-1446; among the hook rejections above, not failed solves)",
        res.redos
    );
    let _ = writeln!(
        txt,
        "hook redos {} (the case's extras_check_model = redo, run again with no trace of the abandoned try)",
        res.hook_redos
    );
    let _ = writeln!(txt, "mdot_redo_steps: {}", res.mdot_redo_steps);
    let _ = writeln!(
        txt,
        "eval_backoffs {} (mode {:?})",
        res.eval_backoffs, cfg.eval_backoff
    );
    let _ = writeln!(
        txt,
        "newton second attempts {} ({} converged; growth limit {:?}, #2382)",
        res.second_attempts.0, res.second_attempts.1, cfg.newton_second_attempt
    );
    // The run record names the time error honestly (`#2226`): the change
    // measure is a next-step limit, so without the local-error estimate
    // there is no time error estimate at all.
    if cfg.time_lte {
        let _ = writeln!(
            txt,
            "error budget: Time: local-error estimate, tolerance {:e}",
            cfg.varcontrol_target
        );
    } else {
        let _ = writeln!(
            txt,
            "error budget: Time: not estimated; Change (MESA varcontrol change measure): limit on the next step only, target {:e}",
            cfg.varcontrol_target
        );
    }
    if cfg.mesa_limits {
        write_mesa_limits(
            &mut txt,
            &cfg,
            &species_now.borrow(),
            &res.steps,
            res.energy_limit_caps,
            res.energy_limit_retries,
        );
    }
    if cfg.amr.use_split_merge_amr {
        let _ = writeln!(
            txt,
            "split-merge temperature solves accepted at the rounding floor (relative energy residual above 1e-13, at most 1e-12): {} cells, largest residual {:.3e}",
            res.amr_stalls.cells, res.amr_stalls.max_rel
        );
    }
    if cfg.accrete_total_energy
        && cfg.energy_form != spyres_next_star::physics::EnergyForm::TotalEnergy
    {
        let n = res.steps.iter().filter(|r| r.form_overridden).count();
        if n > 0 {
            let _ = writeln!(
                txt,
                "energy: the asked form {:?} was overridden by the total-energy form on {n} of {} steps (those that added mass; STAR_ACCRETE_EPS_GRAV=1 keeps it)",
                cfg.energy_form,
                res.steps.len()
            );
        }
    }
    let _ = writeln!(txt, "wall {:.2} s", res.wall_s);
    let em_times: Vec<f64> = res
        .steps
        .iter()
        .map(|s| s.eps_mdot_ms)
        .filter(|&ms| ms > 0.0)
        .collect();
    if !em_times.is_empty() {
        let mut sorted = em_times.clone();
        sorted.sort_by(f64::total_cmp);
        let n_em = f64::from(u32::try_from(em_times.len()).unwrap_or(u32::MAX));
        let mean = em_times.iter().sum::<f64>() / n_em;
        let median = sorted[sorted.len() / 2];
        let max = sorted[sorted.len() - 1];
        let _ = writeln!(
            txt,
            "eval_eps_mdot: {} steps, mean {:.3} ms, median {:.3} ms, max {:.3} ms",
            em_times.len(),
            mean,
            median,
            max
        );
    }
    let _ = writeln!(
        txt,
        "remesh refresh: {:?}; cells moved instead of evaluated: {}",
        cfg.remesh_refresh, res.moved_cells
    );
    let _ = writeln!(txt, "math policy {:?}", Exact::ARITHMETIC);
    let _ = writeln!(
        txt,
        "splitting error: {}",
        if let CorrectorPass::Response(_) = cfg.corrector {
            "the response corrector's second-pass change, or the estimated neglected burn energy where it skipped the pass"
        } else if let CorrectorPass::Triggered(_) = cfg.corrector {
            "estimated by the corrector pass (composition change between predictor and corrector) on the steps the swing trigger runs it, 0 on the others"
        } else if cfg.corrector.is_on() {
            "estimated by the corrector pass (composition change between predictor and corrector)"
        } else {
            "not estimated"
        }
    );
    let _ = writeln!(txt, "opacity: {}", cfg.opacity.describe());
    let _ = writeln!(
        txt,
        "start energy: {}",
        match cfg.start_energy {
            spyres_next_star::recipe::StartEnergy::Held => "the start state's own (old composition): the energy of the composition change counts as heat (MESA dedt)",
            spyres_next_star::recipe::StartEnergy::TrialComposition => "start rho, T at the try's composition: no eps_grav composition term",
        }
    );
    let sg = cfg.safeguards.tally();
    let _ = writeln!(
        txt,
        "safeguards: energy-solve groups accepted at the EOS resolution limit {} (largest relative residual {:e}, largest residual / limit {:.3})",
        sg.energy_stalls,
        sg.energy_stall_max_rel,
        sg.energy_stall_max_of_limit,
    );
    let _ = writeln!(
        txt,
        "safeguards: energy-solve groups bisected after Newton alternated {} (largest relative residual {:e}, largest change across the last double of ln T / group energy {:e})",
        sg.energy_brackets,
        sg.energy_bracket_max_rel,
        sg.energy_bracket_max_jump,
    );
    let _ = writeln!(
        txt,
        "safeguards: energy-solve Newton steps clamped or midpointed {} (largest raw |dln T| {:e})",
        sg.energy_clamps,
        sg.energy_clamp_max_shift,
    );
    let _ = writeln!(
        txt,
        "composition block solve: LU, quiet threshold {:?}; quiet zones summed over iterations {}",
        cfg.compose_block.quiet, sg.quiet_zones
    );
    if cfg.compose_audit {
        let _ = writeln!(
            txt,
            "composition stop audit (quiet rule {}): {} solves ({} not converged to {:e}); real error of the stopped iterate at most {:.3e}, stopping correction at most {:.3e}, largest real error / stopping correction {:.3e}; {} solves with a real error above the stop {:.1e}",
            if cfg.compose_quiet_rule { "on" } else { "off" },
            sg.audit_solves,
            sg.audit_unconverged,
            spyres_next_star::compose::AUDIT_STOP,
            sg.audit_max_real,
            sg.audit_max_correction,
            sg.audit_max_ratio,
            sg.audit_over_stop,
            cfg.compose_stop
        );
    }
    let _ = writeln!(
        txt,
        "composition tries rejected: min_xa_hard_limit {}, sum_xa_hard_limit {}, network failure at an iterate or predicted state {}",
        sg.compose_rejected[0], sg.compose_rejected[1], sg.compose_rejected[2]
    );
    let _ = writeln!(
        txt,
        "composition clamped fixed points: BDF2 first-order fallbacks {}, raw hard-limit refusals {}",
        sg.clamped_fp_bdf2_fallbacks, sg.clamped_fp_raw_refusals
    );
    if let CorrectorPass::Response(_) = cfg.corrector {
        let _ = writeln!(
            txt,
            "response corrector (#2226): second passes run {}, skipped {}; negative mass fractions clipped in the back substitution {}; tries rejected by its step control {}, by the sum of mass fractions after the move {}",
            sg.response_passes, sg.response_skipped, sg.response_clipped, sg.response_rejected, sg.response_sum_rejected
        );
    }
    let _ = writeln!(
        txt,
        "adaptive splitting passes (#2226): extra passes (3..=6) {}, gave up (failed 10x contraction or pass 6) {}",
        sg.adaptive_extra_passes, sg.adaptive_gave_up
    );
    let _ = writeln!(
        txt,
        "mass-fraction clean-up (MESA check1_chem, #2228) over {} composition solves, per species: moved mass (g, signed), absolute moved mass (g), largest absolute moved mass in one solve / star mass, largest mass fraction added in one cell in one solve:",
        sg.xa_clean_solves
    );
    for i in 0..sg.xa_clean_moved.len() {
        let _ = writeln!(
            txt,
            "  species {i}: {:e} {:e} {:e} {:e}",
            sg.xa_clean_moved[i],
            sg.xa_clean_moved_abs[i],
            sg.xa_clean_max_rel[i],
            sg.xa_clean_max_added[i]
        );
    }
    // The moved mass as if all of it were hydrogen burned to He-4 (26.73 MeV
    // per four protons, 6.40e18 erg g^-1), over the nuclear energy of the
    // run, sum over steps of L_nuc at the step's end times dt (`#2228`). An
    // upper bound on the clean-up's effect on the accepted evolution: the
    // moved mass includes rejected tries and corrector passes, and every
    // species counts as burned hydrogen.
    let _ = writeln!(
        txt,
        "nuclear energy over the run: counted by the structure (sum L_nuc dt) {:e} erg, released by the burn's composition change {:e} erg, structure / burn - 1 = {:+e}",
        nuc_sums.0,
        nuc_sums.2,
        nuc_sums.0 / nuc_sums.2 - 1.0
    );
    let sum_gap_rel = if nuc_sums.1.abs() > 0.0 {
        (nuc_sums.0 - nuc_sums.1) / nuc_sums.1
    } else {
        0.0
    };
    let sweeps_per_step = if sg.burn_row_steps > 0 {
        sg.burn_row_sweeps as f64 / sg.burn_row_steps as f64
    } else {
        1.0
    };
    let _ = writeln!(
        txt,
        "burn_row summary: largest gap {:.3e} ({:+.3e} erg at m={}), sum_gap / sum_c {:+.3e}, sweeps per step {:.2}",
        burn_gap_worst.0, burn_gap_worst.1, burn_gap_worst.2, sum_gap_rel, sweeps_per_step
    );
    if cfg.burn_row_compose {
        let br_sum_rel = if sg.burn_row_sum_c.abs() > 0.0 {
            sg.burn_row_sum_gap / sg.burn_row_sum_c
        } else {
            0.0
        };
        let pass1_pct = if sg.burn_row_steps > 0 {
            100.0 * sg.burn_row_pass1_accepted as f64 / sg.burn_row_steps as f64
        } else {
            0.0
        };
        let _ = writeln!(
            txt,
            "burn_row (compose): steps {} pass1_accepted {} ({:.1}%) sweeps {} retries {} (cell_only {}, sum_only {}, l1_only {}, both {}; cell_tol {:.3}, sum_tol 0.01, l1_tol {:.4}, sweeps/step {:.2}), max_gap_rel {:.3e}, sum_gap / sum_c {:+.3e}, binding_fallback_cells {} (in {} steps), max |e_inst - e_bind| {:.3e}",
            sg.burn_row_steps,
            sg.burn_row_pass1_accepted,
            pass1_pct,
            sg.burn_row_sweeps,
            sg.burn_row_retries,
            sg.burn_row_retry_cell,
            sg.burn_row_retry_sum,
            sg.burn_row_retry_l1,
            sg.burn_row_retry_both,
            cfg.burn_row_cell_tol,
            cfg.burn_row_l1_tol,
            sweeps_per_step,
            sg.burn_row_max_gap_rel,
            br_sum_rel,
            sg.burn_row_bind_cells,
            sg.burn_row_bind_steps,
            sg.burn_row_max_bind_diff
        );
    }
    let mut lim_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for step in &res.steps {
        let key = step
            .limiting
            .0
            .map_or_else(|| "none".to_string(), |s| format!("{s:?}"));
        *lim_counts.entry(key).or_insert(0) += 1;
    }
    let lim_str: Vec<String> = lim_counts
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect();
    let _ = writeln!(txt, "step limiters: {}", lim_str.join(", "));
    let (mut f1, mut f2, mut f3) = (0_usize, 0_usize, 0_usize);
    for (m, msg) in &crossed_radiative {
        if msg.contains("(1) excess_falls_outward=FAIL") {
            f1 += 1;
        }
        if msg.contains("(2) outside_stable=FAIL") {
            f2 += 1;
        }
        if msg.contains("(3) no_upgradient_fuel=FAIL") {
            f3 += 1;
        }
        let _ = writeln!(txt, "edge_crossed_radiative m={m}: {msg}");
    }
    let _ = writeln!(
        txt,
        "edge_crossed_radiative_fails={} (crossings={} f1={f1} f2={f2} f3={f3})",
        f1 + f2 + f3,
        crossed_radiative.len()
    );
    let q_h = 26.731 * 1.602_176_634e-6 / (4.0 * 1.007_825 * 1.660_539_07e-24);
    let moved_abs: f64 = sg.xa_clean_moved_abs.iter().sum();
    let e_nuc: f64 = res
        .history
        .iter()
        .skip(1)
        .map(|r| {
            Exact::pow(10.0, r.log_lnuc)
                * spyres_next_star::consts::L_SUN
                * Exact::pow(10.0, r.log_dt)
                * spyres_next_star::consts::YEAR
        })
        .sum();
    let ratio = moved_abs * q_h / e_nuc;
    let _ = writeln!(
        txt,
        "  upper bound: energy equivalent of all moved mass (rejected tries and corrector passes included) as burned hydrogen / nuclear energy of the run: {ratio:e} ({:e} erg / {e_nuc:e} erg){}",
        moved_abs * q_h,
        if ratio > 1e-6 || !ratio.is_finite() {
            "  WARNING: above 1e-6, the clean-up is no longer negligible"
        } else {
            ""
        }
    );
    for c in &res.net_changes {
        let _ =
            writeln!(txt, "{}", spyres_next_star::run::format_net_change(c));
    }
    if let Some(rc) = &cfg.receipts {
        for line in rc.summary_lines() {
            let _ = writeln!(txt, "{line}");
        }
        if let Some(c) = &case {
            let (used, handed_over, start) = c.report.receipt_taken_counts();
            let _ = writeln!(
                txt,
                "receipts by site: used {used}, handed over {handed_over}, start {start}"
            );
        }
    }
    if let Some(c) = &case {
        if let Some(summary) = format_user_set_shortcut_summary(&c.report) {
            eprintln!("{summary}");
            let _ = writeln!(txt, "{summary}");
        }
        write_unreceipted_warnings(&mut txt, &c.report);
    }
    if let Some(c) = &case {
        if let Ok(Some(decl)) =
            crate::intake::levels::load_case_replacement_declaration(
                &c.report.header,
            )
        {
            let _ = writeln!(
                txt,
                "{}",
                crate::intake::levels::format_declaration_line(&decl)
            );
        }
        if c.report.live_dangerously {
            let _ = writeln!(
                txt,
                "{}",
                crate::intake::levels::LIVE_DANGEROUSLY_BANNER
            );
        }
        for w in &c.report.warnings {
            let _ = writeln!(txt, "{w}");
        }
    }
    for l in &relax_log {
        let _ = writeln!(txt, "{l}");
    }
    for l in &res.relax_notes {
        let _ = writeln!(txt, "{l}");
    }
    let _ = writeln!(txt, "missing or simplified in this run:");
    for m in spyres_next_star::missing(&cfg) {
        let _ = writeln!(txt, "  - {m}");
    }
    for l in spyres_next_eos::table::source_log() {
        let _ = writeln!(txt, "eos table: {l}");
    }
    for l in spyres_next_net::store::source_log() {
        let _ = writeln!(txt, "net: {l}");
    }
    let energy_radiated_erg: f64 = res
        .steps
        .iter()
        .filter_map(|r| r.energy.map(|e| (r.dt, e.2)))
        .filter(|(_, l)| l.is_finite())
        .map(|(dt, l)| dt * l)
        .sum();
    for note in &omitted_post_cut_notes {
        let _ = writeln!(txt, "{note}");
    }
    let heat_ledger_line = format_heat_ledger_check(
        &heat_ledger,
        nuc_sums.2,
        energy_radiated_erg,
        cfg.eps_nuc_factor,
    );
    let _ = writeln!(txt, "{heat_ledger_line}");
    if heat_ledger_line.starts_with("heat_ledger_check: WARN") {
        eprintln!("{heat_ledger_line}");
    }
    if cfg.mix_carries_heat {
        let s = spyres_next_star::mix_heat::take_mix_heat_summary();
        let e_neu: f64 = heat_ledger.iter().map(|&(_, _, _, en)| en).sum();
        let rad_neu = energy_radiated_erg + e_neu;
        let ratio = if rad_neu > 0.0 {
            s.sum_abs_s / rad_neu
        } else {
            f64::NAN
        };
        let eos_per_step = s.eos_calls as f64 / s.active_steps.max(1) as f64;
        let half_e_suffix = if s.half_e_samples > 0 {
            format!(
                " half_e_max_rel={:.3e} (model={} zone={} e={:.3e} m={:.3e} samples={})",
                s.half_e_max_rel,
                s.half_e_model,
                s.half_e_zone,
                s.half_e_e,
                s.half_e_m,
                s.half_e_samples,
            )
        } else {
            String::new()
        };
        let retry_part = if s.rounding_retries > 0 {
            format!(" rounding_retries={}", s.rounding_retries)
        } else {
            String::new()
        };
        let _ = writeln!(
            txt,
            "mix_carries_heat: true (D2) active_steps={} max_abs_S_over_Ldt={:.3e} model={} block=[{}..={}] sum_abs_S={:.6e} sum_abs_S_over_rad_plus_neu={:.3e} eos_calls={} start_h_hits={} cache_hits={} eos_per_step={:.2} form2_steps={} form2_cells={} max_m={:.3e} max_sum_dx_diff={:.3e} (m={:.3e} model={} zone={}) max_sum_dx_over_ug={:.3e} (model={} zone={}) form2_sum_dx_over_1e9={} block_cons_over_1e9={} max_cons_rel={:.3e} (m={} blk=[{}..={}] sp={} dm_dx={:+.3e} dm_abs={:.3e}) max_cons_over_mblk={:.3e} (m={} blk=[{}..={}] sp={} dm_dx={:+.3e} mblk={:.3e}) max_net_rel={:.3e} (m={} blk=[{}..={}] face={}){}{}",
            s.active_steps,
            s.max_abs_s_over_l_dt,
            s.max_model,
            s.max_block.0,
            s.max_block.1,
            s.sum_abs_s,
            ratio,
            s.eos_calls,
            s.start_h_hits,
            s.cache_hits,
            eos_per_step,
            s.form2_steps,
            s.form2_cells,
            s.max_m,
            s.max_sum_dx_diff,
            s.max_sum_dx_m,
            s.max_sum_dx_model,
            s.max_sum_dx_zone,
            s.max_sum_dx_over_ug,
            s.max_sum_dx_over_ug_model,
            s.max_sum_dx_over_ug_zone,
            s.form2_sum_dx_over_1e9,
            s.block_cons_over_1e9,
            s.max_cons_rel,
            s.cons_rel_model,
            s.cons_rel_block.0,
            s.cons_rel_block.1,
            s.cons_rel_sp,
            s.cons_rel_sum_dm_dx,
            s.cons_rel_sum_dm_abs_dx,
            s.max_cons_over_mblk,
            s.cons_mblk_model,
            s.cons_mblk_block.0,
            s.cons_mblk_block.1,
            s.cons_mblk_sp,
            s.cons_mblk_sum_dm_dx,
            s.cons_mblk_mass,
            s.max_net_rel,
            s.net_rel_model,
            s.net_rel_block.0,
            s.net_rel_block.1,
            s.net_rel_face,
            half_e_suffix,
            retry_part,
        );
    }
    let _ = writeln!(
        txt,
        "rotation_omega_fallback_tries: {}",
        res.rotation_omega_fallback_tries
    );
    let _ = writeln!(txt, "{}", res.eos_health.summary_line());
    if let Some(run) = &cfg.rotation_run {
        let _ = writeln!(
            txt,
            "species_d_follow: {}",
            if run.species_d_follow {
                "follow"
            } else {
                "start"
            }
        );
    }
    let dcs = res.dynamical_cap_steps;
    let fmt_opt_u64 =
        |v: Option<u64>| v.map_or_else(|| "none".to_owned(), |m| m.to_string());
    let _ = writeln!(
        txt,
        "dynamical_cap_steps: count={} first_model={} last_model={}",
        dcs.count,
        fmt_opt_u64(dcs.first_model),
        fmt_opt_u64(dcs.last_model),
    );
    if let Some(rep) = &accuracy_report {
        let _ = write!(
            txt,
            "{}",
            format_accuracy_run_lines(rep, cfg.amr.use_split_merge_amr)
        );
    }
    let _ = writeln!(
        txt,
        "plans_without_face_maps: {}",
        res.plans_without_face_maps,
    );
    let final_net = res
        .net_changes
        .last()
        .map_or(cfg.net_name.as_str(), |c| c.to.as_str());
    if let Some(line) =
        format_unused_special_rates_line(final_net, &res.unused_special_rates)
    {
        let _ = writeln!(txt, "{line}");
    }
    std::fs::write(out.join("run.txt"), &txt)?;
    print!("{txt}");
    if let Some(c) = &case {
        if c.report.live_dangerously {
            eprintln!("{}", crate::intake::levels::LIVE_DANGEROUSLY_BANNER);
        }
        for w in &c.report.warnings {
            eprintln!("{w}");
        }
    }
    // A missing feature whose condition was met (case intake, `#2225`):
    // the outputs up to that step are written, and the run fails.
    if let Some(g) = &res.not_reached {
        return Err(format!(
            "the case reaches {} ({:?}): {}; the run stops here",
            g.control, g.reach, g.lacks
        )
        .into());
    }
    if res.stop_kind != spyres_next_star::run::StopKind::External
        && res.ending.as_ref().is_some_and(|e| {
            e.verdict == spyres_next_star::hooks::CheckVerdict::Failed
        })
    {
        let msg = res
            .ending
            .as_ref()
            .and_then(|e| e.lines.last().cloned())
            .unwrap_or_else(|| format!("{case_label}: own check failed"));
        return Err(spyres_next_star::StarError::Hook(msg).into());
    }
    let caller_step_limit = res.stop_kind
        == spyres_next_star::run::StopKind::StepLimit
        && model_limit_steps.is_none_or(|ms| ms > arg_max_steps);
    if own_check_failed_for_stop(&own_line, res.stop_kind, caller_step_limit) {
        return Err(spyres_next_star::StarError::Hook(own_line).into());
    }
    // A run that ends for any reason other than a case stop, a case hook, or
    // hitting `max_steps` fails after writing its outputs, with one crisp line
    // naming what stopped it (`#2225`).
    if !stopped_at_age.get() {
        if let Some(why) =
            run_exit_error(max_steps, res.steps.len(), res.stop_kind, &res.stop)
        {
            return Err(why.into());
        }
    }
    Ok(multi.map(|_| MultiStarRunOutcome {
        end_age_yr: last_age_yr.get(),
        steps: last_steps.get(),
        stop: if stopped_at_age.get() {
            "forced_stop".to_owned()
        } else {
            res.stop.clone()
        },
    }))
}

/// Formats the single `run.txt` line logged when the first accepted step
/// after an in-loop start job (`do_relax_to_star_cut`) is omitted from the
/// cumulative energy books so the removed envelope is not charged to burning.
fn format_omitted_post_cut_step(
    model_number: u64,
    e_struct: f64,
    b_now: f64,
) -> String {
    format!(
        "energy_books: omitted first post-cut step model={model_number} \
         e_struct={e_struct:.6e} erg (re-anchored prev_binding={b_now:.6e} erg)"
    )
}

/// Formats one `heat_ledger_check:` summary line reporting both
/// `(S - C)` (skipped when `eps_nuc_factor == 0.0`) and `(G - C)` against
/// both `E_rad + E_neu` and `gross_change = sum_steps max(|es|, |el|)`
/// (never failing the run yet; prints `WARN` when either active ratio over
/// `max(E_rad + E_neu, gross_change)` exceeds `0.01`).
fn format_heat_ledger_check(
    heat_ledger: &[(u64, f64, f64, f64)],
    nuc_comp_erg: f64,
    energy_radiated_erg: f64,
    eps_nuc_factor: f64,
) -> String {
    const LEDGER_GAP_REL_LIMIT: f64 = 0.01;
    let (mut last_model, mut ls, mut ll, mut ln, mut gross_erg) =
        (0_u64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &(model, es, el, en) in heat_ledger {
        last_model = model;
        ls += es;
        ll += el;
        ln += en;
        gross_erg += es.abs().max(el.abs());
    }
    let rpn = energy_radiated_erg + ln;
    let has_rpn = rpn.is_finite() && rpn > 0.0;
    let has_gross = gross_erg.is_finite() && gross_erg > 0.0;
    let denom = match (has_rpn, has_gross) {
        (true, true) => rpn.max(gross_erg),
        (true, false) => rpn,
        (false, true) => gross_erg,
        (false, false) => 0.0,
    };
    let has_denom = denom.is_finite() && denom > 0.0;
    #[allow(clippy::float_cmp)]
    let sc_skipped = eps_nuc_factor == 0.0;
    let fmt_ratio = |diff: f64, ok: bool, d: f64, skip: bool| -> String {
        if skip {
            "skipped_eps_nuc_factor_zero".to_owned()
        } else if ok {
            format!("{:.3e}", diff / d)
        } else {
            "skipped_zero_denom".to_owned()
        }
    };
    let sc_rpn = fmt_ratio(ls - nuc_comp_erg, has_rpn, rpn, sc_skipped);
    let gc_rpn = fmt_ratio(ll - nuc_comp_erg, has_rpn, rpn, false);
    let sc_gross =
        fmt_ratio(ls - nuc_comp_erg, has_gross, gross_erg, sc_skipped);
    let gc_gross = fmt_ratio(ll - nuc_comp_erg, has_gross, gross_erg, false);
    let sc_warn = if sc_skipped || !has_denom {
        false
    } else {
        let r = (ls - nuc_comp_erg) / denom;
        !r.is_finite() || r.abs() > LEDGER_GAP_REL_LIMIT
    };
    let gc_warn = if !has_denom {
        false
    } else {
        let r = (ll - nuc_comp_erg) / denom;
        !r.is_finite() || r.abs() > LEDGER_GAP_REL_LIMIT
    };
    let status = if sc_warn || gc_warn { "WARN" } else { "OK" };
    format!(
        "heat_ledger_check: {status} model={last_model} \
         s_minus_c_over_rad_plus_neu={sc_rpn} \
         g_minus_c_over_rad_plus_neu={gc_rpn} \
         s_minus_c_over_gross={sc_gross} \
         g_minus_c_over_gross={gc_gross} \
         s_erg={ls:.6e} g_erg={ll:.6e} c_erg={nuc_comp_erg:.6e} \
         rad_plus_neu_erg={rpn:.6e} gross_change_erg={gross_erg:.6e} \
         denom_erg={denom:.6e}"
    )
}

static STOP_HANDLER_WARN: std::sync::OnceLock<Option<String>> =
    std::sync::OnceLock::new();

/// Appends bytes written to `buf` since `*flushed` into `file` and flushes.
fn flush_live_append(
    file: &mut Option<std::io::BufWriter<std::fs::File>>,
    buf: &str,
    flushed: &mut usize,
) {
    use std::io::Write as _;
    let Some(w) = file.as_mut() else {
        return;
    };
    let bytes = buf.as_bytes();
    if *flushed >= bytes.len() {
        return;
    }
    if w.write_all(&bytes[*flushed..]).is_ok() && w.flush().is_ok() {
        *flushed = bytes.len();
    }
}

/// Writes `contents` to `path` via a sibling `.tmp` file and atomic rename.
fn write_file_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, contents)?;
    std::fs::rename(&tmp, path)
}

/// Warning recorded when installing the `SIGINT`/`SIGTERM` handler failed.
#[must_use]
pub(crate) fn stop_handler_warning() -> Option<&'static str> {
    STOP_HANDLER_WARN.get().and_then(Option::as_deref)
}

/// Installs a process-wide `SIGINT`/`SIGTERM` handler once (safe Rust via
/// `ctrlc` on Unix) and returns the shared stop flag. The flag is polled
/// **between steps only** (not inside a single step or Newton solve), so an
/// in-flight long step finishes before the clean stop takes effect.
pub(crate) fn install_stop_handler(
) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, OnceLock};

    static STOP_FLAG: OnceLock<Arc<AtomicBool>> = OnceLock::new();
    let flag = STOP_FLAG.get_or_init(|| {
        let f = Arc::new(AtomicBool::new(false));
        #[cfg(unix)]
        {
            let h = Arc::clone(&f);
            if let Err(e) = ctrlc::set_handler(move || {
                h.store(true, Ordering::Relaxed);
            }) {
                let msg = format!(
                    "signal handler not installed; a stop from outside will \
                     not be clean ({e})"
                );
                eprintln!("{msg}");
                let _ = STOP_HANDLER_WARN.set(Some(msg));
            } else {
                let _ = STOP_HANDLER_WARN.set(None);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = STOP_HANDLER_WARN.set(None);
        }
        f
    });
    Arc::clone(flag)
}

/// Optional trailing schema flags matching the exact order of
/// [`spyres_next_star::run::history_columns`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(clippy::struct_excessive_bools)]
struct HistorySchema {
    mass_conv_core_end: bool,
    mass_conv_env_end: bool,
    conv_mx: bool,
    surf_avg_omega_div_omega_crit: bool,
    m_below_vesc: bool,
    star_age_sec: bool,
    co_core_mass: bool,
    neutron_rich_core_mass: bool,
    center_c12: bool,
    center_n14: bool,
    center_o16: bool,
    surface_c12: bool,
    surface_o16: bool,
    center_entropy: bool,
    surf_avg_v_rot: bool,
    grav_dark: bool,
    total_energy: bool,
    total_radial_kinetic_energy: bool,
    rel_run_e_err: bool,
    t_ejecta: bool,
    m_infall_1e8: bool,
}

impl HistorySchema {
    fn of_row(row: &spyres_next_star::run::HistoryRow) -> Self {
        Self {
            mass_conv_core_end: row.mass_conv_core_end.is_some(),
            mass_conv_env_end: row.mass_conv_env_end.is_some(),
            conv_mx: row.conv_mx.is_some(),
            surf_avg_omega_div_omega_crit: row
                .surf_avg_omega_div_omega_crit
                .is_some(),
            m_below_vesc: row.m_below_vesc.is_some(),
            star_age_sec: row.star_age_sec.is_some(),
            co_core_mass: row.co_core_mass.is_some(),
            neutron_rich_core_mass: row.neutron_rich_core_mass.is_some(),
            center_c12: row.center_c12.is_some(),
            center_n14: row.center_n14.is_some(),
            center_o16: row.center_o16.is_some(),
            surface_c12: row.surface_c12.is_some(),
            surface_o16: row.surface_o16.is_some(),
            center_entropy: row.center_entropy.is_some(),
            surf_avg_v_rot: row.surf_avg_v_rot.is_some(),
            grav_dark: row.grav_dark.is_some(),
            total_energy: row.total_energy.is_some(),
            total_radial_kinetic_energy: row
                .total_radial_kinetic_energy
                .is_some(),
            rel_run_e_err: row.rel_run_e_err.is_some(),
            t_ejecta: row.t_ejecta.is_some(),
            m_infall_1e8: row.m_infall_1e8.is_some(),
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            mass_conv_core_end: self.mass_conv_core_end
                || other.mass_conv_core_end,
            mass_conv_env_end: self.mass_conv_env_end
                || other.mass_conv_env_end,
            conv_mx: self.conv_mx || other.conv_mx,
            surf_avg_omega_div_omega_crit: self.surf_avg_omega_div_omega_crit
                || other.surf_avg_omega_div_omega_crit,
            m_below_vesc: self.m_below_vesc || other.m_below_vesc,
            star_age_sec: self.star_age_sec || other.star_age_sec,
            co_core_mass: self.co_core_mass || other.co_core_mass,
            neutron_rich_core_mass: self.neutron_rich_core_mass
                || other.neutron_rich_core_mass,
            center_c12: self.center_c12 || other.center_c12,
            center_n14: self.center_n14 || other.center_n14,
            center_o16: self.center_o16 || other.center_o16,
            surface_c12: self.surface_c12 || other.surface_c12,
            surface_o16: self.surface_o16 || other.surface_o16,
            center_entropy: self.center_entropy || other.center_entropy,
            surf_avg_v_rot: self.surf_avg_v_rot || other.surf_avg_v_rot,
            grav_dark: self.grav_dark || other.grav_dark,
            total_energy: self.total_energy || other.total_energy,
            total_radial_kinetic_energy: self.total_radial_kinetic_energy
                || other.total_radial_kinetic_energy,
            rel_run_e_err: self.rel_run_e_err || other.rel_run_e_err,
            t_ejecta: self.t_ejecta || other.t_ejecta,
            m_infall_1e8: self.m_infall_1e8 || other.m_infall_1e8,
        }
    }

    fn optional_width(self) -> usize {
        usize::from(self.mass_conv_core_end)
            + usize::from(self.mass_conv_env_end)
            + 4 * usize::from(self.conv_mx)
            + usize::from(self.surf_avg_omega_div_omega_crit)
            + usize::from(self.m_below_vesc)
            + usize::from(self.star_age_sec)
            + usize::from(self.co_core_mass)
            + usize::from(self.neutron_rich_core_mass)
            + usize::from(self.center_c12)
            + usize::from(self.center_n14)
            + usize::from(self.center_o16)
            + usize::from(self.surface_c12)
            + usize::from(self.surface_o16)
            + usize::from(self.center_entropy)
            + usize::from(self.surf_avg_v_rot)
            + 4 * usize::from(self.grav_dark)
            + usize::from(self.total_energy)
            + usize::from(self.total_radial_kinetic_energy)
            + usize::from(self.rel_run_e_err)
            + usize::from(self.t_ejecta)
            + usize::from(self.m_infall_1e8)
    }

    fn copy_slots(
        old: Self,
        new: Self,
        toks: &[&str],
        idx: &mut usize,
        out: &mut String,
    ) {
        let copy_one = |had: bool,
                        want: bool,
                        toks: &[&str],
                        idx: &mut usize,
                        out: &mut String| {
            if want {
                let cell = if had {
                    let c = toks[*idx];
                    *idx += 1;
                    c
                } else {
                    "NaN"
                };
                push_history_cell(out, cell);
            }
        };
        let copy_four = |had: bool,
                         want: bool,
                         toks: &[&str],
                         idx: &mut usize,
                         out: &mut String| {
            if want {
                if had {
                    for tok in &toks[*idx..*idx + 4] {
                        push_history_cell(out, tok);
                    }
                    *idx += 4;
                } else {
                    for _ in 0..4 {
                        push_history_cell(out, "NaN");
                    }
                }
            }
        };
        copy_one(
            old.mass_conv_core_end,
            new.mass_conv_core_end,
            toks,
            idx,
            out,
        );
        copy_one(old.mass_conv_env_end, new.mass_conv_env_end, toks, idx, out);
        copy_four(old.conv_mx, new.conv_mx, toks, idx, out);
        copy_one(
            old.surf_avg_omega_div_omega_crit,
            new.surf_avg_omega_div_omega_crit,
            toks,
            idx,
            out,
        );
        copy_one(old.m_below_vesc, new.m_below_vesc, toks, idx, out);
        copy_one(old.star_age_sec, new.star_age_sec, toks, idx, out);
        copy_one(old.co_core_mass, new.co_core_mass, toks, idx, out);
        copy_one(
            old.neutron_rich_core_mass,
            new.neutron_rich_core_mass,
            toks,
            idx,
            out,
        );
        copy_one(old.center_c12, new.center_c12, toks, idx, out);
        copy_one(old.center_n14, new.center_n14, toks, idx, out);
        copy_one(old.center_o16, new.center_o16, toks, idx, out);
        copy_one(old.surface_c12, new.surface_c12, toks, idx, out);
        copy_one(old.surface_o16, new.surface_o16, toks, idx, out);
        copy_one(old.center_entropy, new.center_entropy, toks, idx, out);
        copy_one(old.surf_avg_v_rot, new.surf_avg_v_rot, toks, idx, out);
        copy_four(old.grav_dark, new.grav_dark, toks, idx, out);
        copy_one(old.total_energy, new.total_energy, toks, idx, out);
        copy_one(
            old.total_radial_kinetic_energy,
            new.total_radial_kinetic_energy,
            toks,
            idx,
            out,
        );
        copy_one(old.rel_run_e_err, new.rel_run_e_err, toks, idx, out);
        copy_one(old.t_ejecta, new.t_ejecta, toks, idx, out);
        copy_one(old.m_infall_1e8, new.m_infall_1e8, toks, idx, out);
    }
}

/// Streams `LOGS/history.data` row-by-row with periodic flushing (immediately
/// on rows 0 and 1, then at least every `flush_interval`, and on `finish()`).
pub struct HistoryStream {
    path: std::path::PathBuf,
    header: Vec<(String, String)>,
    writer: Option<std::io::BufWriter<std::fs::File>>,
    schema: HistorySchema,
    extra_cols: Vec<String>,
    hook_cols: Vec<&'static str>,
    last_flush: std::time::Instant,
    flush_interval: std::time::Duration,
    rows: u64,
    err: Option<String>,
}

fn normalize_history_row(
    row: &spyres_next_star::run::HistoryRow,
    schema: HistorySchema,
) -> spyres_next_star::run::HistoryRow {
    let mut r = *row;
    let fill = |slot: &mut Option<f64>, want: bool| {
        if want && slot.is_none() {
            *slot = Some(f64::NAN);
        }
    };
    let fill4 = |slot: &mut Option<[f64; 4]>, want: bool| {
        if want && slot.is_none() {
            *slot = Some([f64::NAN; 4]);
        }
    };
    fill(&mut r.mass_conv_core_end, schema.mass_conv_core_end);
    fill(&mut r.mass_conv_env_end, schema.mass_conv_env_end);
    fill4(&mut r.conv_mx, schema.conv_mx);
    fill(
        &mut r.surf_avg_omega_div_omega_crit,
        schema.surf_avg_omega_div_omega_crit,
    );
    fill(&mut r.m_below_vesc, schema.m_below_vesc);
    fill(&mut r.star_age_sec, schema.star_age_sec);
    fill(&mut r.co_core_mass, schema.co_core_mass);
    fill(&mut r.neutron_rich_core_mass, schema.neutron_rich_core_mass);
    fill(&mut r.center_c12, schema.center_c12);
    fill(&mut r.center_n14, schema.center_n14);
    fill(&mut r.center_o16, schema.center_o16);
    fill(&mut r.surface_c12, schema.surface_c12);
    fill(&mut r.surface_o16, schema.surface_o16);
    fill(&mut r.center_entropy, schema.center_entropy);
    fill(&mut r.surf_avg_v_rot, schema.surf_avg_v_rot);
    fill4(&mut r.grav_dark, schema.grav_dark);
    fill(&mut r.total_energy, schema.total_energy);
    fill(
        &mut r.total_radial_kinetic_energy,
        schema.total_radial_kinetic_energy,
    );
    fill(&mut r.rel_run_e_err, schema.rel_run_e_err);
    fill(&mut r.t_ejecta, schema.t_ejecta);
    fill(&mut r.m_infall_1e8, schema.m_infall_1e8);
    r
}

fn push_history_cell(out: &mut String, cell: &str) {
    use std::fmt::Write as _;
    if cell.len() >= 28 {
        out.push(' ');
    }
    let _ = write!(out, "{cell:>28}");
}

impl HistoryStream {
    /// Creates a new streaming history writer targeting `path`.
    #[must_use]
    pub fn new(
        path: std::path::PathBuf,
        header: Vec<(String, String)>,
        flush_interval: std::time::Duration,
    ) -> Self {
        Self {
            path,
            header,
            writer: None,
            schema: HistorySchema::default(),
            extra_cols: Vec::new(),
            hook_cols: Vec::new(),
            last_flush: std::time::Instant::now(),
            flush_interval,
            rows: 0,
            err: None,
        }
    }

    /// Configures optional trailing columns (e.g. `&colors` magnitudes)
    /// appended after every history row; must be called before the first row.
    pub fn set_extra_columns(&mut self, names: Vec<String>) {
        self.extra_cols = names;
    }

    /// Returns all trailing column names written (static extra columns
    /// followed by hook-supplied extra columns).
    #[must_use]
    pub fn all_extra_column_names(&self) -> Vec<String> {
        let mut names = self.extra_cols.clone();
        names.extend(self.hook_cols.iter().map(|&s| s.to_owned()));
        names
    }

    fn append_extra_header(&self, mut hdr: String) -> String {
        let total = self.extra_cols.len() + self.hook_cols.len();
        if total == 0 {
            return hdr;
        }
        let mut lines: Vec<String> = hdr.lines().map(str::to_owned).collect();
        if lines.len() >= 6 {
            let base = lines[4].split_whitespace().count();
            for (i, name) in self
                .extra_cols
                .iter()
                .map(String::as_str)
                .chain(self.hook_cols.iter().copied())
                .enumerate()
            {
                push_history_cell(&mut lines[4], &(base + i + 1).to_string());
                push_history_cell(&mut lines[5], name);
            }
            hdr = lines.join("\n");
            hdr.push('\n');
        }
        hdr
    }

    fn rewrite_with_schema(
        &mut self,
        new_schema: HistorySchema,
        old_hook_n: usize,
        sample: &spyres_next_star::run::HistoryRow,
    ) -> Result<(), String> {
        use std::io::Write as _;
        if let Some(mut w) = self.writer.take() {
            w.flush()
                .map_err(|e| format!("flush {}: {e}", self.path.display()))?;
        }
        let existing = std::fs::read_to_string(&self.path)
            .map_err(|e| format!("read {}: {e}", self.path.display()))?;
        let hdr_refs: Vec<(&str, String)> = self
            .header
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let mut out = self.append_extra_header(render_history_header(
            &hdr_refs,
            Some(sample),
        ));
        let base_n = spyres_next_star::run::COLUMNS.len();
        let old = self.schema;
        let old_extra_n = self.extra_cols.len() + old_hook_n;
        let new_hook_pad = self.hook_cols.len().saturating_sub(old_hook_n);
        for line in existing.lines().skip(6) {
            if line.trim().is_empty() {
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            let need = base_n + old.optional_width() + old_extra_n;
            if toks.len() != need {
                return Err(format!(
                    "rewrite {}: expected {need} columns, got {}",
                    self.path.display(),
                    toks.len()
                ));
            }
            let mut idx = 0usize;
            for tok in &toks[..base_n] {
                push_history_cell(&mut out, tok);
                idx += 1;
            }
            HistorySchema::copy_slots(
                old, new_schema, &toks, &mut idx, &mut out,
            );
            if old_extra_n > 0 {
                for tok in &toks[toks.len() - old_extra_n..] {
                    push_history_cell(&mut out, tok);
                }
            }
            for _ in 0..new_hook_pad {
                push_history_cell(&mut out, "NaN");
            }
            out.push('\n');
        }
        let tmp = self.path.with_extension("data.tmp");
        std::fs::write(&tmp, out.as_bytes())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &self.path)
            .map_err(|e| format!("rename {}: {e}", self.path.display()))?;
        let file = std::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .map_err(|e| format!("reopen {}: {e}", self.path.display()))?;
        self.writer = Some(std::io::BufWriter::new(file));
        self.schema = new_schema;
        Ok(())
    }

    /// Appends `row` (writing the exact six-line MESA header before row 0)
    /// and flushes immediately on rows 0 and 1 or once `flush_interval` has
    /// elapsed. If a later row introduces optional trailing columns absent
    /// from earlier rows, rewrites the header and pads earlier rows with
    /// `NaN` so every row matches the header column count.
    ///
    /// # Errors
    /// Returns the I/O error immediately on the first failed create, write,
    /// rewrite, or flush so callers can abort without running on a full disk.
    pub fn write_row(
        &mut self,
        row: &spyres_next_star::run::HistoryRow,
    ) -> Result<(), String> {
        self.write_row_with_extra(row, &[])
    }

    /// As [`Self::write_row`], appending `extra` trailing values matching
    /// [`Self::set_extra_columns`].
    ///
    /// # Errors
    /// Returns the I/O error immediately on the first failed create, write,
    /// rewrite, or flush so callers can abort without running on a full disk.
    pub fn write_row_with_extra(
        &mut self,
        row: &spyres_next_star::run::HistoryRow,
        extra: &[f64],
    ) -> Result<(), String> {
        self.write_row_with_extras(row, extra, &[])
    }

    /// As [`Self::write_row_with_extra`], also appending hook-supplied
    /// `(name, value)` pairs; newly appearing names rewrite the header and
    /// pad earlier rows with `NaN`.
    ///
    /// # Errors
    /// Returns the I/O error immediately on the first failed create, write,
    /// rewrite, or flush so callers can abort without running on a full disk.
    pub fn write_row_with_extras(
        &mut self,
        row: &spyres_next_star::run::HistoryRow,
        extra: &[f64],
        hook_extra: &[(&'static str, f64)],
    ) -> Result<(), String> {
        use std::io::Write as _;
        if let Some(e) = &self.err {
            return Err(e.clone());
        }
        let rs = HistorySchema::of_row(row);
        let old_hook_n = self.hook_cols.len();
        for &(name, _) in hook_extra {
            if !self.hook_cols.contains(&name) {
                self.hook_cols.push(name);
            }
        }
        if self.writer.is_none() {
            match std::fs::File::create(&self.path) {
                Ok(file) => {
                    let mut w = std::io::BufWriter::new(file);
                    let hdr_refs: Vec<(&str, String)> = self
                        .header
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.clone()))
                        .collect();
                    let hdr = self.append_extra_header(render_history_header(
                        &hdr_refs,
                        Some(row),
                    ));
                    if let Err(e) = w.write_all(hdr.as_bytes()) {
                        let msg = format!("write {}: {e}", self.path.display());
                        self.err = Some(msg.clone());
                        return Err(msg);
                    }
                    self.writer = Some(w);
                    self.schema = rs;
                }
                Err(e) => {
                    let msg = format!("create {}: {e}", self.path.display());
                    self.err = Some(msg.clone());
                    return Err(msg);
                }
            }
        }
        let new_schema = self.schema.union(rs);
        let row_norm = normalize_history_row(row, new_schema);
        if new_schema != self.schema || self.hook_cols.len() != old_hook_n {
            if let Err(e) =
                self.rewrite_with_schema(new_schema, old_hook_n, &row_norm)
            {
                self.err = Some(e.clone());
                return Err(e);
            }
        }
        if let Some(w) = self.writer.as_mut() {
            let mut line = render_history_row(&row_norm);
            if !self.extra_cols.is_empty() || !self.hook_cols.is_empty() {
                line.pop();
                for i in 0..self.extra_cols.len() {
                    let v = extra.get(i).copied().unwrap_or(f64::NAN);
                    push_history_cell(&mut line, &format!("{v:.16e}"));
                }
                for &name in &self.hook_cols {
                    let v = hook_extra
                        .iter()
                        .find_map(|&(k, val)| (k == name).then_some(val))
                        .unwrap_or(f64::NAN);
                    push_history_cell(&mut line, &format!("{v:.16e}"));
                }
                line.push('\n');
            }
            if let Err(e) = w.write_all(line.as_bytes()) {
                let msg = format!("write {}: {e}", self.path.display());
                self.err = Some(msg.clone());
                return Err(msg);
            }
            self.rows += 1;
            if self.rows <= 2
                || self.last_flush.elapsed() >= self.flush_interval
            {
                if let Err(e) = w.flush() {
                    let msg = format!("flush {}: {e}", self.path.display());
                    self.err = Some(msg.clone());
                    return Err(msg);
                }
                self.last_flush = std::time::Instant::now();
            }
        }
        Ok(())
    }

    /// Flushes any buffered bytes and surfaces deferred I/O errors.
    ///
    /// # Errors
    /// Returns the first deferred create/write/flush error.
    pub fn finish(&mut self) -> Result<(), String> {
        use std::io::Write as _;
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        if let Some(w) = self.writer.as_mut() {
            w.flush()
                .map_err(|e| format!("flush {}: {e}", self.path.display()))?;
        }
        Ok(())
    }
}

/// The failure of a run that did not stop cleanly at a case stop, case hook,
/// or `max_steps` (including an `EngineError` even when `accepted >= 1`), or
/// that accepted no step when asked for `max_steps > 0` without a case stop
/// or case hook firing cleanly.
fn run_exit_error(
    max_steps: u64,
    accepted: usize,
    stop_kind: spyres_next_star::run::StopKind,
    stop: &str,
) -> Option<String> {
    use spyres_next_star::run::StopKind;
    match stop_kind {
        StopKind::CaseStop | StopKind::CaseHook => None,
        StopKind::External => Some(format!("stop: {stop}")),
        StopKind::StepLimit => (max_steps > 0 && accepted == 0).then(|| {
            format!("no step accepted (asked for {max_steps}); stop: {stop}")
        }),
        StopKind::NotReached
        | StopKind::EngineError
        | StopKind::OtherTermination
        | StopKind::NearZamsRotation => {
            if max_steps > 0 && accepted == 0 {
                Some(format!(
                    "no step accepted (asked for {max_steps}); stop: {stop}"
                ))
            } else {
                Some(format!("stop: {stop}"))
            }
        }
    }
}

/// Every `STAR_*` variable this binary or the library reads, with the
/// form of its value; any other name starting with `STAR_`, or a value
/// of the wrong form, is an error at start-up, so a misspelt or retired
/// switch cannot be ignored silently. `Text` values (paths, debug
/// switches) are checked where they are used.
const KNOWN_ENV: &[(&str, Form)] = &[
    ("STAR_A21_BALANCE", Form::Words(&["as-mesa", "conserving"])),
    ("STAR_ALLOW_MISSING", Form::Text),
    ("STAR_ATM_KAP_ITERATE", Form::Flag),
    ("STAR_BUDGET", Form::Flag),
    ("STAR_CACHE", Form::Real),
    ("STAR_CACHE_COMP", Form::Real),
    ("STAR_COMPOSE_AUDIT", Form::Flag),
    ("STAR_COMPOSE_AUDIT_LOG", Form::Text),
    ("STAR_COMPOSE_QUIET", Form::Real),
    ("STAR_COMPOSE_QUIET_RULE", Form::Flag),
    ("STAR_COMPOSE_STOP", Form::Real),
    ("STAR_CORE_MIXING", Form::Flag),
    ("STAR_CORE_END", Form::Flag),
    ("STAR_ENV_END", Form::Flag),
    ("STAR_CORRECTOR", Form::Flag),
    ("STAR_CORRECTOR_RESPONSE", Form::Flag),
    (
        "STAR_BURN_ROW",
        Form::Words(&["compose", "default", "mesa", "off"]),
    ),
    ("STAR_BURN_ROW_SWEEPS", Form::Count),
    ("STAR_BURN_ROW_CELL_TOL", Form::Real),
    ("STAR_BURN_ROW_L1_TOL", Form::Real),
    ("STAR_BURN_ROW_SLOPES", Form::Words(&["cell", "coupled"])),
    ("STAR_BURN_ROW_TRACE_MODEL", Form::Count),
    ("STAR_MISMATCH_GATE", Form::Real),
    ("STAR_DT_HISTORY", Form::Text),
    ("STAR_EDGE_DQ", Form::Real),
    ("STAR_EDGE_PROBE", Form::Flag),
    ("STAR_ENERGY", Form::Flag),
    ("STAR_E_START", Form::Words(&["trial", "held"])),
    ("STAR_ACCRETE_EPS_GRAV", Form::Flag),
    ("STAR_ENERGY_FORM", Form::Words(&["local", "total"])),
    ("STAR_TIME_SCHEME", Form::Words(&["be", "bdf2"])),
    (
        "STAR_TOTAL_WORK",
        Form::Words(&["end", "volume", "centred"]),
    ),
    ("STAR_TOTAL_WORK_THETA", Form::Real),
    ("STAR_SKYE_PHASE", Form::Text),
    ("STAR_FACE_LOG", Form::Flag),
    ("STAR_FAULT_EPS", Form::Real),
    ("STAR_FAULT_KINETIC", Form::Flag),
    ("STAR_FAULT_PLAN_E", Form::Real),
    ("STAR_FAULT_REMAP_T", Form::Real),
    ("STAR_GLITCHES", Form::Flag),
    ("STAR_INLISTS", Form::Text),
    ("STAR_CASE_NAME", Form::Text),
    ("STAR_START_LATE", Form::Flag),
    ("STAR_JITTER", Form::Count),
    ("STAR_KAP", Form::Words(&["fast", "frozen"])),
    ("STAR_KEEP_D", Form::Flag),
    ("STAR_BDF2", Form::Flag),
    ("STAR_TWO_STEP", Form::Flag),
    (
        "STAR_CORE_EDGE",
        Form::Words(&["0", "1", "where_it_applies"]),
    ),
    ("STAR_BDF_FLIP", Form::Real),
    ("STAR_ACCURACY", Form::Real),
    ("STAR_ACCURACY_LAYERS", Form::Real),
    ("STAR_ACCURACY_SOLVER", Form::Real),
    ("STAR_ACCURACY_STEPS", Form::Real),
    ("STAR_DYNAMICAL_DT", Form::Real),
    ("STAR_DYNAMICAL_DT_GAMMA", Form::Real),
    ("STAR_DIFF_CALLS", Form::Count),
    ("STAR_LEDOUX", Form::Text),
    ("STAR_LIVE_DANGEROUSLY", Form::Flag),
    ("STAR_REPLACEMENTS_DIR", Form::Text),
    ("STAR_REPLACEMENTS_FILE", Form::Text),
    ("STAR_SPLIT_CAPPED", Form::Words(&["refuse", "mesa"])),
    ("STAR_SPLIT_NEU", Form::Words(&["integrated", "last-eval"])),
    ("STAR_LOG_L_UPPER", Form::Real),
    ("STAR_MESA_COEFF", Form::Real),
    ("STAR_MESA_GROWTH", Form::Real),
    ("STAR_MESA_LIMITS", Form::Flag),
    ("STAR_MESH_DELTA", Form::Real),
    ("STAR_MESH_MESA", Form::Flag),
    (
        "STAR_MESH_PLANNER",
        Form::Words(&["targets", "mesa", "smooth"]),
    ),
    ("STAR_MESH_SMOOTH_CAP", Form::Real),
    ("STAR_MESH_SMOOTH_SCALE", Form::Real),
    ("STAR_MESH_NO_SPLIT_THIN", Form::Flag),
    ("STAR_TDC_HOLD", Form::Flag),
    ("STAR_MLT_ZETA_MESA", Form::Flag),
    ("STAR_MIX_CARRIES_HEAT", Form::Flag),
    ("STAR_MIX_HEAT_CHECK_HALF_E", Form::Flag),
    ("STAR_NEU_MEAN", Form::Flag),
    ("STAR_TDC_HOLD_AFTER", Form::Count),
    ("STAR_MESH_MIN_XA", Form::Real),
    ("STAR_MESH_RATIO", Form::Flag),
    ("STAR_MESH_OPS", Form::Words(&["split", "merge", "both"])),
    ("STAR_MIN_D_MIX", Form::Real),
    (
        "STAR_EVAL_BACKOFF",
        Form::Words(&["first_model", "every_retry", "off"]),
    ),
    ("STAR_NEWTON", Form::Real),
    ("STAR_NEWTON_BACKTRACK", Form::Real),
    ("STAR_NEWTON_BACKTRACK_TRACE", Form::Flag),
    ("STAR_NEWTON_SECOND_ATTEMPT", Form::Real),
    ("STAR_NEWTON_DEBUG", Form::Text),
    ("STAR_NEWTON_ROWS", Form::Flag),
    ("STAR_EARLY_FIRST_PASS", Form::Flag),
    ("STAR_ONE", Form::Flag),
    ("STAR_OVERSHOOT", Form::Text),
    ("STAR_PREDICTIVE", Form::Text),
    ("STAR_PASSES", Form::Count),
    ("STAR_PASS_TRIGGER", Form::Real),
    ("STAR_PREDICT", Form::Flag),
    ("STAR_PRELOAD", Form::Flag),
    ("STAR_PREMIX_LAZY", Form::Flag),
    ("STAR_PROFILE_INTERVAL", Form::Count),
    ("STAR_SAVE_MOD_EVERY", Form::Count),
    ("STAR_PROTECT_OUTER", Form::Count),
    ("STAR_REFINE", Form::Count),
    ("STAR_REIMERS_ETA", Form::Real),
    ("STAR_RELAX_EPS_GRAV", Form::Flag),
    (
        "STAR_REMESH_DEGENERATE",
        Form::Words(&["off", "pe", "mesa"]),
    ),
    ("STAR_REMESH_PE_CAP", Form::Real),
    ("STAR_REMESH", Form::Words(&["0", "1", "once"])),
    ("STAR_REMESH_DEBUG", Form::Text),
    (
        "STAR_REMESH_REFRESH",
        Form::Words(&["full", "exact", "held"]),
    ),
    ("STAR_RESPONSE_EST_ORDER", Form::Real),
    ("STAR_RESPONSE_PASS_ABOVE", Form::Real),
    ("STAR_RESPONSE_REGROW", Form::Real),
    ("STAR_RESPONSE_REJECT_CLIP", Form::Real),
    ("STAR_RESPONSE_REJECT_EST", Form::Real),
    ("STAR_ROW", Form::Words(&["fresh", "shifted"])),
    ("STAR_ROW_LIMIT", Form::Real),
    ("STAR_ROW_STRIDE", Form::Count),
    ("STAR_SEMICONVECTION", Form::Text),
    ("STAR_SHIFT", Form::Real),
    ("STAR_SIG_TERM_LIMIT", Form::Real),
    ("STAR_SINGLETONS", Form::Flag),
    ("STAR_SMALL_D", Form::Real),
    ("STAR_SPLIT_PARENT", Form::Flag),
    ("STAR_SPLIT_X", Form::Words(&["parent", "linear"])),
    ("STAR_SPLIT_STATE", Form::Words(&["parent", "slopes"])),
    ("STAR_ST_FOLLOW", Form::Flag),
    ("STAR_SPECIES_D", Form::Words(&["start", "follow"])),
    (
        "STAR_START",
        Form::Words(&["capture", "mod", "zams", "prems", "initial_model"]),
    ),
    ("STAR_TDC", Form::Flag),
    ("STAR_SURFACE", Form::Words(&["photosphere", "cell"])),
    ("STAR_THERMOHALINE", Form::Real),
    ("STAR_VELOCITY", Form::Flag),
    ("STAR_VETO", Form::Real),
    ("STAR_WIND_REMAP", Form::Words(&["legacy", "engine"])),
    ("STAR_WIND_RULE", Form::Words(&["thick", "three-region"])),
    ("STAR_EPS_MDOT_FACTOR", Form::Real),
];

/// Parses `STAR_SAVE_MOD_EVERY`: unset returns `Ok(None)`; `0` or non-integer
/// returns an error.
fn parse_save_mod_every(raw: Option<&str>) -> Result<Option<u64>, String> {
    let Some(s) = raw else {
        return Ok(None);
    };
    let n: u64 = s
        .parse()
        .map_err(|e| format!("STAR_SAVE_MOD_EVERY={s}: {e}"))?;
    if n == 0 {
        return Err("STAR_SAVE_MOD_EVERY: must be at least 1".into());
    }
    Ok(Some(n))
}

/// Writes `out/checkpoints/mod_<model_number>.mod`, creating `checkpoints/`
/// lazily.
fn save_checkpoint_mod(
    out: &std::path::Path,
    st: &spyres_next_engine::state::State,
    species: &Species,
    meta: &spyres_next_star::write_mod::ModMeta<'_>,
) -> Result<std::path::PathBuf, String> {
    let dir = out.join("checkpoints");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("mod_{}.mod", st.model_number));
    spyres_next_star::write_mod::write_mod_file(&path, st, species, meta)
        .map_err(|e| e.to_string())?;
    Ok(path)
}

/// One `STAR_OVERSHOOT` set (see where `main` reads it).
fn parse_overshoot_set(
    v: &str,
) -> Result<spyres_next_star::overshoot::OvershootSet, String> {
    use spyres_next_star::overshoot::{
        BdyLoc, OvershootSet, Scheme, ZoneLoc, ZoneType,
    };
    let bad = || {
        format!(
            "STAR_OVERSHOOT set {v}: use <scheme>:<zone_type>:<zone_loc>:<bdy_loc>:<f>:<f0>[:<D0>:<Delta0>]"
        )
    };
    let w: Vec<&str> = v.split(':').collect();
    if w.len() != 6 && w.len() != 8 {
        return Err(bad());
    }
    let num = |s: &str| -> Result<f64, String> {
        s.parse::<f64>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or_else(bad)
    };
    Ok(OvershootSet {
        scheme: match w[0] {
            "exponential" => Scheme::Exponential,
            "step" => Scheme::Step,
            "none" => Scheme::None,
            _ => return Err(bad()),
        },
        zone_type: match w[1] {
            "burn_H" => ZoneType::BurnH,
            "burn_He" => ZoneType::BurnHe,
            "burn_Z" => ZoneType::BurnZ,
            "nonburn" => ZoneType::Nonburn,
            "any" => ZoneType::Any,
            _ => return Err(bad()),
        },
        zone_loc: match w[2] {
            "core" => ZoneLoc::Core,
            "shell" => ZoneLoc::Shell,
            "any" => ZoneLoc::Any,
            _ => return Err(bad()),
        },
        bdy_loc: match w[3] {
            "bottom" => BdyLoc::Bottom,
            "top" => BdyLoc::Top,
            "any" => BdyLoc::Any,
            _ => return Err(bad()),
        },
        f: num(w[4])?,
        f0: num(w[5])?,
        d0: if w.len() == 8 { num(w[6])? } else { 0.0 },
        delta0: if w.len() == 8 { num(w[7])? } else { 1.0 },
    })
}

/// The form of a `STAR_*` value.
#[derive(Clone, Copy)]
enum Form {
    /// `0` or `1`.
    Flag,
    /// A real number other than NaN.
    Real,
    /// A non-negative integer.
    Count,
    /// One of the listed words.
    Words(&'static [&'static str]),
    /// Any text.
    Text,
}

/// `STAR_*` variables that override a case's physics: in a case run each
/// must be named in `STAR_ALLOW_MISSING`.
const CASE_OVERRIDES: &[&str] = &[
    "STAR_A21_BALANCE",
    "STAR_ENERGY_FORM",
    "STAR_EPS_MDOT_FACTOR",
    "STAR_TWO_STEP",
    "STAR_TIME_SCHEME",
    "STAR_TOTAL_WORK",
    "STAR_TOTAL_WORK_THETA",
    "STAR_DIFF_CALLS",
    "STAR_EARLY_FIRST_PASS",
    "STAR_SKYE_PHASE",
    "STAR_SPLIT_NEU",
    "STAR_VELOCITY",
    "STAR_GLITCHES",
    "STAR_LEDOUX",
    "STAR_LOG_L_UPPER",
    "STAR_MESA_COEFF",
    "STAR_MESA_GROWTH",
    "STAR_MESA_LIMITS",
    "STAR_MESH_DELTA",
    "STAR_MESH_MIN_XA",
    "STAR_MESH_OPS",
    "STAR_MIN_D_MIX",
    "STAR_OVERSHOOT",
    "STAR_PREDICTIVE",
    "STAR_REIMERS_ETA",
    "STAR_REMESH",
    "STAR_REMESH_PE_CAP",
    "STAR_SEMICONVECTION",
    "STAR_SIG_TERM_LIMIT",
    "STAR_SINGLETONS",
    "STAR_SMALL_D",
    "STAR_THERMOHALINE",
];

/// The run's `STAR_*` environment, read strictly: an unknown name or a
/// value that does not parse is an error naming the variable.
struct Env {
    vars: std::collections::BTreeMap<String, String>,
}

/// Result of [`prepare_run_config`]: the exact [`StarConfig`] handed to
/// `Engine::new` by `star_run` (before start-model loading), together with the
/// resolved core-edge diagnostic lines.
#[derive(Debug, Clone)]
pub struct StarRunConfigPrep {
    /// Run configuration after `core_edge_use`, `apply_env`,
    /// `resolve_core_edge`, and `extend_net`.
    pub cfg: StarConfig,
    /// Human-readable core-edge resolution note, if emitted.
    pub core_edge_use: Option<String>,
    /// Note naming predictive-mixing sets replaced by the core edge, if any.
    pub core_edge_note: Option<String>,
}

/// Identifies which of the four runner entry points is preparing a
/// [`StarConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StarRunnerKind {
    /// Single-star `case_run`.
    Case,
    /// Coupled or point-mass `binary_run`.
    Binary,
    /// Asteroseismology search or mode-check `astero_run`.
    Astero,
    /// Multi-star sequential driver `multi_stars_run`.
    MultiStar,
}

impl StarRunnerKind {
    /// Canonical runner label emitted in `run.txt`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Case => "case_run",
            Self::Binary => "binary_run",
            Self::Astero => "astero_run",
            Self::MultiStar => "multi_stars_run",
        }
    }
}

/// Output of [`apply_unified_star_defaults_pairs`] /
/// [`apply_unified_star_defaults_from_process`].
#[derive(Debug, Clone)]
pub struct AppliedStarDefaults {
    /// Resolved `core_edge` label when enabled.
    pub core_edge_use: Option<String>,
    /// Notice when `core_edge` replaces predictive mixing at an H core.
    pub core_edge_note: Option<String>,
    /// Non-identity accuracy dial report, or `None` at `(1, 1, 1)`.
    pub accuracy_report: Option<spyres_next_star::accuracy::AccuracyReport>,
    /// Formatted `run.txt` lines covering all active default and env switches.
    pub run_txt_lines: Vec<String>,
}

/// Shared `STAR_*` environment variable allowlist honored by
/// [`apply_unified_star_defaults_from_process`] across all four runners
/// (`case_run`, `binary_run`, `astero_run`, `multi_stars_run`).
///
/// Any `STAR_*` variable outside this list is rejected as unknown or ignored
/// by `binary_run` and `astero_run`. Single-star driver-only knobs live in
/// [`CASE_ONLY_STAR_ENV`]; together the two cover 100% of `KNOWN_ENV`.
pub const UNIFIED_STAR_ENV: &[&str] = &[
    "STAR_A21_BALANCE",
    "STAR_ACCRETE_EPS_GRAV",
    "STAR_ACCURACY",
    "STAR_ACCURACY_LAYERS",
    "STAR_ACCURACY_SOLVER",
    "STAR_ACCURACY_STEPS",
    "STAR_ALLOW_MISSING",
    "STAR_ATM_KAP_ITERATE",
    "STAR_BDF2",
    "STAR_TWO_STEP",
    "STAR_BDF_FLIP",
    "STAR_BURN_ROW",
    "STAR_BURN_ROW_CELL_TOL",
    "STAR_BURN_ROW_L1_TOL",
    "STAR_BURN_ROW_SLOPES",
    "STAR_BURN_ROW_SWEEPS",
    "STAR_CACHE",
    "STAR_CACHE_COMP",
    "STAR_CASE_NAME",
    "STAR_COMPOSE_AUDIT",
    "STAR_COMPOSE_QUIET",
    "STAR_COMPOSE_QUIET_RULE",
    "STAR_COMPOSE_STOP",
    "STAR_CORE_EDGE",
    "STAR_CORE_MIXING",
    "STAR_CORRECTOR",
    "STAR_CORRECTOR_RESPONSE",
    "STAR_DYNAMICAL_DT",
    "STAR_DYNAMICAL_DT_GAMMA",
    "STAR_EDGE_DQ",
    "STAR_ENERGY_FORM",
    "STAR_EPS_MDOT_FACTOR",
    "STAR_EVAL_BACKOFF",
    "STAR_E_START",
    "STAR_GLITCHES",
    "STAR_KAP",
    "STAR_KEEP_D",
    "STAR_LEDOUX",
    "STAR_LIVE_DANGEROUSLY",
    "STAR_LOG_L_UPPER",
    "STAR_MESA_COEFF",
    "STAR_MESA_GROWTH",
    "STAR_MESA_LIMITS",
    "STAR_MESH_DELTA",
    "STAR_MESH_MESA",
    "STAR_MESH_MIN_XA",
    "STAR_MESH_NO_SPLIT_THIN",
    "STAR_MESH_OPS",
    "STAR_MESH_PLANNER",
    "STAR_MESH_RATIO",
    "STAR_MESH_SMOOTH_CAP",
    "STAR_MESH_SMOOTH_SCALE",
    "STAR_MIN_D_MIX",
    "STAR_MISMATCH_GATE",
    "STAR_MIX_CARRIES_HEAT",
    "STAR_MIX_HEAT_CHECK_HALF_E",
    "STAR_NEU_MEAN",
    "STAR_MLT_ZETA_MESA",
    "STAR_NEWTON",
    "STAR_NEWTON_BACKTRACK",
    "STAR_NEWTON_BACKTRACK_TRACE",
    "STAR_NEWTON_ROWS",
    "STAR_NEWTON_SECOND_ATTEMPT",
    "STAR_EARLY_FIRST_PASS",
    "STAR_ONE",
    "STAR_OVERSHOOT",
    "STAR_PASSES",
    "STAR_PASS_TRIGGER",
    "STAR_PREDICT",
    "STAR_PREDICTIVE",
    "STAR_PREMIX_LAZY",
    "STAR_PROTECT_OUTER",
    "STAR_REFINE",
    "STAR_REIMERS_ETA",
    "STAR_RELAX_EPS_GRAV",
    "STAR_REMESH",
    "STAR_REMESH_DEGENERATE",
    "STAR_REMESH_PE_CAP",
    "STAR_REMESH_REFRESH",
    "STAR_REPLACEMENTS_DIR",
    "STAR_REPLACEMENTS_FILE",
    "STAR_RESPONSE_EST_ORDER",
    "STAR_RESPONSE_PASS_ABOVE",
    "STAR_RESPONSE_REGROW",
    "STAR_RESPONSE_REJECT_CLIP",
    "STAR_RESPONSE_REJECT_EST",
    "STAR_ROW",
    "STAR_ROW_LIMIT",
    "STAR_ROW_STRIDE",
    "STAR_SEMICONVECTION",
    "STAR_SHIFT",
    "STAR_SINGLETONS",
    "STAR_SKYE_PHASE",
    "STAR_SMALL_D",
    "STAR_SPECIES_D",
    "STAR_SPLIT_CAPPED",
    "STAR_SPLIT_NEU",
    "STAR_SPLIT_PARENT",
    "STAR_SPLIT_STATE",
    "STAR_SPLIT_X",
    "STAR_ST_FOLLOW",
    "STAR_SURFACE",
    "STAR_TDC",
    "STAR_TDC_HOLD",
    "STAR_TDC_HOLD_AFTER",
    "STAR_THERMOHALINE",
    "STAR_TIME_SCHEME",
    "STAR_TOTAL_WORK",
    "STAR_TOTAL_WORK_THETA",
    "STAR_VELOCITY",
    "STAR_VETO",
    "STAR_WIND_REMAP",
    "STAR_WIND_RULE",
];

/// `STAR_*` driver/debug switches read only by `case_run` / `multi_stars_run`.
pub const CASE_ONLY_STAR_ENV: &[&str] = &[
    "STAR_BUDGET",
    "STAR_BURN_ROW_TRACE_MODEL",
    "STAR_COMPOSE_AUDIT_LOG",
    "STAR_CORE_END",
    "STAR_DIFF_CALLS",
    "STAR_DT_HISTORY",
    "STAR_EDGE_PROBE",
    "STAR_ENERGY",
    "STAR_ENV_END",
    "STAR_FACE_LOG",
    "STAR_FAULT_EPS",
    "STAR_FAULT_KINETIC",
    "STAR_FAULT_PLAN_E",
    "STAR_FAULT_REMAP_T",
    "STAR_INLISTS",
    "STAR_JITTER",
    "STAR_NEWTON_DEBUG",
    "STAR_PRELOAD",
    "STAR_PROFILE_INTERVAL",
    "STAR_REMESH_DEBUG",
    "STAR_SAVE_MOD_EVERY",
    "STAR_SIG_TERM_LIMIT",
    "STAR_START",
    "STAR_START_LATE",
];

/// Formats the canonical `run.txt` switch lines shared across all runners.
#[must_use]
pub fn format_unified_star_run_txt_lines(
    runner: StarRunnerKind,
    cfg: &StarConfig,
    core_edge_use: Option<&str>,
    accuracy_report: Option<&spyres_next_star::accuracy::AccuracyReport>,
) -> Vec<String> {
    let mut lines = vec![
        format!("defaults: unified (runner = {})", runner.label()),
        format_default_candidate_settings(cfg),
        format_mesh_planner_settings(cfg),
        format_mix_carries_heat_settings(cfg),
        format_neu_mean_settings(cfg),
        format_species_d_settings(cfg),
        format!("bdf2_burn: {}", cfg.bdf2_burn),
    ];
    if let Some(ce) = core_edge_use {
        lines.push(format!("core_edge: {ce}"));
    } else {
        lines.push("core_edge: off".to_owned());
    }
    if let Some(rep) = accuracy_report {
        for l in
            format_accuracy_run_lines(rep, cfg.amr.use_split_merge_amr).lines()
        {
            lines.push(l.to_owned());
        }
    }
    lines
}

/// Applies the single canonical set of engine defaults and `STAR_*` env
/// overrides used by all four runners (`case_run`, `binary_run`, `astero_run`,
/// `multi_stars_run`).
///
/// Sets `cfg.core_edge_use = WhereItApplies` once at the top (so
/// `resolve_core_edge` enables `bdf2_burn = true` only where the core edge
/// applies), lets `STAR_BDF2` / `STAR_CORE_EDGE` override inside `apply_env`,
/// validates unknown/ignored `STAR_*` keys, and applies accuracy scaling when
/// `apply_accuracy` is `true` (refusing non-identity accuracy in
/// [`StarRunnerKind::Binary`]).
///
/// # Errors
/// Returns an error on unknown/ignored `STAR_*` keys, invalid values,
/// `STAR_BDF2=0` conflicting with `core_edge`, or non-identity accuracy in
/// `binary_run`.
pub fn apply_unified_star_defaults_pairs(
    case: Option<&mut CaseConfig>,
    pairs: &[(&str, &str)],
    cfg: &mut StarConfig,
    runner: StarRunnerKind,
    apply_accuracy: bool,
) -> Result<AppliedStarDefaults, Box<dyn std::error::Error>> {
    if !matches!(runner, StarRunnerKind::Case) {
        reject_unread_star_env_in(
            pairs.iter().map(|(k, _)| *k),
            UNIFIED_STAR_ENV,
        )?;
    }
    let env = Env::from_pairs(pairs)?;
    let (core_edge_use, core_edge_note) =
        apply_unified_star_defaults_env(case, &env, cfg)?;
    let accuracy_report = if apply_accuracy {
        match runner {
            StarRunnerKind::Binary => {
                let acc_pairs: Vec<(&str, &str)> = pairs
                    .iter()
                    .copied()
                    .filter(|(k, _)| ACCURACY_STAR_ENV.contains(k))
                    .collect();
                let (primary, factors) = parse_accuracy_env_pairs(&acc_pairs)?;
                if !factors.is_identity() {
                    return Err(format!(
                        "accuracy dial (A={} steps={} layers={} solver={}) is \
                         refused in binary_run until binary limits (fr, fj, \
                         fm, fe, hard limits, pair growth) are scaled",
                        primary.factor(),
                        factors.steps.factor(),
                        factors.layers.factor(),
                        factors.solver.factor(),
                    )
                    .into());
                }
                None
            }
            StarRunnerKind::Case
            | StarRunnerKind::Astero
            | StarRunnerKind::MultiStar => {
                let acc_pairs: Vec<(&str, &str)> = pairs
                    .iter()
                    .copied()
                    .filter(|(k, _)| ACCURACY_STAR_ENV.contains(k))
                    .collect();
                apply_accuracy_env_pairs(&acc_pairs, cfg)?
            }
        }
    } else {
        None
    };
    let run_txt_lines = format_unified_star_run_txt_lines(
        runner,
        cfg,
        core_edge_use.as_deref(),
        accuracy_report.as_ref(),
    );
    Ok(AppliedStarDefaults {
        core_edge_use,
        core_edge_note,
        accuracy_report,
        run_txt_lines,
    })
}

/// Reads all `STAR_*` variables from the process environment as owned
/// `(key, value)` pairs.
///
/// # Errors
/// Returns an error if any `STAR_*` variable's value is not valid UTF-8.
pub fn process_star_env_pairs() -> Result<Vec<(String, String)>, String> {
    let mut owned: Vec<(String, String)> = Vec::new();
    for (k, v) in std::env::vars_os() {
        let Some(k) = k.to_str() else { continue };
        if !k.starts_with("STAR_") {
            continue;
        }
        let v = v
            .into_string()
            .map_err(|_| format!("{k}: value is not UTF-8"))?;
        owned.push((k.to_owned(), v));
    }
    Ok(owned)
}

/// Reads all `STAR_*` variables from the process environment and applies
/// [`apply_unified_star_defaults_pairs`].
///
/// # Errors
/// Propagates non-UTF-8 env vars and errors from
/// [`apply_unified_star_defaults_pairs`].
pub fn apply_unified_star_defaults_from_process(
    case: Option<&mut CaseConfig>,
    cfg: &mut StarConfig,
    runner: StarRunnerKind,
    apply_accuracy: bool,
) -> Result<AppliedStarDefaults, Box<dyn std::error::Error>> {
    let owned = process_star_env_pairs()?;
    let pairs: Vec<(&str, &str)> = owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    apply_unified_star_defaults_pairs(case, &pairs, cfg, runner, apply_accuracy)
}

fn apply_unified_star_defaults_env(
    case: Option<&mut CaseConfig>,
    env: &Env,
    cfg: &mut StarConfig,
) -> Result<(Option<String>, Option<String>), Box<dyn std::error::Error>> {
    cfg.core_edge_use = spyres_next_star::recipe::CoreEdgeUse::WhereItApplies;
    let explicit_bdf2_off =
        env.vars.contains_key("STAR_BDF2") && !env.flag("STAR_BDF2", true)?;
    apply_env(env, cfg)?;
    let mix_pairs: Vec<(&str, &str)> = MIX_HEAT_STAR_ENV
        .iter()
        .filter_map(|&k| env.vars.get(k).map(|v| (k, v.as_str())))
        .collect();
    if !mix_pairs.is_empty() {
        apply_mix_carries_heat_env_pairs(&mix_pairs, cfg)?;
    }
    if let Some(raw) = env.vars.get("STAR_SPECIES_D") {
        apply_species_d_env_pairs(&[("STAR_SPECIES_D", raw.as_str())], cfg)?;
    }
    let core_edge_use = cfg.resolve_core_edge();
    if explicit_bdf2_off && cfg.bdf2_burn_core_h {
        return Err("STAR_BDF2=0 conflicts with STAR_TWO_STEP=1".into());
    }
    let core_edge_use = match (core_edge_use, cfg.resolve_bdf2_core_h()) {
        (Some(e), Some(b)) => Some(format!("{e}\n{b}")),
        (e, b) => e.or(b),
    };
    if cfg.bdf2_fuel_heat && !cfg.bdf2_burn_core_h {
        // The heat half alone would leave the books open.
        return Err(format!(
            "STAR_TWO_STEP=1: {}",
            core_edge_use.unwrap_or_default()
        )
        .into());
    }
    if explicit_bdf2_off && (cfg.core_edge || cfg.core_edge_guard.is_some()) {
        return Err(
            "STAR_BDF2=0 conflicts with core_edge (enabled by default or \
             via STAR_CORE_EDGE); unset STAR_BDF2 or pass STAR_CORE_EDGE=0"
                .into(),
        );
    }
    let replaced = cfg.predictive_sets_replaced();
    let core_edge_note = match case {
        Some(c) => c.report.core_edge_replaces(&replaced),
        None if replaced.is_empty() => None,
        None => Some(
            "core edge replaces predictive mixing at a hydrogen core".into(),
        ),
    };
    Ok((core_edge_use, core_edge_note))
}

fn apply_run_start_config(
    case: Option<&mut CaseConfig>,
    env: &Env,
    cfg: &mut StarConfig,
) -> Result<(Option<String>, Option<String>), Box<dyn std::error::Error>> {
    apply_unified_star_defaults_env(case, env, cfg)
}

/// Emits one summary `WARNING [CFG_UNRECEIPTED_SETTING]` line to `stderr`
/// (each individual setting is recorded in `run.txt`).
fn emit_unreceipted_warnings_stderr(report: &crate::intake::Report) {
    if let Some(summary) = report.format_unreceipted_summary() {
        eprintln!("{summary}");
    }
}

/// Appends per-setting `WARNING [CFG_UNRECEIPTED_SETTING]` lines to `out`
/// (`run.txt`).
fn write_unreceipted_warnings(
    out: &mut impl std::fmt::Write,
    report: &crate::intake::Report,
) {
    for w in report.format_unreceipted_warnings() {
        let _ = writeln!(out, "{w}");
    }
}

/// Formats `WARNING [CFG_SHORTCUT_USER_SET]` lines for every user-set
/// (`source != "default"`) [`crate::intake::Class::Shortcut`] entry.
#[must_use]
pub fn user_set_shortcuts(report: &crate::intake::Report) -> Vec<String> {
    report
        .lines
        .iter()
        .filter_map(|l| match &l.class {
            crate::intake::Class::Shortcut(why) if l.source != "default" => {
                Some(format!(
                    "WARNING [CFG_SHORTCUT_USER_SET] &{} {} = {} ({}): {why}",
                    l.group, l.name, l.value, l.source
                ))
            }
            _ => None,
        })
        .collect()
}

/// Formats the one-line summary of user-set shortcuts for `stderr` and
/// `run.txt`, or `None` when none were set by the user.
#[must_use]
pub fn format_user_set_shortcut_summary(
    report: &crate::intake::Report,
) -> Option<String> {
    let names: Vec<String> = report
        .lines
        .iter()
        .filter_map(|l| {
            matches!(l.class, crate::intake::Class::Shortcut(_))
                .then_some(())
                .filter(|_| l.source != "default")
                .map(|_| format!("{}:{}", l.group, l.name))
        })
        .collect();
    if names.is_empty() {
        None
    } else {
        Some(format!(
            "shortcuts (user-set): {} ({})",
            names.len(),
            names.join(", ")
        ))
    }
}

/// Applies `multi_stars_run`'s configuration preparation steps (`UNIFIED_STAR_ENV`
/// check, [`apply_unified_star_defaults_pairs`] with
/// [`StarRunnerKind::MultiStar`], and `extend_net`) to `case`.
///
/// # Errors
/// Propagates unknown/malformed `STAR_*` overrides, validation errors, or
/// malformed `auto_extend_net` settings.
pub fn prepare_multi_star_config(
    case: &mut CaseConfig,
    env_vars: &[(&str, &str)],
    saved_initial_z: f64,
) -> Result<StarRunConfigPrep, Box<dyn std::error::Error>> {
    let mut cfg = case.config.clone();
    let applied = apply_unified_star_defaults_pairs(
        Some(case),
        env_vars,
        &mut cfg,
        StarRunnerKind::MultiStar,
        true,
    )?;
    cfg.extend_net = case.extend_net(saved_initial_z)?;
    Ok(StarRunConfigPrep {
        cfg,
        core_edge_use: applied.core_edge_use,
        core_edge_note: applied.core_edge_note,
    })
}

/// Applies `star_run`'s config-preparation steps (`core_edge_use`,
/// `apply_env`, `resolve_core_edge`, and `extend_net`) to `case`, returning
/// the exact [`StarConfig`] handed to `Engine::new` without loading a start
/// model or running the solver.
///
/// # Errors
/// Propagates unknown/malformed `STAR_*` overrides, `apply_env` errors, or
/// malformed `auto_extend_net` settings.
pub fn prepare_run_config(
    case: &mut CaseConfig,
    env_vars: &[(&str, &str)],
    saved_initial_z: f64,
) -> Result<StarRunConfigPrep, Box<dyn std::error::Error>> {
    let mut cfg = case.config.clone();
    let applied = apply_unified_star_defaults_pairs(
        Some(case),
        env_vars,
        &mut cfg,
        StarRunnerKind::Case,
        true,
    )?;
    cfg.extend_net = case.extend_net(saved_initial_z)?;
    Ok(StarRunConfigPrep {
        cfg,
        core_edge_use: applied.core_edge_use,
        core_edge_note: applied.core_edge_note,
    })
}

impl Env {
    /// Collects every `STAR_*` variable; errors on an unknown name or a
    /// value that is not UTF-8.
    fn new() -> Result<Self, String> {
        let mut pairs = Vec::new();
        for (k, v) in std::env::vars_os() {
            let Some(k) = k.to_str() else { continue };
            if !k.starts_with("STAR_") {
                continue;
            }
            let v = v
                .into_string()
                .map_err(|_| format!("{k}: value is not UTF-8"))?;
            pairs.push((k.to_owned(), v));
        }
        Self::from_owned_pairs(pairs)
    }

    /// Builds an [`Env`] from explicit `(key, value)` pairs using the same
    /// strict `KNOWN_ENV` validation as [`Self::new`].
    fn from_pairs(pairs: &[(&str, &str)]) -> Result<Self, String> {
        Self::from_owned_pairs(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
        )
    }

    fn from_owned_pairs(pairs: Vec<(String, String)>) -> Result<Self, String> {
        let mut vars = std::collections::BTreeMap::new();
        for (k, v) in pairs {
            if !k.starts_with("STAR_") {
                continue;
            }
            let Some(&(_, form)) = KNOWN_ENV.iter().find(|(n, _)| *n == k)
            else {
                let known: Vec<&str> =
                    KNOWN_ENV.iter().map(|(n, _)| *n).collect();
                return Err(format!(
                    "{k}: unknown STAR_ variable (known: {})",
                    known.join(", ")
                ));
            };
            vars.insert(k.clone(), v);
            let env = Self { vars };
            match form {
                Form::Flag => {
                    env.flag(&k, false)?;
                }
                Form::Real => {
                    env.f64(&k)?;
                }
                Form::Count => {
                    env.num::<u64>(&k)?;
                }
                Form::Words(w) => {
                    env.word(&k, w)?;
                }
                Form::Text => {}
            }
            vars = env.vars;
        }
        Ok(Self { vars })
    }

    /// The value as given, if set.
    fn raw(&self, k: &str) -> Option<String> {
        debug_assert!(
            KNOWN_ENV.iter().any(|(n, _)| *n == k),
            "{k} not in KNOWN_ENV"
        );
        self.vars.get(k).cloned()
    }

    /// A number of type `T`, if set.
    fn num<T: std::str::FromStr>(&self, k: &str) -> Result<Option<T>, String> {
        self.raw(k)
            .map(|v| {
                v.trim().parse::<T>().map_err(|_| {
                    format!("{k}={v}: not a {}", std::any::type_name::<T>())
                })
            })
            .transpose()
    }

    /// A real number other than NaN, if set.
    fn f64(&self, k: &str) -> Result<Option<f64>, String> {
        match self.num::<f64>(k)? {
            Some(x) if x.is_nan() => Err(format!("{k}: NaN")),
            x => Ok(x),
        }
    }

    /// `0` or `1`; `default` when unset.
    fn flag(&self, k: &str, default: bool) -> Result<bool, String> {
        match self.raw(k).as_deref() {
            None => Ok(default),
            Some("1") => Ok(true),
            Some("0") => Ok(false),
            Some(v) => Err(format!("{k}={v}: use 0 or 1")),
        }
    }

    /// One of `words`, if set.
    fn word(&self, k: &str, words: &[&str]) -> Result<Option<String>, String> {
        match self.raw(k) {
            None => Ok(None),
            Some(v) if words.contains(&v.as_str()) => Ok(Some(v)),
            Some(v) => Err(format!("{k}={v}: use one of {}", words.join(", "))),
        }
    }
}

/// The MESA limits' run-record line (`#2226`): MESA's relative energy
/// error beside its limits, reported and applied via
/// `check_rel_error_in_energy` (the limits left out
/// by decision are in the missing list).
fn write_mesa_limits(
    txt: &mut String,
    cfg: &StarConfig,
    species: &Species,
    steps: &[spyres_next_star::run::StepRecord],
    energy_limit_caps: u64,
    energy_limit_retries: u64,
) {
    // The limits not applied are listed with everything else this run
    // lacks, by `spyres_next_star::missing`.
    let c = &cfg.mesa_controls;
    // The centre limits MESA skips for this network (`net_iso == 0`).
    for (name, absent) in
        spyres_next_star::mesa_limits::skipped_for_species(species)
    {
        let _ = writeln!(
            txt,
            "mesa limits: {name} skipped, as in MESA: the network has no {}",
            absent.join(", ")
        );
    }
    // rel_E_err = |error_in_energy_conservation / total_energy_end|
    // (timestep.f90:2032), using the conservative residual `energy.1 * dt / E`
    // (and reporting luminosity-row balance `energy.0 * dt / E` separately).
    let rel: Vec<(u64, f64)> = steps
        .iter()
        .filter_map(|r| {
            let e = r.energy?.1;
            let v = (r.dt * e / r.total_energy).abs();
            v.is_finite().then_some((r.model, v))
        })
        .collect();
    let lum_bal: Vec<(u64, f64)> = steps
        .iter()
        .filter_map(|r| {
            let e = r.energy?.0;
            let v = (r.dt * e / r.total_energy).abs();
            v.is_finite().then_some((r.model, v))
        })
        .collect();
    let (soft, hard) = (
        c.limit_for_rel_error_in_energy_conservation,
        c.hard_limit_for_rel_error_in_energy_conservation,
    );
    match rel.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)) {
        Some((model, worst)) => {
            let lum_note = lum_bal
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map_or_else(String::new, |(lm, lv)| {
                    format!("; lum_bal_err largest {lv:.3e} at model {lm}")
                });
            let soft_txt = if soft > 0.0 {
                format!("{}", rel.iter().filter(|r| r.1 > soft).count())
            } else {
                "off".to_owned()
            };
            let hard_txt = if hard > 0.0 {
                format!("{}", rel.iter().filter(|r| r.1 > hard).count())
            } else {
                "off".to_owned()
            };
            let _ = writeln!(
                txt,
                "mesa limits: rel_E_err (conservative residual, applied via check_rel_error_in_energy): largest {worst:.3e} at model {model} over {} measured steps; above limit_for_rel_error_in_energy_conservation {soft:e}: {soft_txt} (caps {energy_limit_caps}); above hard_limit_for_rel_error_in_energy_conservation {hard:e}: {hard_txt} (retries {energy_limit_retries}){lum_note}",
                rel.len(),
            );
        }
        None => {
            let _ = writeln!(
                txt,
                "mesa limits: rel_E_err not measured (energy check off or no measured step)"
            );
        }
    }
    // The ratio `max_abs_rel_run_E_err` tests (`do_one_utils.f90:713`):
    // the summed |error_in_energy_conservation| of the accepted steps
    // over the last step's total energy, as `spyres_next_star::run`
    // forms it.
    let cum: f64 = steps
        .iter()
        .filter_map(|r| r.energy.map(|e| (r.dt * e.1).abs()))
        .sum();
    let limit = cfg
        .stops
        .conditions()
        .iter()
        .find(|k| k.name == "max_abs_rel_run_e_err")
        .map_or_else(|| "off".to_owned(), |k| format!("{:e}", k.limit));
    if let Some(last) = steps.last() {
        let _ = writeln!(
            txt,
            "mesa limits: max_abs_rel_run_E_err ratio at the end {:.3e} (model {}; limit {limit})",
            (cum / last.total_energy).abs(),
            last.model
        );
    }
}

/// Binding energy added to the star by a surface mass change (erg; negative
/// for mass loss). Removes the outermost `prev_mass - mass_now` grams from
/// `prev_dm` (surface-first, exact partial cell at the cut) using `prev_q`, or
/// adds `mass_now - prev_mass` grams at `accrete_q`.
fn mass_change_binding(
    prev_dm: &[f64],
    prev_q: &[f64],
    mass_now: f64,
    accrete_q: f64,
) -> f64 {
    let prev_mass: f64 = prev_dm.iter().sum();
    let dm = mass_now - prev_mass;
    if dm == 0.0 {
        return 0.0;
    }
    if dm > 0.0 {
        return dm * accrete_q;
    }
    let mut rem = -dm;
    let mut removed = 0.0;
    for (&m, &q) in prev_dm.iter().zip(prev_q) {
        if rem <= 0.0 {
            break;
        }
        let take = m.min(rem);
        removed += take * q;
        rem -= take;
    }
    -removed
}

/// MESA's `s% tau_factor` as the run stands, which `star_write_model`
/// writes when it is not 1 (`write_model.f90:150-152`): the live value
/// when the run holds one, else the surface's.
fn run_tau_factor(cfg: &spyres_next_star::StarConfig) -> f64 {
    cfg.live.as_ref().map_or_else(
        || cfg.surface.t_tau().map_or(1.0, |t| t.tau_factor),
        |l| l.get().tau_factor,
    )
}

/// Resolves the target `(net_name, net_dir, label)` for a step record with
/// `net_changed == true`: prefers `rec.new_net_name` / `rec.new_net_dir`
/// (covering both `adjust_net` and `extend_net`), falling back to
/// `cfg.extend_net`'s successor chain only when `rec.new_net_name` is `None`.
fn resolve_net_change(
    cfg: &StarConfig,
    cur_net: &str,
    new_net_name: Option<&str>,
    new_net_dir: Option<&Path>,
) -> Option<(String, Option<std::path::PathBuf>, &'static str)> {
    let ext_match = |name: &str| {
        cfg.extend_net
            .as_ref()
            .is_some_and(|ax| ax.nets.successor(cur_net) == Some(name))
    };
    if let Some(to) = new_net_name {
        let dir = new_net_dir
            .or(cfg.special_rates.dir.as_deref())
            .map(Path::to_path_buf);
        let label = if ext_match(to) {
            "auto_extend_net, run_star_support.f90:1875"
        } else {
            "adjust_net, run_star_support.f90:567-577"
        };
        return Some((to.to_owned(), dir, label));
    }
    cfg.extend_net
        .as_ref()
        .and_then(|ax| ax.nets.successor(cur_net))
        .map(|to| {
            (
                to.to_owned(),
                cfg.special_rates.dir.clone(),
                "auto_extend_net, run_star_support.f90:1875",
            )
        })
}

/// Formats a zone-by-zone profile table (`profiles/profile_<model>.tsv`).
///
/// When `eps_nuc` is present and matches `s.n_zones()`, it is written in
/// `erg g^-1 s^-1` (MESA `profile_columns.list` `eps_nuc` units) right after
/// `brunt_N2_composition_term` (when present) and before face diagnostics and
/// `j_rot`.
fn format_profile_tsv(
    s: &spyres_next_engine::state::State,
    species: &spyres_next_star::species::Species,
    brunt_n2_comp: Option<&[f64]>,
    eps_nuc: Option<&[f64]>,
    face_log_enabled: bool,
    faces: Option<&[[f64; 8]]>,
) -> String {
    let m = spyres_next_star::rotation::enclosed_masses(s);
    let n2 = brunt_n2_comp.filter(|v| v.len() == s.n_zones());
    let eps = eps_nuc.filter(|v| v.len() == s.n_zones());
    // One column per species of the network the state is on, by name
    // (the network may change during the run).
    let mut t =
        String::from("k\tm_face_g\tdm_g\tln_r\tlum\tln_t\tln_rho\th1\the4");
    for n in species.names() {
        let _ = write!(t, "\tx_{n}");
    }
    if n2.is_some() {
        t.push_str("\tbrunt_N2_composition_term");
    }
    if eps.is_some() {
        t.push_str("\teps_nuc");
    }
    if face_log_enabled {
        t.push_str("\tface: grad_rad grad_t d_mix a mixing_type D_mix grada_face gradL (last mixing call of step, nan if mesh changed)");
    }
    let j_rot = s.j_rot.as_deref().filter(|j| j.len() == s.n_zones());
    if j_rot.is_some() {
        t.push_str("\tj_rot (cm^2 s^-1, outer face)");
    }
    t.push('\n');
    for k in 0..s.n_zones() {
        let _ = writeln!(
            t,
            "{k}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}\t{:.17e}",
            m[k],
            s.dm[k],
            s.ln_r[k],
            s.lum[k],
            s.ln_t[k],
            s.ln_rho[k],
            s.x.get(species.h1, k),
            s.x.get(species.he4, k)
        );
        t.pop();
        for i in 0..s.x.n_species() {
            let _ = write!(t, "\t{:.17e}", s.x.get(i, k));
        }
        if let Some(n2_vals) = n2 {
            let _ = write!(t, "\t{:.17e}", n2_vals[k]);
        }
        if let Some(eps_vals) = eps {
            let _ = write!(t, "\t{:.17e}", eps_vals[k]);
        }
        if face_log_enabled {
            let f = faces.map_or([f64::NAN; 8], |v| v[k]);
            for x in f {
                let _ = write!(t, "\t{x:.6e}");
            }
        }
        if let Some(j) = j_rot {
            let _ = write!(t, "\t{:.17e}", j[k]);
        }
        t.push('\n');
    }
    t
}

/// Writes hook-supplied relative text files under `out`, creating parent
/// directories and rejecting empty, absolute, or parent-traversal (`..`)
/// paths.
fn write_hook_output_files(
    out: &Path,
    files: &[(String, String)],
) -> std::io::Result<()> {
    use std::path::Component;
    for (rel, content) in files {
        let rel_path = Path::new(rel);
        if rel.is_empty()
            || rel_path.is_absolute()
            || rel_path.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir
                        | Component::RootDir
                        | Component::Prefix(_)
                )
            })
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("invalid hook output relative path: {rel:?}"),
            ));
        }
        let dest = out.join(rel_path);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(dest, content)?;
    }
    Ok(())
}

/// Extracts the LINA fundamental-mode `(period_days, growth_rate)` pair from
/// `lina`, matching MESA `rsp_build.f90:234-245` (`PERS(1)/86400`, `ETO(1)`).
///
/// `growth_rate` is the dimensionless fractional amplitude growth per cycle
/// (`4 * pi * wr / wi`, positive for linearly unstable/growing modes). Returns
/// `None` when LINA did not run (for example on `RspStartMode::Load` or
/// `other_rsp_linear_analysis`).
#[must_use]
fn lina_fundamental_mode(
    lina: &spyres_next_rsp::lina::LinaOutput,
) -> Option<(f64, f64)> {
    const SEC_PER_DAY: f64 = 86_400.0;
    let period_sec = *lina.periods_sec.first()?;
    let growth_rate = *lina.growth_rates.first()?;
    Some((period_sec / SEC_PER_DAY, growth_rate))
}

/// Formats `LOGS/LINA_period_growth.data` in MESA's 3-column layout
/// (`mode_idx  period_days  growth_rate`, `rsp_build.f90:234-245`) at full
/// `f64` precision. Returns `None` when `lina` holds no modes.
#[must_use]
fn format_lina_period_growth(
    lina: &spyres_next_rsp::lina::LinaOutput,
) -> Option<String> {
    const SEC_PER_DAY: f64 = 86_400.0;
    let n = lina.periods_sec.len().min(lina.growth_rates.len());
    if n == 0 {
        return None;
    }
    let mut out = String::new();
    for (j, (&period_sec, &growth_rate)) in
        lina.periods_sec.iter().zip(&lina.growth_rates).enumerate()
    {
        let period_d = period_sec / SEC_PER_DAY;
        let _ =
            writeln!(out, "{j:>3}  {period_d:>24.16e}  {growth_rate:>24.16e}");
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{
        apply_env, format_lina_period_growth, format_profile_tsv,
        is_first_model_of_run, lina_fundamental_mode, mass_change_binding,
        run_exit_error, trace_history, write_hook_output_files, Env,
    };

    #[test]
    fn lina_output_formats_mesa_table_and_extracts_fundamental_mode() {
        const SEC_PER_DAY: f64 = 86_400.0;
        let empty = spyres_next_rsp::lina::LinaOutput {
            periods_sec: Vec::new(),
            growth_rates: Vec::new(),
            q_days: Vec::new(),
            kinetic_energies: Vec::new(),
            vel_modes: Vec::new(),
        };
        assert_eq!(lina_fundamental_mode(&empty), None);
        assert_eq!(format_lina_period_growth(&empty), None);

        // Modeled on MESA `rsp_BEP` (`f0 > 0`, overtones damped `< 0`).
        let bep = spyres_next_rsp::lina::LinaOutput {
            periods_sec: vec![
                0.634_46 * SEC_PER_DAY,
                0.454_53 * SEC_PER_DAY,
                0.335_55 * SEC_PER_DAY,
            ],
            growth_rates: vec![1.594_5e-2, -5.473_6e-2, -4.134_8e-1],
            q_days: vec![0.04, 0.03, 0.02],
            kinetic_energies: vec![1.0, 1.0, 1.0],
            vel_modes: Vec::new(),
        };
        let (p0_d, g0) = lina_fundamental_mode(&bep).expect("f0 mode");
        assert!((p0_d - 0.634_46).abs() <= 1.0e-15);
        assert!((g0 - 1.594_5e-2).abs() <= 1.0e-17);

        let table = format_lina_period_growth(&bep).expect("LINA table");
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 3);
        let expected = [
            (0_usize, 0.634_46, 1.594_5e-2),
            (1_usize, 0.454_53, -5.473_6e-2),
            (2_usize, 0.335_55, -4.134_8e-1),
        ];
        for (line, (want_idx, want_p, want_g)) in lines.iter().zip(expected) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(cols.len(), 3, "{line}");
            assert_eq!(cols[0].parse::<usize>().expect("mode idx"), want_idx);
            let got_p: f64 = cols[1].parse().expect("period_d");
            let got_g: f64 = cols[2].parse().expect("growth");
            assert!((got_p - want_p).abs() <= 1.0e-14 * want_p.abs());
            assert!((got_g - want_g).abs() <= 1.0e-14 * want_g.abs());
        }

        // Negative fundamental growth rate (damped) preserves sign cleanly.
        let damped = spyres_next_rsp::lina::LinaOutput {
            periods_sec: vec![0.056_644 * SEC_PER_DAY],
            growth_rates: vec![-1.574_7e-2],
            q_days: vec![0.04],
            kinetic_energies: vec![1.0],
            vel_modes: Vec::new(),
        };
        let (pd, gd) = lina_fundamental_mode(&damped).expect("damped f0");
        assert!((pd - 0.056_644).abs() <= 1.0e-15);
        assert!((gd + 1.574_7e-2).abs() <= 1.0e-17);
    }

    #[test]
    fn format_profile_tsv_includes_eps_nuc_in_cgs_and_locates_max_burn() {
        let species = spyres_next_star::species::Species::new(
            vec!["h1".to_owned(), "he4".to_owned()],
            vec![1.0, 4.0],
            vec![1.0, 2.0],
        )
        .expect("species");
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(2, 3);
        for k in 0..3 {
            x.set(0, k, 0.0);
            x.set(1, k, 1.0);
        }
        let state = spyres_next_engine::state::State {
            model_number: 573,
            dm: vec![1.0e28, 2.0e28, 3.0e28],
            ln_r: vec![15.0, 14.9, 14.8],
            lum: vec![1.0e38, 1.0e38, 1.0e37],
            ln_t: vec![18.0, 19.5, 18.5],
            ln_rho: vec![10.0, 13.8, 14.2],
            x,
            ..spyres_next_engine::state::State::default()
        };
        let n2 = [1.0e-6, 2.0e-6, 3.0e-6];
        let eps = [1.25e8, 4.75e15, 3.5e11];
        let tsv = format_profile_tsv(
            &state,
            &species,
            Some(&n2),
            Some(&eps),
            false,
            None,
        );
        let mut lines = tsv.lines();
        let header: Vec<&str> =
            lines.next().expect("header").split('\t').collect();
        let n2_idx = header
            .iter()
            .position(|&c| c == "brunt_N2_composition_term")
            .expect("brunt_N2_composition_term column");
        let eps_idx = header
            .iter()
            .position(|&c| c == "eps_nuc")
            .expect("eps_nuc column");
        assert_eq!(eps_idx, n2_idx + 1);
        let rows: Vec<Vec<&str>> =
            lines.map(|l| l.split('\t').collect()).collect();
        assert_eq!(rows.len(), 3);
        let parsed_eps: Vec<f64> = rows
            .iter()
            .map(|r| r[eps_idx].parse::<f64>().expect("eps_nuc float"))
            .collect();
        assert_eq!(parsed_eps, eps);
        let (k_max, _) = parsed_eps
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("max burn");
        assert_eq!(k_max, 1);

        // When eps_nuc is absent or mismatched in length, the column is omitted.
        let without =
            format_profile_tsv(&state, &species, None, None, false, None);
        assert!(!without.lines().next().expect("header").contains("eps_nuc"));
        let wrong_len = format_profile_tsv(
            &state,
            &species,
            None,
            Some(&[1.0]),
            false,
            None,
        );
        assert!(!wrong_len
            .lines()
            .next()
            .expect("header")
            .contains("eps_nuc"));
    }

    #[test]
    fn write_hook_output_files_writes_nested_and_rejects_traversal() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_hook_out_files_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let files = vec![
            (
                "gyre_modes.tsv".to_owned(),
                "model\tl\tn_pg\tfreq_hz\tperiod_s\tgrowth_hz\tgrowth_days\n"
                    .to_owned(),
            ),
            (
                "gyre_modes/model_1292.tsv".to_owned(),
                "model\tl\tn_pg\tfreq_hz\tperiod_s\tgrowth_hz\tgrowth_days\n\
                 1292\t1\t-9\t2.20000000000000000e-3\t4.54545454545454560e2\t\
                 0.00000000000000000e0\tnan\n"
                    .to_owned(),
            ),
        ];
        write_hook_output_files(&dir, &files).expect("write hook files");
        assert_eq!(
            std::fs::read_to_string(dir.join("gyre_modes.tsv"))
                .expect("read combined"),
            files[0].1
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("gyre_modes/model_1292.tsv"))
                .expect("read per-model"),
            files[1].1
        );

        for bad in ["", "../escape.tsv", "sub/../../escape.tsv", "/abs.tsv"] {
            let err = write_hook_output_files(
                &dir,
                &[(bad.to_owned(), "x".to_owned())],
            )
            .expect_err("must reject invalid relative path");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{bad}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_step_without_burning_is_a_closed_two_step_sum_and_nan_is_open() {
        use super::two_step_closed;
        assert!(two_step_closed(0.0, 0.0) && two_step_closed(2e40, 2e40));
        assert!(two_step_closed(1.0 + 1e-11, 1.0));
        assert!(!two_step_closed(1.0 + 1e-9, 1.0));
        assert!(!two_step_closed(1e30, 0.0) && !two_step_closed(0.0, 1e30));
        assert!(!two_step_closed(f64::NAN, 1.0));
        assert!(!two_step_closed(f64::NAN, f64::NAN));
    }

    #[test]
    fn star_dynamical_dt_zero_disables_cap_and_rejects_gamma_alone() {
        let mut cfg =
            spyres_next_star::recipe::StarConfig::new("basic.net", 0.02, 1.0);
        cfg.mesa_limits = true;
        cfg.dynamical_cap = Some(spyres_next_star::mesa_limits::DynamicalCap {
            factor: 3.0,
            gamma_threshold: 1.0e-3,
        });
        let env_zero = Env {
            vars: [("STAR_DYNAMICAL_DT".to_owned(), "0".to_owned())]
                .into_iter()
                .collect(),
        };
        apply_env(&env_zero, &mut cfg).expect("0 disables cap");
        assert!(cfg.dynamical_cap.is_none());

        let env_gamma_with_zero = Env {
            vars: [
                ("STAR_DYNAMICAL_DT".to_owned(), "0".to_owned()),
                ("STAR_DYNAMICAL_DT_GAMMA".to_owned(), "1e-3".to_owned()),
            ]
            .into_iter()
            .collect(),
        };
        assert!(apply_env(&env_gamma_with_zero, &mut cfg).is_err());

        let env_neg = Env {
            vars: [("STAR_DYNAMICAL_DT".to_owned(), "-1".to_owned())]
                .into_iter()
                .collect(),
        };
        assert!(apply_env(&env_neg, &mut cfg).is_err());

        let env_on = Env {
            vars: [("STAR_DYNAMICAL_DT".to_owned(), "3".to_owned())]
                .into_iter()
                .collect(),
        };
        apply_env(&env_on, &mut cfg).expect("positive enables cap");
        assert_eq!(cfg.dynamical_cap.map(|c| c.factor), Some(3.0));
    }

    #[test]
    fn known_env_is_partitioned_into_unified_and_case_only() {
        use super::{CASE_ONLY_STAR_ENV, KNOWN_ENV, UNIFIED_STAR_ENV};
        for &(k, _) in KNOWN_ENV {
            let in_u = UNIFIED_STAR_ENV.contains(&k);
            let in_c = CASE_ONLY_STAR_ENV.contains(&k);
            assert!(
                in_u ^ in_c,
                "{k} must appear in exactly one of UNIFIED_STAR_ENV ({in_u}) \
                 or CASE_ONLY_STAR_ENV ({in_c})"
            );
        }
        for &k in UNIFIED_STAR_ENV {
            assert!(
                KNOWN_ENV.iter().any(|(n, _)| *n == k),
                "UNIFIED_STAR_ENV key {k} missing from KNOWN_ENV"
            );
        }
        for &k in CASE_ONLY_STAR_ENV {
            assert!(
                KNOWN_ENV.iter().any(|(n, _)| *n == k),
                "CASE_ONLY_STAR_ENV key {k} missing from KNOWN_ENV"
            );
        }
    }

    #[test]
    fn unified_defaults_enable_bdf2_and_core_edge_and_reject_unknown_env() {
        use super::{apply_unified_star_defaults_pairs, StarRunnerKind};
        use spyres_next_star::recipe::{CoreEdgeUse, StarConfig};

        for kind in [
            StarRunnerKind::Case,
            StarRunnerKind::Binary,
            StarRunnerKind::Astero,
            StarRunnerKind::MultiStar,
        ] {
            let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
            let applied = apply_unified_star_defaults_pairs(
                None,
                &[],
                &mut cfg,
                kind,
                true,
            )
            .expect("empty env succeeds");
            assert!(cfg.bdf2_burn, "{kind:?} must default bdf2_burn=true");
            assert_eq!(
                cfg.core_edge_use,
                CoreEdgeUse::WhereItApplies,
                "{kind:?} must default core_edge_use=WhereItApplies"
            );
            assert!(cfg.core_edge, "{kind:?} must resolve core_edge=true");
            assert!(
                applied.run_txt_lines.iter().any(|l| l == "bdf2_burn: true"),
                "{kind:?} missing bdf2_burn line"
            );
            let err = apply_unified_star_defaults_pairs(
                None,
                &[("STAR_NOT_A_REAL_SWITCH", "1")],
                &mut cfg,
                kind,
                true,
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("STAR_NOT_A_REAL_SWITCH"),
                "{kind:?} err={err}"
            );
        }

        // Case-only switch must be rejected by Binary, Astero, and MultiStar.
        for kind in [
            StarRunnerKind::Binary,
            StarRunnerKind::Astero,
            StarRunnerKind::MultiStar,
        ] {
            let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
            let err = apply_unified_star_defaults_pairs(
                None,
                &[("STAR_PROFILE_INTERVAL", "10")],
                &mut cfg,
                kind,
                true,
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("STAR_PROFILE_INTERVAL"),
                "{kind:?} err={err}"
            );
        }
    }

    #[test]
    fn unified_defaults_leave_bdf2_off_when_core_edge_unsupported() {
        use super::{apply_unified_star_defaults_pairs, StarRunnerKind};
        use spyres_next_star::recipe::{CoreEdgeUse, StarConfig};
        use spyres_next_star::rotation::StructureRotation;
        use spyres_next_star::rotation_mass::JLostControls;

        for kind in [
            StarRunnerKind::Case,
            StarRunnerKind::Binary,
            StarRunnerKind::Astero,
            StarRunnerKind::MultiStar,
        ] {
            let mut cfg = StarConfig {
                rotation: Some((
                    StructureRotation::default(),
                    JLostControls::default(),
                )),
                ..StarConfig::new("basic.net", 0.02, 2.0)
            };
            let applied = apply_unified_star_defaults_pairs(
                None,
                &[],
                &mut cfg,
                kind,
                true,
            )
            .expect("unsupported core edge must still succeed");
            assert!(
                !cfg.bdf2_burn,
                "{kind:?} must leave bdf2_burn=false when core_edge is unsupported"
            );
            assert!(
                !cfg.core_edge,
                "{kind:?} must leave core_edge=false when unsupported"
            );
            assert_eq!(
                cfg.core_edge_use,
                CoreEdgeUse::Off,
                "{kind:?} must resolve core_edge_use=Off when unsupported"
            );
            assert!(
                applied
                    .core_edge_use
                    .as_deref()
                    .is_some_and(|s| s.contains("rotation")),
                "{kind:?} missing rotation reason: {:?}",
                applied.core_edge_use
            );

            // When core edge is supported, both turn on.
            let mut supported = StarConfig::new("basic.net", 0.02, 2.0);
            apply_unified_star_defaults_pairs(
                None,
                &[],
                &mut supported,
                kind,
                true,
            )
            .expect("supported config succeeds");
            assert!(supported.bdf2_burn, "{kind:?} expected bdf2_burn=true");
            assert!(supported.core_edge, "{kind:?} expected core_edge=true");
        }
    }

    #[test]
    fn unified_defaults_op_split_burn_builds_components_without_panic() {
        use super::{apply_unified_star_defaults_pairs, StarRunnerKind};
        use spyres_next_net::split_burn::{NeuLoss, SplitBurnControls};
        use spyres_next_star::opsplit::OpSplitSettings;
        use spyres_next_star::recipe::{CoreEdgeUse, StarConfig};

        let op_split = OpSplitSettings {
            min_t: 1.0e9,
            burn: SplitBurnControls {
                eps: 1.0e-5,
                odescal: 1.0e-5,
                max_steps: 250,
            },
            neu: NeuLoss::Integrated {
                norm_fraction: None,
            },
            mesa_fallback: true,
        };
        for kind in [
            StarRunnerKind::Case,
            StarRunnerKind::Binary,
            StarRunnerKind::Astero,
            StarRunnerKind::MultiStar,
        ] {
            let mut cfg = StarConfig {
                op_split: Some(op_split),
                op_split_burn_min_t: Some(1.0e9),
                ..StarConfig::new("basic.net", 0.02, 2.0)
            };
            let applied = apply_unified_star_defaults_pairs(
                None,
                &[],
                &mut cfg,
                kind,
                true,
            )
            .expect("op_split config succeeds under unified defaults");
            assert!(
                !cfg.bdf2_burn,
                "{kind:?} must leave bdf2_burn=false with op_split_burn"
            );
            assert_eq!(
                cfg.core_edge_use,
                CoreEdgeUse::Off,
                "{kind:?} must leave core_edge_use=Off with op_split_burn"
            );
            assert!(
                applied
                    .core_edge_use
                    .as_deref()
                    .is_some_and(|s| s.contains("op_split_burn")),
                "{kind:?} missing op_split_burn reason: {:?}",
                applied.core_edge_use
            );
            let micro = spyres_next_star::run::Micro::new(&cfg)
                .expect("micro for op_split_burn components test");
            let _ = cfg.components(micro.eos, micro.kap, micro.net);
        }
    }

    #[test]
    fn reject_unread_star_env_rejects_unknown_star_var_naming_it() {
        use super::reject_unread_star_env_in;
        let allowed = ["STAR_BURN_ROW", "STAR_BURN_ROW_SLOPES"];
        assert!(reject_unread_star_env_in(
            ["PATH", "STAR_BURN_ROW", "STAR_BURN_ROW_SLOPES"],
            &allowed
        )
        .is_ok());
        let err =
            reject_unread_star_env_in(["STAR_BURN_ROW", "STAR_FOO"], &allowed)
                .expect_err("STAR_FOO must be rejected");
        assert!(err.contains("STAR_FOO"), "err={err}");
    }

    #[test]
    fn apply_default_candidate_env_pairs_keeps_defaults_and_applies_switches() {
        use super::{
            apply_default_candidate_env_pairs,
            format_default_candidate_settings,
        };
        use spyres_next_star::recipe::StarConfig;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.enable_mesa_defaults();
        let before = format_default_candidate_settings(&cfg);
        apply_default_candidate_env_pairs(&[], &mut cfg)
            .expect("empty env is a no-op");
        assert_eq!(format_default_candidate_settings(&cfg), before);
        assert!(cfg.burn_row_compose);
        assert!(cfg.burn_row_coupled);
        assert_eq!(cfg.dynamical_cap.map(|c| c.factor), Some(3.0));

        // Explicit opt-outs disable each switch individually.
        apply_default_candidate_env_pairs(
            &[("STAR_BURN_ROW_SLOPES", "cell"), ("STAR_DYNAMICAL_DT", "0")],
            &mut cfg,
        )
        .expect("opt-outs apply cleanly");
        assert!(cfg.burn_row_compose);
        assert!(!cfg.burn_row_coupled);
        assert!(cfg.dynamical_cap.is_none());

        apply_default_candidate_env_pairs(
            &[("STAR_BURN_ROW", "off")],
            &mut cfg,
        )
        .expect("burn row off applies cleanly");
        assert!(!cfg.burn_row_compose);
        assert!(!cfg.burn_row_coupled);
        assert_eq!(cfg.passes, 2);

        // Re-enabling compose turns coupled back on unless opted out.
        apply_default_candidate_env_pairs(
            &[("STAR_BURN_ROW", "compose"), ("STAR_DYNAMICAL_DT", "3")],
            &mut cfg,
        )
        .expect("re-enabling applies cleanly");
        assert!(cfg.burn_row_compose);
        assert!(cfg.burn_row_coupled);
        assert_eq!(cfg.dynamical_cap.map(|c| c.factor), Some(3.0));
        let line = format_default_candidate_settings(&cfg);
        assert!(line.contains("burn_row_compose=true"), "{line}");
        assert!(line.contains("burn_row_coupled=true"), "{line}");
        assert!(line.contains("factor: 3.0"), "{line}");
    }

    #[test]
    fn apply_mesh_planner_env_pairs_validates_and_formats() {
        use super::{
            apply_mesh_planner_env_pairs, format_mesh_planner_settings,
        };
        use spyres_next_star::recipe::StarConfig;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        apply_mesh_planner_env_pairs(&[], &mut cfg).expect("empty is no-op");
        assert!(cfg.mesh_smooth_planner);
        assert_eq!(cfg.mesh_smooth_target_ratio_cap, Some(1.25));
        assert!((cfg.mesh_smooth_delta_scale - 0.72).abs() == 0.0);

        apply_mesh_planner_env_pairs(
            &[("STAR_MESH_PLANNER", "targets")],
            &mut cfg,
        )
        .expect("targets overrides smooth default");
        assert!(!cfg.mesh_smooth_planner);
        assert!(!cfg.mesh_mesa_planner);
        assert_eq!(cfg.mesh_smooth_target_ratio_cap, None);
        assert!((cfg.mesh_smooth_delta_scale - 1.0).abs() == 0.0);

        apply_mesh_planner_env_pairs(
            &[("STAR_MESH_PLANNER", "smooth")],
            &mut cfg,
        )
        .expect("smooth alone sets built-in defaults");
        assert!(cfg.mesh_smooth_planner);
        assert!(!cfg.mesh_mesa_planner);
        assert_eq!(cfg.mesh_smooth_target_ratio_cap, Some(1.25));
        assert_eq!(cfg.mesh_smooth_delta_scale, 0.72);
        let line = format_mesh_planner_settings(&cfg);
        assert!(line.contains("smooth=true"), "{line}");
        assert!(line.contains("smooth_cap=Some(1.25)"), "{line}");
        assert!(line.contains("smooth_scale=0.72"), "{line}");

        apply_mesh_planner_env_pairs(
            &[
                ("STAR_MESH_PLANNER", "smooth"),
                ("STAR_MESH_SMOOTH_CAP", "1.5"),
                ("STAR_MESH_SMOOTH_SCALE", "0.9"),
            ],
            &mut cfg,
        )
        .expect("explicit overrides win over smooth defaults");
        assert_eq!(cfg.mesh_smooth_target_ratio_cap, Some(1.5));
        assert_eq!(cfg.mesh_smooth_delta_scale, 0.9);
        let line = format_mesh_planner_settings(&cfg);
        assert!(line.contains("smooth_cap=Some(1.5)"), "{line}");
        assert!(line.contains("smooth_scale=0.9"), "{line}");

        assert!(apply_mesh_planner_env_pairs(
            &[("STAR_MESH_PLANNER", "invalid")],
            &mut cfg
        )
        .is_err());
        assert!(apply_mesh_planner_env_pairs(
            &[("STAR_MESH_SMOOTH_CAP", "1.0")],
            &mut cfg
        )
        .is_err());
        assert!(apply_mesh_planner_env_pairs(
            &[("STAR_MESH_SMOOTH_SCALE", "0.0")],
            &mut cfg
        )
        .is_err());
    }

    #[test]
    fn apply_mix_carries_heat_env_pairs_validates_and_formats() {
        use super::{
            apply_mix_carries_heat_env_pairs, format_mix_carries_heat_settings,
        };
        use spyres_next_star::recipe::StarConfig;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert!(cfg.mix_carries_heat);
        apply_mix_carries_heat_env_pairs(&[], &mut cfg).unwrap();
        assert!(cfg.mix_carries_heat);
        assert_eq!(
            format_mix_carries_heat_settings(&cfg),
            "mix_carries_heat: true"
        );
        apply_mix_carries_heat_env_pairs(
            &[("STAR_MIX_CARRIES_HEAT", "0")],
            &mut cfg,
        )
        .unwrap();
        assert!(!cfg.mix_carries_heat);
        apply_mix_carries_heat_env_pairs(
            &[("STAR_MIX_CARRIES_HEAT", "1")],
            &mut cfg,
        )
        .unwrap();
        assert!(cfg.mix_carries_heat);
        let err = apply_mix_carries_heat_env_pairs(
            &[("STAR_MIX_CARRIES_HEAT", "yes")],
            &mut cfg,
        )
        .unwrap_err();
        assert!(err.contains("STAR_MIX_CARRIES_HEAT=yes"), "{err}");
    }

    #[test]
    fn neu_mean_env_validates_and_formats() {
        use super::{apply_env, format_neu_mean_settings, Env};
        use spyres_next_star::physics::TimeScheme;
        use spyres_next_star::recipe::StarConfig;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert!(cfg.neu_mean);
        assert_eq!(
            format_neu_mean_settings(&cfg),
            "neu_mean: true (mean on backward Euler steps)"
        );
        let env0 = Env::from_owned_pairs(vec![(
            "STAR_NEU_MEAN".to_owned(),
            "0".to_owned(),
        )])
        .unwrap();
        apply_env(&env0, &mut cfg).unwrap();
        assert!(!cfg.neu_mean);
        assert_eq!(
            format_neu_mean_settings(&cfg),
            "neu_mean: false (end value)"
        );
        let env1 = Env::from_owned_pairs(vec![(
            "STAR_NEU_MEAN".to_owned(),
            "1".to_owned(),
        )])
        .unwrap();
        apply_env(&env1, &mut cfg).unwrap();
        assert!(cfg.neu_mean);
        cfg.time_scheme = TimeScheme::Bdf2;
        assert_eq!(
            format_neu_mean_settings(&cfg),
            "neu_mean: true (end on BDF2 steps, mean on first-order fallbacks)"
        );
        let err = Env::from_owned_pairs(vec![(
            "STAR_NEU_MEAN".to_owned(),
            "yes".to_owned(),
        )])
        .err()
        .expect("STAR_NEU_MEAN=yes must fail");
        assert!(err.contains("STAR_NEU_MEAN"), "{err}");
    }

    #[test]
    fn apply_species_d_env_pairs_validates_and_formats() {
        use super::{apply_species_d_env_pairs, format_species_d_settings};
        use spyres_next_star::recipe::StarConfig;
        use spyres_next_star::rotation_run::RotationRun;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert_eq!(format_species_d_settings(&cfg), "species_d_follow: follow");
        apply_species_d_env_pairs(&[("STAR_SPECIES_D", "start")], &mut cfg)
            .unwrap();
        assert!(apply_species_d_env_pairs(
            &[("STAR_SPECIES_D", "invalid")],
            &mut cfg
        )
        .is_err());

        cfg.rotation_run = Some(RotationRun::default());
        assert!(cfg.rotation_run.as_ref().unwrap().species_d_follow);
        apply_species_d_env_pairs(&[], &mut cfg).unwrap();
        assert!(cfg.rotation_run.as_ref().unwrap().species_d_follow);
        apply_species_d_env_pairs(&[("STAR_SPECIES_D", "start")], &mut cfg)
            .unwrap();
        assert!(!cfg.rotation_run.as_ref().unwrap().species_d_follow);
        assert_eq!(format_species_d_settings(&cfg), "species_d_follow: start");
        apply_species_d_env_pairs(&[("STAR_SPECIES_D", "follow")], &mut cfg)
            .unwrap();
        assert!(cfg.rotation_run.as_ref().unwrap().species_d_follow);
        assert_eq!(format_species_d_settings(&cfg), "species_d_follow: follow");
    }

    #[test]
    fn apply_accuracy_env_pairs_validates_defaults_and_formats() {
        use super::{apply_accuracy_env_pairs, format_accuracy_run_lines};
        use spyres_next_engine::dial::Accuracy;
        use spyres_next_star::recipe::StarConfig;
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        assert!(apply_accuracy_env_pairs(&[], &mut cfg).unwrap().is_none());
        assert!(cfg.accuracy.is_identity());

        let rep = apply_accuracy_env_pairs(&[("STAR_ACCURACY", "4")], &mut cfg)
            .unwrap()
            .expect("report");
        assert_eq!(cfg.accuracy.steps, Accuracy::Four);
        assert_eq!(cfg.accuracy.layers, Accuracy::Four);
        assert_eq!(cfg.accuracy.solver, Accuracy::One);
        let text = rep.format_lines();
        assert!(text.contains("accuracy_dial: A=4 steps=4 layers=4 solver=1"));
        assert!(text.contains("accuracy_scale: star.varcontrol_target"));

        let mut cfg2 = StarConfig::new("basic.net", 0.02, 1.89);
        let _ =
            apply_accuracy_env_pairs(&[("STAR_ACCURACY", "0.5")], &mut cfg2)
                .unwrap()
                .expect("report");
        assert_eq!(cfg2.accuracy.solver, Accuracy::Half);

        let mut cfg3 = StarConfig::new("basic.net", 0.02, 1.89);
        let rep3 = apply_accuracy_env_pairs(
            &[
                ("STAR_ACCURACY", "4"),
                ("STAR_ACCURACY_STEPS", "2"),
                ("STAR_ACCURACY_SOLVER", "2"),
            ],
            &mut cfg3,
        )
        .unwrap()
        .expect("report");
        assert_eq!(cfg3.accuracy.steps, Accuracy::Two);
        assert_eq!(cfg3.accuracy.layers, Accuracy::Four);
        assert_eq!(cfg3.accuracy.solver, Accuracy::Two);
        assert!(rep3
            .format_lines()
            .contains("accuracy_dial: A=4 steps=2 layers=4 solver=2"));

        let mut cfg4 = StarConfig::new("basic.net", 0.02, 1.89);
        assert!(
            apply_accuracy_env_pairs(&[("STAR_ACCURACY", "3")], &mut cfg4)
                .unwrap_err()
                .contains("accuracy")
        );

        let no_amr = format_accuracy_run_lines(&rep, false);
        assert!(!no_amr.contains("accuracy_note: split-merge AMR"));
        let with_amr = format_accuracy_run_lines(&rep, true);
        assert!(with_amr.contains(
            "accuracy_note: split-merge AMR is active; layers are not scaled by the accuracy dial (steps only)"
        ));
    }

    #[test]
    fn parse_and_write_save_mod_every_checkpoints() {
        use super::{parse_save_mod_every, save_checkpoint_mod};
        use spyres_next_star::species::Species;
        assert_eq!(parse_save_mod_every(None).unwrap(), None);
        assert_eq!(parse_save_mod_every(Some("500")).unwrap(), Some(500));
        assert!(parse_save_mod_every(Some("0"))
            .unwrap_err()
            .contains("must be at least 1"));
        assert!(parse_save_mod_every(Some("abc"))
            .unwrap_err()
            .contains("STAR_SAVE_MOD_EVERY"));

        let out = std::env::temp_dir()
            .join(format!("spyres_save_mod_every_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out);
        let sp = Species::of_net_name("basic.net").unwrap();
        let nz = 2;
        let mut x = spyres_next_engine::state::SpeciesMajor::zeros(sp.n(), nz);
        for k in 0..nz {
            x.set(sp.h1, k, 0.70);
            x.set(sp.he4, k, 0.30);
        }
        let st = spyres_next_engine::state::State {
            dm: vec![1.0e32, 1.0e32],
            ln_rho: vec![0.0, 0.5],
            ln_t: vec![15.0, 15.5],
            ln_r: vec![25.0, 24.5],
            lum: vec![1.0e33, 1.0e33],
            vel: None,
            u: None,
            j_rot: None,
            x,
            age: 1.0e12,
            dt: 1.0e10,
            model_number: 500,
            inner: spyres_next_engine::state::InnerBoundary::default(),
            fields: Vec::new(),
        };
        let meta = spyres_next_star::write_mod::ModMeta::new("basic.net", 0.02);
        let path = save_checkpoint_mod(&out, &st, &sp, &meta).unwrap();
        assert_eq!(path, out.join("checkpoints/mod_500.mod"));
        assert!(path.is_file());
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("model_number"));
        let _ = std::fs::remove_dir_all(&out);
    }

    /// The fields of `a` and `b` that differ, from their pretty `Debug`
    /// forms, line by line.
    fn differing_fields<T: std::fmt::Debug>(a: &T, b: &T) -> Vec<String> {
        let (fa, fb) = (format!("{a:#?}"), format!("{b:#?}"));
        fa.lines()
            .zip(fb.lines())
            .filter(|(x, y)| x != y)
            .map(|(x, y)| format!("intake {x} | after env {y}"))
            .collect()
    }

    /// With no `STAR_*` variable the env pass changes nothing: every field
    /// the intake set (here `include_composition_in_eps_grav = .false.`,
    /// which `STAR_E_START` unset once overwrote with the held start
    /// energy) and every default reaches the run as read (`#2225`).
    #[test]
    fn with_no_star_variable_the_env_pass_keeps_the_intake_config_field_by_field(
    ) {
        let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
        let empty = Env {
            vars: std::collections::BTreeMap::new(),
        };
        for (case, header) in [
            ("wd_he_shell_ignition", "inlist_he_shell_ignition_header"),
            ("1M_pre_ms_to_wd", "inlist_to_wd_header"),
            ("12M_pre_ms_to_core_collapse", "inlist_to_cc_header"),
        ] {
            let h = inputs.join("star/test_suite").join(case).join(header);
            let read = crate::intake::CaseConfig::read(&h, &inputs)
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            let mut cfg = read.config.clone();
            apply_env(&empty, &mut cfg).unwrap();
            let diff = differing_fields(&read.config, &cfg);
            assert!(diff.is_empty(), "{case}:\n{}", diff.join("\n"));
        }
        let wd = inputs
            .join("star/test_suite/wd_he_shell_ignition")
            .join("inlist_he_shell_ignition_header");
        let read = crate::intake::CaseConfig::read(&wd, &inputs).unwrap();
        assert_eq!(
            read.config.start_energy,
            spyres_next_star::recipe::StartEnergy::TrialComposition
        );
        // The lab default without a case, with every field the env pass
        // can write moved off its default.
        let mut base =
            spyres_next_star::recipe::StarConfig::new("basic.net", 0.02, 1.89);
        base.start_energy =
            spyres_next_star::recipe::StartEnergy::TrialComposition;
        base.surface_half_cell = false;
        base.compose_block.quiet = Some(1e-3);
        base.kinetic_balance_fault = true;
        base.record_budget = true;
        base.mesh_split_parent = false;
        base.mesh_split_linear_x = false;
        base.mesh_split_slopes = false;
        base.mesh_ratio_splits = false;
        base.mesh_ops = (true, false);
        base.eval_backoff = spyres_next_engine::EvalBackoff::Off;
        let mut cfg = base.clone();
        apply_env(&empty, &mut cfg).unwrap();
        let diff = differing_fields(&base, &cfg);
        assert!(diff.is_empty(), "lab default:\n{}", diff.join("\n"));
    }

    #[test]
    fn mass_change_binding_cancels_surface_mass_loss_and_accretion() {
        let prev_dm = [2.0, 3.0, 5.0];
        let prev_q = [10.0, 20.0, 30.0];
        let prev_b: f64 = prev_dm.iter().zip(&prev_q).map(|(m, q)| m * q).sum();
        // Strip outer cell + 1.0 g of cell 1 (total loss = 3.0 g -> mass_now = 7.0 g).
        let dm_b = mass_change_binding(&prev_dm, &prev_q, 7.0, prev_q[0]);
        let kept_b = 2.0 * 20.0 + 5.0 * 30.0;
        assert_eq!((kept_b - prev_b - dm_b).to_bits(), 0.0f64.to_bits());
        // Accrete 4.0 g at surface composition.
        let acc_b = mass_change_binding(&prev_dm, &prev_q, 14.0, 10.0);
        assert_eq!(acc_b.to_bits(), 40.0f64.to_bits());
        // No mass change -> exact zero.
        assert_eq!(
            mass_change_binding(&prev_dm, &prev_q, 10.0, 10.0).to_bits(),
            0.0f64.to_bits()
        );
    }
    use spyres_next_star::run::StopKind;

    #[test]
    fn run_exit_error_reports_non_clean_stops_even_after_accepted_steps() {
        let stop =
            "engine error: time step 7.2e-13 s not above the minimum 1e-12 s";
        let why0 = run_exit_error(1, 0, StopKind::EngineError, stop)
            .expect("0-step engine error");
        assert!(why0.contains(stop), "{why0}");
        assert!(why0.starts_with("no step accepted"), "{why0}");

        let why1 = run_exit_error(5, 2, StopKind::EngineError, stop)
            .expect("post-step engine error");
        assert_eq!(why1, format!("stop: {stop}"));

        let term = "terminated: custom abort";
        let whyt = run_exit_error(5, 1, StopKind::OtherTermination, term)
            .expect("other termination");
        assert_eq!(whyt, format!("stop: {term}"));

        let nr = "not reached: x acts from here";
        let whyn = run_exit_error(5, 1, StopKind::NotReached, nr)
            .expect("not reached");
        assert_eq!(whyn, format!("stop: {nr}"));
    }

    #[test]
    fn run_exit_error_allows_case_stop_case_hook_and_step_limit() {
        assert_eq!(
            run_exit_error(5, 0, StopKind::CaseStop, "max_age reached"),
            None
        );
        assert_eq!(
            run_exit_error(5, 0, StopKind::CaseHook, "case hook: done"),
            None
        );
        assert_eq!(
            run_exit_error(5, 5, StopKind::StepLimit, "max_steps 5"),
            None
        );
        assert_eq!(
            run_exit_error(0, 0, StopKind::StepLimit, "max_steps 0"),
            None
        );
        assert!(
            run_exit_error(1, 0, StopKind::StepLimit, "max_steps 1").is_some()
        );
    }

    /// A fresh capture directory with the given `trace/` log directories,
    /// each holding a `history.data`.
    fn capture(tag: &str, logs: &[&str]) -> std::path::PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("spyres-trace-history-{tag}-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("old test dir removed");
        }
        for l in logs {
            let d = dir.join("trace").join(l);
            std::fs::create_dir_all(&d).expect("log dir");
            std::fs::write(d.join("history.data"), "").expect("history");
        }
        std::fs::create_dir_all(dir.join("trace/other")).expect("other dir");
        dir
    }

    #[test]
    fn the_single_trace_logs_history_is_taken_whatever_its_suffix() {
        let dir = capture("one", &["LOGS_c"]);
        let h = trace_history(&dir).expect("one history");
        assert!(h.ends_with("trace/LOGS_c/history.data"), "{}", h.display());
        std::fs::remove_dir_all(&dir).expect("test dir removed");
        let dir = capture("plain", &["LOGS"]);
        let h = trace_history(&dir).expect("one history");
        assert!(h.ends_with("trace/LOGS/history.data"), "{}", h.display());
        std::fs::remove_dir_all(&dir).expect("test dir removed");
    }

    #[test]
    fn no_trace_logs_history_or_more_than_one_is_an_error() {
        let dir = capture("none", &[]);
        let e = trace_history(&dir).expect_err("no history").to_string();
        assert!(e.contains("no trace history"), "{e}");
        std::fs::remove_dir_all(&dir).expect("test dir removed");
        let dir = capture("two", &["LOGS", "LOGS_b"]);
        let e = trace_history(&dir).expect_err("two histories").to_string();
        assert!(e.contains("more than one") && e.contains("LOGS_b"), "{e}");
        std::fs::remove_dir_all(&dir).expect("test dir removed");
    }

    #[test]
    fn first_model_of_run_is_true_for_saved_mod_and_zams_only() {
        use crate::intake::start::{SavedModSpec, StartSource, ZamsStartSpec};
        use spyres_next_star::init_mod::StartOverrides;
        use spyres_next_star::init_zams::ZamsSpec;

        let saved = StartSource::SavedMod {
            spec: SavedModSpec {
                relax_to_xaccrete: None,
                profile_relaxes:
                    crate::intake::start::InitialProfileRelaxes::default(),
                relax_z: None,
                relax_y: None,
                path: "m.mod".into(),
                overrides: StartOverrides::default(),
                relax_mass: None,
                relax_mass_scale: None,
                relax_surface: crate::intake::start::RelaxSurfaceSpec::default(
                ),
            },
            note: String::new(),
        };
        let zams = StartSource::Zams {
            spec: ZamsStartSpec {
                path: "zams.data".into(),
                spec: ZamsSpec {
                    initial_mass: 1.0,
                    initial_z: 0.02,
                    initial_y: 0.28,
                    overrides: StartOverrides::default(),
                },
                profile_relaxes:
                    crate::intake::start::InitialProfileRelaxes::default(),
            },
            note: String::new(),
        };
        let capture = StartSource::Capture {
            dir: "cap".into(),
            first_model: 1,
            note: String::new(),
        };
        assert!(is_first_model_of_run(Some(&saved)));
        assert!(is_first_model_of_run(Some(&zams)));
        assert!(!is_first_model_of_run(Some(&capture)));
        assert!(!is_first_model_of_run(None));
    }

    #[test]
    fn max_steps_for_model_limit_is_inclusive_of_first_and_last_model() {
        use super::max_steps_for_model_limit;
        assert_eq!(max_steps_for_model_limit(1, 20), 20);
        assert_eq!(max_steps_for_model_limit(1, 200), 200);
        assert_eq!(max_steps_for_model_limit(393, 400), 8);
        // At or past the limit at the start: one step, then the stop.
        assert_eq!(max_steps_for_model_limit(21, 20), 1);
        assert_eq!(max_steps_for_model_limit(22, 20), 1);
        assert_eq!(max_steps_for_model_limit(0, 20), 20);
    }

    #[test]
    fn explicit_star_bdf2_off_with_core_edge_errors_loudly() {
        use super::{apply_run_start_config, Env};
        use spyres_next_star::recipe::StarConfig;

        // Default core edge (WhereItApplies) + explicit STAR_BDF2=0 -> Err.
        let env_off = Env::from_pairs(&[("STAR_BDF2", "0")]).expect("env");
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let err = apply_run_start_config(None, &env_off, &mut cfg)
            .expect_err("STAR_BDF2=0 must conflict with default core_edge")
            .to_string();
        assert!(
            err.contains("STAR_BDF2=0")
                && err.contains("core_edge")
                && err.contains("STAR_CORE_EDGE"),
            "{err}"
        );

        // STAR_TWO_STEP=1 + STAR_BDF2=0 -> Err, edge or not.
        let env_all = Env::from_pairs(&[
            ("STAR_BDF2", "0"),
            ("STAR_CORE_EDGE", "0"),
            ("STAR_TWO_STEP", "1"),
        ])
        .expect("env");
        let mut cfg_all = StarConfig::new("basic.net", 0.02, 2.0);
        let err_all = apply_run_start_config(None, &env_all, &mut cfg_all)
            .expect_err("no second order with central hydrogen with it off")
            .to_string();
        assert!(err_all.contains("STAR_TWO_STEP"), "{err_all}");

        // Explicit STAR_CORE_EDGE=1 + STAR_BDF2=0 -> Err.
        let env_named =
            Env::from_pairs(&[("STAR_BDF2", "0"), ("STAR_CORE_EDGE", "1")])
                .expect("env");
        let mut cfg_named = StarConfig::new("basic.net", 0.02, 2.0);
        let err_named =
            apply_run_start_config(None, &env_named, &mut cfg_named)
                .expect_err("STAR_BDF2=0 must conflict with STAR_CORE_EDGE=1")
                .to_string();
        assert!(
            err_named.contains("STAR_BDF2=0")
                && err_named.contains("core_edge"),
            "{err_named}"
        );

        // Explicit STAR_CORE_EDGE=0 + STAR_BDF2=0 -> Ok, both off.
        let env_both_off =
            Env::from_pairs(&[("STAR_BDF2", "0"), ("STAR_CORE_EDGE", "0")])
                .expect("env");
        let mut cfg_off = StarConfig::new("basic.net", 0.02, 2.0);
        apply_run_start_config(None, &env_both_off, &mut cfg_off)
            .expect("both off allowed");
        assert!(!cfg_off.core_edge && !cfg_off.bdf2_burn);

        // Unset STAR_BDF2 + default core edge -> Ok, bdf2_burn switched on.
        let env_empty = Env::from_pairs(&[]).expect("env");
        let mut cfg_on = StarConfig::new("basic.net", 0.02, 2.0);
        let (line, _) = apply_run_start_config(None, &env_empty, &mut cfg_on)
            .expect("default core_edge enables bdf2_burn");
        assert!(cfg_on.core_edge && cfg_on.bdf2_burn);
        assert!(
            line.as_deref().is_some_and(|l| l.contains("BDF2 burning")),
            "{line:?}"
        );
    }

    #[test]
    fn own_check_failed_for_stop_distinguishes_bad_and_step_limit() {
        use super::own_check_failed_for_stop;
        use spyres_next_star::run::StopKind;
        let bad = "own_check c bad x=1 y=2";
        let sw =
            "own_check c stop_wrong actual=max_model_number required=max_age";
        assert!(own_check_failed_for_stop(bad, StopKind::CaseStop, false));
        assert!(own_check_failed_for_stop(bad, StopKind::StepLimit, true));
        assert!(own_check_failed_for_stop(bad, StopKind::StepLimit, false));
        assert!(!own_check_failed_for_stop(bad, StopKind::External, false));
        assert!(own_check_failed_for_stop(sw, StopKind::CaseStop, false));
        assert!(own_check_failed_for_stop(sw, StopKind::StepLimit, false));
        assert!(!own_check_failed_for_stop(sw, StopKind::StepLimit, true));
        assert!(!own_check_failed_for_stop(sw, StopKind::External, false));
        assert!(!own_check_failed_for_stop(
            "own_check c good x=1 y=2",
            StopKind::CaseStop,
            false
        ));
        assert!(!own_check_failed_for_stop(
            "own_check c stop_ok actual=max_age required=max_age",
            StopKind::CaseStop,
            false
        ));
        assert!(!own_check_failed_for_stop(
            "own_check c none - -",
            StopKind::CaseStop,
            false
        ));
        assert!(!own_check_failed_for_stop(
            "own_check stop_wrong",
            StopKind::CaseStop,
            false
        ));
        assert!(!own_check_failed_for_stop(
            "other c bad - -",
            StopKind::CaseStop,
            false
        ));
    }

    #[test]
    fn format_own_check_line_reads_verdict_enum_only() {
        use super::format_own_check_line;
        use spyres_next_star::hooks::{CheckVerdict, Ending};
        use spyres_next_star::run::StopKind;

        // Passed verdict stays good even when lines contain empty strings or
        // text like "BAD" / "0 checked".
        let good_end = Ending {
            values: vec![("metric_a", 4.5e-5), ("metric_b", 5.1e-2)],
            lines: vec![
                "GOOD: BAD 0 checked ignored when verdict is Passed".to_owned(),
                String::new(),
            ],
            verdict: CheckVerdict::Passed,
        };
        assert_eq!(
            format_own_check_line(
                "alpha_case",
                StopKind::CaseHook,
                Some(&good_end),
                None,
            ),
            "own_check alpha_case good \
             metric_a=4.5e-5,metric_b=5.1e-2 \
             GOOD: BAD 0 checked ignored when verdict is Passed; "
        );

        // Failed verdict emits "bad" with values and limits preserved.
        let bad_end = Ending {
            values: vec![("metric_a", 5.9e-5)],
            lines: vec!["BAD: bad value for metric_a\nlimit 1e-5".to_owned()],
            verdict: CheckVerdict::Failed,
        };
        assert_eq!(
            format_own_check_line(
                "alpha_case",
                StopKind::CaseHook,
                Some(&bad_end),
                None,
            ),
            "own_check alpha_case bad metric_a=5.9e-5 \
             BAD: bad value for metric_a limit 1e-5"
        );

        // Table/lines only (CheckVerdict::None) emits "none", including with
        // empty lines inside e.lines.
        let info_end = Ending {
            values: vec![("set_nzhi", 42.0)],
            lines: vec![
                "wrote inlist_nzhi with set_nzhi = 42".to_owned(),
                String::new(),
            ],
            verdict: CheckVerdict::None,
        };
        assert_eq!(
            format_own_check_line(
                "beta_case",
                StopKind::CaseHook,
                Some(&info_end),
                None,
            ),
            "own_check beta_case none set_nzhi=4.2e1 \
             wrote inlist_nzhi with set_nzhi = 42; "
        );

        // Non-check hook error (ending == None) emits "none" with message.
        assert_eq!(
            format_own_check_line(
                "alpha_case",
                StopKind::CaseHook,
                None,
                Some("hook error: missing input"),
            ),
            "own_check alpha_case none - hook error: missing input"
        );

        assert_eq!(
            format_own_check_line(
                "gamma_case",
                StopKind::StepLimit,
                None,
                None
            ),
            "own_check gamma_case none - -"
        );

        assert_eq!(
            format_own_check_line(
                "alpha_case",
                StopKind::External,
                Some(&good_end),
                None,
            ),
            "own_check alpha_case none - stopped_from_outside"
        );

        // CaseStop strips description and maps through MESA's exact
        // `termination_code_str` table (`log_l_upper_limit` -> `log_L_upper_limit`).
        let req_logl = vec!["log_L_upper_limit".to_owned()];
        assert_eq!(
            super::format_own_check_line_with_required(
                "delta_case",
                StopKind::CaseStop,
                None,
                None,
                "log_l_upper_limit: 0.7010187098688124 >= 0.7 \
                 (do_one_utils.f90:1049)",
                &req_logl,
            ),
            "own_check delta_case stop_ok \
             actual=log_L_upper_limit required=log_L_upper_limit"
        );
        // `stop_near_zams` maps to `Lnuc_div_L_zams_limit`
        // (`do_one_utils.f90:1172-1175`).
        let req_zams = vec!["Lnuc_div_L_zams_limit".to_owned()];
        assert_eq!(
            super::format_own_check_line_with_required(
                "zams_case",
                StopKind::CaseStop,
                None,
                None,
                "stop_near_zams: 0.991 >= 0.99 (do_one_utils.f90:1166)",
                &req_zams,
            ),
            "own_check zams_case stop_ok \
             actual=Lnuc_div_L_zams_limit required=Lnuc_div_L_zams_limit"
        );
        assert_eq!(
            super::format_own_check_line_with_required(
                "zams_case",
                StopKind::NearZamsRotation,
                None,
                None,
                "near-ZAMS rotation start: L_nuc / L = 0.991 >= 0.99",
                &req_zams,
            ),
            "own_check zams_case stop_ok \
             actual=Lnuc_div_L_zams_limit required=Lnuc_div_L_zams_limit"
        );
        // Subscripted CaseStop strips `(1) h1: ...`.
        let req = vec!["xa_central_lower_limit".to_owned()];
        assert_eq!(
            super::format_own_check_line_with_required(
                "gamma_case",
                StopKind::CaseStop,
                None,
                None,
                "xa_central_lower_limit(1) h1: 0.493 < 0.5 \
                 (do_one_utils.f90:1249)",
                &req,
            ),
            "own_check gamma_case stop_ok \
             actual=xa_central_lower_limit \
             required=xa_central_lower_limit"
        );
        // Species-named CaseStop takes the first whitespace token.
        let req_sp = vec!["star_species_mass_min_limit".to_owned()];
        assert_eq!(
            super::format_own_check_line_with_required(
                "epsilon_case",
                StopKind::CaseStop,
                None,
                None,
                "star_species_mass_min_limit he4: 0.1 < 0.2 \
                 (do_one_utils.f90:1300)",
                &req_sp,
            ),
            "own_check epsilon_case stop_ok \
             actual=star_species_mass_min_limit \
             required=star_species_mass_min_limit"
        );
        // CaseHook matches strictly against its declared HookTerminationCode
        // (no blanket wildcard for `extras_finish_step` / `extras_check_model`).
        let req_hook = vec!["extras_finish_step".to_owned()];
        assert_eq!(
            super::format_own_check_line_with_hook_code(
                "zeta_case",
                StopKind::CaseHook,
                None,
                None,
                "case hook: flame reached half way",
                spyres_next_star::hooks::HookTerminationCode::Fixed(
                    "extras_finish_step"
                ),
                &req_hook,
            ),
            "own_check zeta_case stop_ok \
             actual=extras_finish_step required=extras_finish_step"
        );
        assert_eq!(
            super::format_own_check_line_with_hook_code(
                "zeta_case",
                StopKind::CaseHook,
                None,
                None,
                "case hook: flame reached half way",
                spyres_next_star::hooks::HookTerminationCode::FromMessage,
                &req_hook,
            ),
            "own_check zeta_case stop_wrong \
             actual=flame_reached_half_way required=extras_finish_step"
        );
        // Hook leaving `s% termination_code == 0` satisfies
        // `required_termination_code_string` per `run_star_support.f90:831`.
        assert_eq!(
            super::format_own_check_line_with_hook_code(
                "eta_case",
                StopKind::CaseHook,
                None,
                None,
                "case hook: crossed blue edge to start 3rd crossing",
                spyres_next_star::hooks::HookTerminationCode::Unset,
                &req_sp,
            ),
            "own_check eta_case stop_ok \
             actual=unset required=star_species_mass_min_limit"
        );
        // CaseHook strips `case hook:` prefix for custom termination text.
        let req_tp = vec!["one thermal pulse cycle complete".to_owned()];
        assert_eq!(
            super::format_own_check_line_with_required(
                "alpha_case",
                StopKind::CaseHook,
                None,
                None,
                "case hook: one thermal pulse cycle complete",
                &req_tp,
            ),
            "own_check alpha_case stop_ok \
             actual=one_thermal_pulse_cycle_complete \
             required=one_thermal_pulse_cycle_complete"
        );
        // Mismatched CaseStop reports stop_wrong with normalized actual token.
        assert_eq!(
            super::format_own_check_line_with_required(
                "delta_case",
                StopKind::CaseStop,
                Some(&info_end),
                None,
                "max_age: the age is reached",
                &req,
            ),
            "own_check delta_case stop_wrong \
             actual=max_age required=xa_central_lower_limit"
        );
        // StepLimit never falsely matches a required stop code when our own
        // step cap stopped the run, and matches `max_model_number` when the
        // case's own model limit stopped it.
        let req_mmn = vec!["max_model_number".to_owned()];
        assert_eq!(
            super::format_own_check_line_with_required(
                "delta_case",
                StopKind::StepLimit,
                None,
                None,
                "max_steps 100",
                &req_mmn,
            ),
            "own_check delta_case stop_wrong \
             actual=max_steps_100 required=max_model_number"
        );
        let case_stop = super::effective_own_check_stop(
            StopKind::StepLimit,
            "max_steps 100",
            Some(100),
            100,
        );
        assert_eq!(
            super::format_own_check_line_with_required(
                "delta_case",
                StopKind::StepLimit,
                None,
                None,
                case_stop,
                &req_mmn,
            ),
            "own_check delta_case stop_ok \
             actual=max_model_number required=max_model_number"
        );
        let caller_stop = super::effective_own_check_stop(
            StopKind::StepLimit,
            "max_steps 30",
            Some(100),
            30,
        );
        assert_eq!(
            super::format_own_check_line_with_required(
                "delta_case",
                StopKind::StepLimit,
                None,
                None,
                caller_stop,
                &req_mmn,
            ),
            "own_check delta_case stop_wrong \
             actual=max_steps_30 required=max_model_number"
        );
        assert_eq!(
            format_own_check_line("omega_case", StopKind::CaseHook, None, None),
            "own_check omega_case none - -"
        );
        // Explicitly empty required_termination_code_string ('') means
        // nothing is required — never stop_wrong.
        let empty_req = vec![String::new()];
        assert_eq!(
            super::format_own_check_line_with_required(
                "theta_case",
                StopKind::CaseStop,
                None,
                None,
                "max_age: the age is reached",
                &empty_req,
            ),
            "own_check theta_case none - no required code"
        );
        assert_eq!(
            super::format_own_check_line_with_required(
                "theta_case",
                StopKind::CaseHook,
                Some(&info_end),
                None,
                "case hook: done",
                &empty_req,
            ),
            "own_check theta_case none set_nzhi=4.2e1 \
             wrote inlist_nzhi with set_nzhi = 42; ; no required code"
        );
        assert_eq!(
            super::format_own_check_line_with_required(
                "theta_case",
                StopKind::CaseHook,
                Some(&good_end),
                None,
                "case hook: done",
                &empty_req,
            ),
            "own_check theta_case good \
             metric_a=4.5e-5,metric_b=5.1e-2 \
             GOOD: BAD 0 checked ignored when verdict is Passed; "
        );
    }

    #[test]
    fn format_heat_ledger_check_prints_both_ratios_and_skips_eps_nuc_zero() {
        use super::format_heat_ledger_check;
        // Zero denominator skips safely (no 0/0 or NaN).
        let zero =
            format_heat_ledger_check(&[(1, 0.0, 0.0, 0.0)], 0.0, 0.0, 1.0);
        assert!(zero.starts_with("heat_ledger_check: OK "), "{zero}");
        assert!(zero.contains("s_minus_c_over_rad_plus_neu=skipped_zero_denom"));
        assert!(zero.contains("g_minus_c_over_rad_plus_neu=skipped_zero_denom"));
        // eps_nuc_factor == 0.0 skips S - C while still checking G - C.
        let skipped = format_heat_ledger_check(
            &[(2, 0.0, 1.0e47, 1.0e47)],
            1.0e47,
            3.0e47,
            0.0,
        );
        assert!(skipped.starts_with("heat_ledger_check: OK "), "{skipped}");
        assert!(
            skipped.contains(
                "s_minus_c_over_rad_plus_neu=skipped_eps_nuc_factor_zero"
            ),
            "{skipped}"
        );
        assert!(
            skipped.contains("g_minus_c_over_rad_plus_neu=0.000e0"),
            "{skipped}"
        );
        // Active ratio > 1% prints WARN with both ratios.
        let warn = format_heat_ledger_check(
            &[(3, 1.05e47, 1.00e47, 1.0e47)],
            1.00e47,
            1.0e47,
            1.0,
        );
        assert!(warn.starts_with("heat_ledger_check: WARN "), "{warn}");
        assert!(
            warn.contains("s_minus_c_over_rad_plus_neu=2.500e-2"),
            "{warn}"
        );
        assert!(
            warn.contains("g_minus_c_over_rad_plus_neu=0.000e0"),
            "{warn}"
        );
        // When gross_change >> rad_plus_neu (e.g. conductive_flame, pisn_p7),
        // both denominators/ratios are printed and WARN uses max(rpn, gross).
        let gross_ok = format_heat_ledger_check(
            &[(4, 4.677684e17, 4.677763e17, 0.0)],
            4.677763e17,
            7.355062e10,
            1.0,
        );
        assert!(gross_ok.starts_with("heat_ledger_check: OK "), "{gross_ok}");
        assert!(
            gross_ok.contains("s_minus_c_over_rad_plus_neu=-1.074e2"),
            "{gross_ok}"
        );
        assert!(
            gross_ok.contains("s_minus_c_over_gross=-1.689e-5"),
            "{gross_ok}"
        );
        assert!(gross_ok.contains("gross_change_erg="), "{gross_ok}");
        assert!(gross_ok.contains("denom_erg="), "{gross_ok}");
        // Exceeding 1% of max(rpn, gross) still prints WARN.
        let gross_warn = format_heat_ledger_check(
            &[(5, 1.02e50, 1.00e50, 0.0)],
            1.00e50,
            1.0e44,
            1.0,
        );
        assert!(
            gross_warn.starts_with("heat_ledger_check: WARN "),
            "{gross_warn}"
        );
    }

    #[test]
    fn omitted_post_cut_step_line_names_model_and_e_struct() {
        let line =
            super::format_omitted_post_cut_step(609, 1.812953e36, 9.0e50);
        assert!(line.contains("model=609"), "{line}");
        assert!(line.contains("e_struct=1.812953e36 erg"), "{line}");
        assert!(
            line.contains("re-anchored prev_binding=9.000000e50 erg"),
            "{line}"
        );
    }

    #[test]
    fn burn_row_compose_defaults_on_for_mesa_intake_and_opts_out_with_mesa() {
        let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
        let h = inputs
            .join("star/test_suite/1M_pre_ms_to_wd")
            .join("inlist_to_wd_header");
        let read = crate::intake::CaseConfig::read(&h, &inputs)
            .expect("read 1M_pre_ms_to_wd intake");
        assert!(read.config.burn_row_compose);
        assert_eq!(read.config.passes, 8);
        assert!(matches!(
            read.config.corrector,
            spyres_next_star::recipe::CorrectorPass::Response(_)
        ));

        let empty = Env {
            vars: std::collections::BTreeMap::new(),
        };
        let mut default_cfg = read.config.clone();
        apply_env(&empty, &mut default_cfg).expect("apply empty env");
        assert!(default_cfg.burn_row_compose);
        assert_eq!(default_cfg.passes, 8);

        let mut mesa_vars = std::collections::BTreeMap::new();
        mesa_vars.insert("STAR_BURN_ROW".to_owned(), "mesa".to_owned());
        let mesa_env = Env { vars: mesa_vars };
        let mut opted_out = read.config.clone();
        apply_env(&mesa_env, &mut opted_out).expect("apply mesa opt-out");
        assert!(!opted_out.burn_row_compose);
        assert_eq!(opted_out.passes, 2);
        assert!(matches!(
            opted_out.corrector,
            spyres_next_star::recipe::CorrectorPass::HeldD
        ));
    }

    #[test]
    fn resolve_net_change_prefers_record_name_and_dir_for_adjust_net() {
        use super::resolve_net_change;
        use spyres_next_star::recipe::StarConfig;
        use std::path::Path;
        let cfg = StarConfig::new("approx21.net", 0.02, 15.0);
        let adj_dir = Path::new("/tmp/case_dir");
        let (to, dir, label) = resolve_net_change(
            &cfg,
            "approx21.net",
            Some("nets/00034_62.net"),
            Some(adj_dir),
        )
        .expect("adjust_net target resolved");
        assert_eq!(to, "nets/00034_62.net");
        assert_eq!(dir.as_deref(), Some(adj_dir));
        assert!(label.starts_with("adjust_net"));

        assert!(resolve_net_change(&cfg, "approx21.net", None, None).is_none());
    }

    #[test]
    fn extra_namelist_guard_allows_standard_groups() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_ext_nl_std_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("inlist_test"),
            "! &ignored_comment\n&STAR_JOB\n/\n&controls\n/\n&eos\n/\n&kap\n/\n&pgstar\n/\n&binary_job\n/\n&binary_controls\n/\n&astero_search_controls\n/\n",
        )
        .unwrap();
        let notes = super::scan_extra_namelists(&dir, &[], false).unwrap();
        assert!(notes.is_empty(), "{notes:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extra_namelist_guard_allows_declared_hook_group() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_ext_nl_hook_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("inlist_other_winds"),
            "&Other_Winds\n  wind_scheme = 'Kudritzki'\n/\n",
        )
        .unwrap();
        let notes =
            super::scan_extra_namelists(&dir, &["other_winds"], false).unwrap();
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("extra_namelist read"), "{notes:?}");
        assert!(notes[0].contains("&other_winds"), "{notes:?}");
        assert!(notes[0].contains("inlist_other_winds:1"), "{notes:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extra_namelist_guard_allows_output_only_group_with_reason() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_ext_nl_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("inlist_colors"), "&colors\n/\n").unwrap();
        std::fs::write(dir.join("inlist_stella"), "&STELLA\n/\n").unwrap();
        let notes = super::scan_extra_namelists(&dir, &[], false).unwrap();
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert!(
            notes[0].contains("output_only") && notes[0].contains("&colors")
        );
        assert!(
            notes[1].contains("output_only") && notes[1].contains("&stella")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extra_namelist_guard_refuses_undeclared_extra_group_naming_file_and_group(
    ) {
        let dir = std::env::temp_dir()
            .join(format!("spyres_ext_nl_bad_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("inlist_simplex_search_controls"),
            "\n\n&simplex_search_controls\n/\n",
        )
        .unwrap();
        let err = super::scan_extra_namelists(&dir, &[], false).unwrap_err();
        assert!(err.contains("inlist_simplex_search_controls:3"), "{err}");
        assert!(err.contains("&simplex_search_controls"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Standard Fortran `&namelist` groups accepted by MESA / SPYRES intake.
pub const STANDARD_NAMELIST_GROUPS: [&str; 9] = [
    "star_job",
    "controls",
    "eos",
    "kap",
    "pgstar",
    "binary_job",
    "binary_controls",
    "astero_search_controls",
    "pgbinary",
];

/// Output-only extra `&namelist` groups that do not affect evolution.
pub const OUTPUT_ONLY_NAMELIST_GROUPS: [(&str, &str); 2] = [
    ("colors", "output-only photometric color magnitudes"),
    ("stella", "output-only STELLA light-curve export"),
];

/// Scans every `inlist*` file in `case_dir` for Fortran `&namelist` groups
/// outside [`STANDARD_NAMELIST_GROUPS`].
///
/// Groups declared in `declared_by_hook` (or `multi_stars_job` when
/// `multi_star` is true) and [`OUTPUT_ONLY_NAMELIST_GROUPS`] are recorded as
/// informational lines for `intake.txt`; any other group is refused naming the
/// file, line, and group.
///
/// # Errors
/// When any `inlist*` file cannot be read or contains an undeclared extra
/// `&namelist` group.
fn format_accuracy_run_lines(
    rep: &spyres_next_star::accuracy::AccuracyReport,
    use_split_merge_amr: bool,
) -> String {
    let mut out = rep.format_lines();
    if use_split_merge_amr {
        out.push_str(
            "accuracy_note: split-merge AMR is active; layers are not scaled \
             by the accuracy dial (steps only)\n",
        );
    }
    out
}

/// Formats the `run.txt` line naming syntactically valid non-catalogue
/// special rate handles (`filename_of_special_rate` or local `rate_list.txt`)
/// that were kept aside because they are absent from the active network
/// (`rates/private/rates_initialize.f90:632-662`). A handle in the built-in
/// catalogue that is absent from the net passes to frozen `spyres-net` with
/// no effect and is not named in `run.txt`. Returns `None` when `unused` is
/// empty.
#[must_use]
pub fn format_unused_special_rates_line(
    net_name: &str,
    unused: &[String],
) -> Option<String> {
    if unused.is_empty() {
        return None;
    }
    Some(format!(
        "unused_special_rates: {} (not in active net {net_name})",
        unused.join(", ")
    ))
}

pub fn scan_extra_namelists(
    case_dir: &Path,
    declared_by_hook: &[&str],
    multi_star: bool,
) -> Result<Vec<String>, String> {
    let entries = std::fs::read_dir(case_dir).map_err(|e| {
        format!("scan_extra_namelists {}: {e}", case_dir.display())
    })?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| {
            format!("scan_extra_namelists {}: {e}", case_dir.display())
        })?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with("inlist") {
            files.push((name.to_owned(), path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut notes = Vec::new();
    for (fname, path) in files {
        let txt = std::fs::read_to_string(&path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        for (idx, line) in txt.lines().enumerate() {
            let code = line.split('!').next().unwrap_or("").trim();
            let Some(rest) = code.strip_prefix('&') else {
                continue;
            };
            let end = rest
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(rest.len());
            if end == 0 {
                continue;
            }
            let group = rest[..end].to_ascii_lowercase();
            if STANDARD_NAMELIST_GROUPS.contains(&group.as_str()) {
                continue;
            }
            let loc = format!("{fname}:{}", idx + 1);
            if multi_star && group == "multi_stars_job" {
                notes.push(format!(
                    "extra_namelist read {loc} &{group} (multi_stars_run)"
                ));
            } else if declared_by_hook
                .iter()
                .any(|d| d.eq_ignore_ascii_case(&group))
            {
                notes
                    .push(format!("extra_namelist read {loc} &{group} (hook)"));
            } else if let Some((_, reason)) = OUTPUT_ONLY_NAMELIST_GROUPS
                .iter()
                .find(|(g, _)| *g == group.as_str())
            {
                notes.push(format!(
                    "extra_namelist output_only {loc} &{group} ({reason})"
                ));
            } else {
                return Err(format!(
                    "undeclared extra namelist &{group} in {loc} \
                     (no hook declares it as read)"
                ));
            }
        }
    }
    Ok(notes)
}
