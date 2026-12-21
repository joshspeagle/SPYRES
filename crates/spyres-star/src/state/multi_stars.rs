// SPDX-License-Identifier: GPL-3.0-or-later
//! Several stars evolved together in one run: a port of `do_run_multi_stars`
//! (`star/job/multi_stars_extras.inc:3-173`, MESA `26.4.1`).
//!
//! Upstream reads `&multi_stars_job` ([`crate::init::rn_parser::MultiStarsJob`]),
//! starts each star in turn (`:37-61`), then runs one evolve loop that
//! always steps the youngest unfinished star (`:66-89`, `select_youngest_star`
//! `:111-126`) until that star has reached `stopping_age`, every star has
//! finished, or a star ends abnormally (or normally, with
//! `stop_when_1st_finishes`). A star that terminates normally makes its
//! termination saves in its step (`terminate_normal_evolve_loop`,
//! `star/job/run_star_support.f90:252-257`). Every star then ends with
//! `result_reason = forced_stop` and `after_evolve_loop` (`:91-101`).
//!
//! The stars share the run's `LOGS` directory, as upstream's do: each star's
//! history writer replaces `history.data` on its first row and appends after
//! that (`star/private/history.f90:307-321`), so the file holds the rows of
//! all stars in the order the loop stepped them.

use std::path::Path;

use crate::controls::StarError;
use crate::init::job_init::{start_run1_star_outcome, InitModelOutcome};
use crate::init::rn_parser::MultiStarsJob;
use crate::inlist::parser::{InlistBundle, InlistLoadOptions};
use crate::inlist::runner::{
    StageRunReport, StageStepper, StarExtras, StarLogsOptions,
};
use crate::io::logs_writer::StarLogsWriter;
use crate::state::aux_hooks::ResultReason;
use crate::state::model::StarModel;

/// One star's result of [`run_multi_stars`].
pub(crate) struct MultiStarOutcome {
    /// The star's report (`termination_code = "forced_stop"` for a star the
    /// loop stopped before it terminated).
    pub report: StageRunReport,
    /// The star's final model.
    pub model: StarModel,
    /// Whether the star terminated through an extras hook.
    pub terminated_by_extras: bool,
    /// Whether the loop stopped the star before it terminated.
    pub forced_stop: bool,
}

/// `select_youngest_star` (`star/job/multi_stars_extras.inc:111-126`): the
/// first unfinished star whose `star_age` is below the running minimum,
/// starting from `age_min = 1d99`; `None` (upstream `0`) when no star
/// qualifies.
fn select_youngest_star(
    models: &[StarModel],
    star_done: &[bool],
) -> Option<usize> {
    let mut youngest = None;
    let mut age_min = 1.0e99_f64;
    for (i, model) in models.iter().enumerate() {
        if star_done[i] {
            continue;
        }
        if model.star_age < age_min {
            age_min = model.star_age;
            youngest = Some(i);
        }
    }
    youngest
}

/// Runs the stars of `job` as `do_run_multi_stars` does.
///
/// Args:
///     job: `&multi_stars_job` controls with the stars' entry inlists.
///     case_dir: Staged case directory.
///     load_opts: Inlist loading options.
///     logs_opts: History and profile output options.
///     extras: The case's extras; every star calls the same hooks, as each
///         upstream star installs the same `run_star_extras` procedures.
///     max_steps_per_stage: Smoke-mode step cap for each star.
///
/// Returns:
///     One [`MultiStarOutcome`] per star, in `inlist_names` order.
///
/// # Errors
/// Returns any error of a star's set-up or step (upstream's `failed(...)`
/// returns from the program, `:41-57,80`), and
/// [`StarError::InvalidInput`] when a star's `&star_job` set-up terminates the
/// run before its evolve loop, which `start_run1_star` does not do.
pub(crate) fn run_multi_stars(
    job: &MultiStarsJob,
    case_dir: &Path,
    load_opts: InlistLoadOptions,
    logs_opts: &StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    max_steps_per_stage: Option<usize>,
) -> Result<Vec<MultiStarOutcome>, StarError> {
    run_multi_stars_inner(
        job,
        None,
        case_dir,
        load_opts,
        logs_opts,
        extras,
        max_steps_per_stage,
    )
}

pub(crate) fn run_multi_stars_from_bundles(
    job: &MultiStarsJob,
    preloaded: &[InlistBundle],
    case_dir: &Path,
    logs_opts: &StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    max_steps_per_stage: Option<usize>,
) -> Result<Vec<MultiStarOutcome>, StarError> {
    if preloaded.len() != job.num_stars {
        return Err(StarError::InvalidInput(format!(
            "multi_stars_job expects {} preloaded bundles, got {}",
            job.num_stars,
            preloaded.len()
        )));
    }
    run_multi_stars_inner(
        job,
        Some(preloaded),
        case_dir,
        InlistLoadOptions::default(),
        logs_opts,
        extras,
        max_steps_per_stage,
    )
}

fn run_multi_stars_inner(
    job: &MultiStarsJob,
    preloaded: Option<&[InlistBundle]>,
    case_dir: &Path,
    load_opts: InlistLoadOptions,
    logs_opts: &StarLogsOptions<'_>,
    extras: &mut dyn StarExtras,
    max_steps_per_stage: Option<usize>,
) -> Result<Vec<MultiStarOutcome>, StarError> {
    let n = job.num_stars;
    // One `./star` process, so one step-dump stage; each star runs with its
    // 1-based id (`star/job/multi_stars_extras.inc:37-42`, `#748`).
    crate::io::stepdump::begin_stage();
    crate::io::phase_tap::begin_stage();
    // One process, so one rates state for all its stars (#1656).
    let rates_run = crate::micro::rates_run::RatesRunScope::enter_from_env()?;
    // One slot per star, filled as the star's inlists are read; each
    // star's stepper borrows its bundle for the rest of the run.
    let bundles: Vec<std::cell::OnceCell<InlistBundle>> =
        (0..n).map(|_| std::cell::OnceCell::new()).collect();

    // `:37-61`: `do_read_star_job_and_return_id` and `start_run1_star` for
    // each star in turn, before any star takes a step; `okay_to_restart =
    // restart_flag` (`:35`).
    let mut models: Vec<StarModel> = Vec::with_capacity(n);
    let mut writers: Vec<Option<StarLogsWriter>> = Vec::with_capacity(n);
    let mut steppers: Vec<StageStepper<'_>> = Vec::with_capacity(n);
    for (i, slot) in bundles.iter().enumerate() {
        let star_id = i + 1;
        let read = match preloaded {
            Some(list) => list[i].clone(),
            None => InlistBundle::from_file_in_case_dir_with_options(
                case_dir,
                &job.inlist_names[i],
                load_opts,
            )?,
        };
        let bundle = slot.get_or_init(|| read);
        rates_run.begin_star();
        let mut model =
            match crate::io::stepdump::with_star_id(star_id, || {
                start_run1_star_outcome(
                    bundle,
                    extras,
                    job.restart_flag,
                    &job.restart_names[i],
                )
            })? {
                InitModelOutcome::Model(m) => *m,
                InitModelOutcome::Terminate(reason) => {
                    return Err(StarError::InvalidInput(format!(
                        "star '{}' of a multi_stars_job run terminated during \
                         set-up ({reason}); start_run1_star returns to the \
                         evolve loop (star/job/multi_stars_extras.inc:50-54)",
                        bundle.entry_inlist
                    )));
                }
            };
        let mut writer = logs_opts
            .build_writer_with_extras(&mut model, case_dir, None, extras)?;
        // `id_str` is the star id once more than one star is allocated
        // (`star/private/do_one_utils.f90:300-304`); every star is allocated
        // before the first step (`star/job/multi_stars_extras.inc:37-61`).
        if n > 1 {
            if let Some(t) = model.aux.step_hist.terminal_output.as_mut() {
                t.star_id = Some(star_id);
            }
        }
        extras.set_logs_dir(writer.as_ref().map(StarLogsWriter::log_dir));
        let stepper = crate::io::stepdump::with_star_id(star_id, || {
            StageStepper::begin(
                &mut model,
                bundle,
                extras,
                max_steps_per_stage,
                writer.as_mut(),
            )
        })?;
        models.push(model);
        writers.push(writer);
        steppers.push(stepper);
    }

    // `:66-89`.
    let mut star_done = vec![false; n];
    // `i == 0` from `select_youngest_star` exits the loop (`:69-70`).
    while let Some(i) = select_youngest_star(&models, &star_done) {
        if models[i].star_age >= job.stopping_age {
            println!(" stars have reached stopping age");
            break;
        }
        let star_id = i + 1;
        let stopped = crate::io::stepdump::with_star_id(star_id, || {
            steppers[i].step(&mut models[i], extras, writers[i].as_mut())
        })?;
        if stopped {
            // `:82-87`: a normal result marks the star finished, and the
            // loop goes on unless `stop_when_1st_finishes`; any other
            // result ends the loop.
            if models[i].aux.step_hist.result_reason != ResultReason::Normal {
                break;
            }
            // `terminate_normal_evolve_loop` inside the star's step
            // (`star/job/run_star_support.f90:252-257,768-825`), so the
            // star's termination saves come before the other stars' later
            // steps; its `after_evolve_loop` waits for the end of the run.
            crate::io::stepdump::with_star_id(star_id, || {
                steppers[i].termination_saves(
                    &mut models[i],
                    extras,
                    writers[i].as_mut(),
                )
            })?;
            star_done[i] = true;
            if job.stop_when_1st_finishes {
                break;
            }
        }
    }

    // `:91-101`: `result_reason = forced_stop` and `after_evolve_loop` for
    // every star, in order. A finished star's termination saves already ran
    // in its step, so `finish` does not repeat them; `after_evolve_loop` with
    // `forced_stop` skips its normal-result block (`star/job/
    // run_star_support.f90:883`).
    let mut out = Vec::with_capacity(n);
    for (i, (stepper, mut model)) in
        steppers.into_iter().zip(models).enumerate()
    {
        let star_id = i + 1;
        let forced_stop = !stepper.is_done();
        let (report, terminated_by_extras) =
            crate::io::stepdump::with_star_id(star_id, || {
                if forced_stop {
                    stepper.finish_forced_stop(&mut model, extras)
                } else {
                    stepper.finish(&mut model, extras)
                }
            })?;
        out.push(MultiStarOutcome {
            report,
            model,
            terminated_by_extras,
            forced_stop,
        });
    }
    Ok(out)
}
