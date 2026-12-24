// SPDX-License-Identifier: GPL-3.0-or-later
//! The `spyres-lab toy` command (`I0.11`, `#2221`).
//!
//! ```text
//! spyres-lab toy run --mass M --out DIR [--mesh-coeff C] [--dt-coeff C]
//!                    [--stop tams|tams+10] [--policy exact|fast]
//!                    [--ledger PATH]
//! spyres-lab toy converge --mass M --out DIR [--coeffs 1,0.5,0.25,0.125]
//!                    [--axis both|mesh|dt] [--policy exact|fast]
//!                    [--ledger PATH]
//! ```
//!
//! `run` evolves one toy star ([`spyres_next_toy`]) from its ZAMS-like
//! start and writes `DIR/LOGS/history.data` (six-line MESA layout) and
//! `DIR/run.json`, which the drift scorer's extractor reads. `converge`
//! runs a resolution ladder to the TAMS, one run per coefficient, into
//! `DIR/c<coeff>/`: `--axis both` scales the mesh and step coefficients
//! together, `mesh` and `dt` scale one with the other held at 1. The
//! observed orders are computed from those directories by the drift
//! extractor and `scripts/lab/toy_convergence.py`.
//!
//! Every run writes `run_started` and `run_finished` rows under the
//! registration [`registration`] (experiment [`EXPERIMENT`]), with the
//! engine's cost counters, wall time, peak RSS and the native clocks.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use spyres_next_num::{CostCounters, Exact, Fast};
use spyres_next_toy::time::LieSplitting;
use spyres_next_toy::{evolve, RunOutput, ToyConfig, ToyError};

use crate::json::Value;
use crate::ledger::{
    parse_lines, resolve_path, utc_now, ExitStatus, Ledger, LedgerError, Named,
    Registration, Row, RunEnd, RunStart,
};
use crate::timing::TimedRun;

/// Experiment id of the toy-star registration.
pub const EXPERIMENT: &str = "lab-toy/convergence";

/// The one arm of [`EXPERIMENT`]; mass and resolution are in each run's
/// recipe.
pub const ARM: &str = "toy-baseline";

/// Usage text of the `toy` command.
pub const USAGE: &str =
    "  spyres-lab toy run --mass M --out DIR [--mesh-coeff C] \
[--dt-coeff C] [--stop tams|tams+10] [--policy exact|fast] [--ledger PATH]
  spyres-lab toy converge --mass M --out DIR [--coeffs 1,0.5,0.25,0.125] \
[--axis both|mesh|dt] [--policy exact|fast] [--ledger PATH]";

/// The toy-star registration, stamped `registered_at`.
#[must_use]
pub fn registration(registered_at: &str) -> Registration {
    Registration {
        experiment: EXPERIMENT.to_owned(),
        hypothesis: "The toy-star baseline converges to its self-converged \
                     reference as the mesh and step coefficients are halved \
                     together, with an observed order of at least 0.5 in \
                     the age, luminosity and effective temperature at \
                     central hydrogen 0.5 and at the TAMS."
            .to_owned(),
        arms: vec![Named::new(
            ARM,
            "the toy recipe of spyres-next-toy (Lagrangian backward Euler, \
             split burn and mixing, split/merge mesh every step); mass, \
             coefficients and stopping point are in each run's recipe",
        )],
        metrics: vec![
            Named::new("wall_s", "wall time of the run (s); lower is better"),
            Named::new(
                "peak_rss_kib",
                "peak resident set size of the process (KiB), or null",
            ),
            Named::new(
                "peak_rss_reset",
                "true when the peak RSS covers this run only",
            ),
            Named::new(
                "wasted_work_fraction",
                "zone-iterations in rejected tries over all, or null",
            ),
            Named::new("steps", "accepted evolution steps"),
            Named::new(
                "relax_steps",
                "accepted steps relaxing the start model",
            ),
            Named::new("final_zones", "cells at the end of the run"),
            Named::new("t_tams_yr", "age at central hydrogen 1e-4 (yr)"),
            Named::new(
                "t_xc_half_yr",
                "age at central hydrogen 0.5, linear between rows (yr)",
            ),
            Named::new("termination", "termination code of the run"),
        ],
        kill_criterion: "An observed order below 0.5 in any of the six \
                         clock observables between the two finest ladder \
                         levels, or a reference that moves by more than \
                         the baseline's own error when refined once more: \
                         the baseline is then not converging and is not \
                         used as a test bed until the cause is found."
            .to_owned(),
        author: "spyres-lab toy".to_owned(),
        registered_at: registered_at.to_owned(),
    }
}

/// Returns the hash of the toy registration in `ledger`, registering it
/// now if the ledger has none.
///
/// # Errors
///
/// Returns [`LedgerError::Invalid`] when the ledger holds a different or
/// altered registration of [`EXPERIMENT`], and [`LedgerError::Io`] when
/// the ledger cannot be read or written.
pub fn ensure_registered(ledger: &Ledger) -> Result<String, LedgerError> {
    let text = ledger.read_text()?;
    let standard = registration(&utc_now());
    for (_, row) in parse_lines(&text) {
        if let Ok(Row::Registration { registration, hash }) = row {
            if registration.experiment != EXPERIMENT {
                continue;
            }
            if registration.hash() != hash
                || registration.arms != standard.arms
                || registration.metrics != standard.metrics
            {
                return Err(LedgerError::Invalid(format!(
                    "the ledger's registration of `{EXPERIMENT}` differs \
                     from the standard one; use a fresh ledger"
                )));
            }
            return Ok(hash);
        }
    }
    ledger.register(&standard)
}

/// Which coefficients a ladder scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis {
    Both,
    Mesh,
    Dt,
}

/// Options of one `toy` invocation.
#[derive(Debug, Clone, PartialEq)]
struct Options {
    converge: bool,
    mass: f64,
    out: PathBuf,
    mesh_coeff: f64,
    dt_coeff: f64,
    stop_at_tams: bool,
    coeffs: Vec<f64>,
    axis: Axis,
    fast: bool,
    ledger: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut it = args.iter();
    let converge = match it.next().map(String::as_str) {
        Some("run") => false,
        Some("converge") => true,
        Some(other) => return Err(format!("unknown toy action `{other}`")),
        None => {
            return Err("`toy` needs an action (`run` or `converge`)".to_owned())
        }
    };
    let mut o = Options {
        converge,
        mass: f64::NAN,
        out: PathBuf::new(),
        mesh_coeff: 1.0,
        dt_coeff: 1.0,
        stop_at_tams: converge,
        coeffs: vec![1.0, 0.5, 0.25, 0.125],
        axis: Axis::Both,
        fast: false,
        ledger: None,
    };
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("`{flag}` needs a value"))
        };
        let num = |s: &str| -> Result<f64, String> {
            let v: f64 = s.parse().map_err(|e| format!("`{flag}`: {e}"))?;
            if v.is_finite() && v > 0.0 {
                Ok(v)
            } else {
                Err(format!("`{flag}` must be positive"))
            }
        };
        match flag.as_str() {
            "--mass" => o.mass = num(&value()?)?,
            "--out" => o.out = PathBuf::from(value()?),
            "--mesh-coeff" if !converge => o.mesh_coeff = num(&value()?)?,
            "--dt-coeff" if !converge => o.dt_coeff = num(&value()?)?,
            "--stop" if !converge => {
                o.stop_at_tams = match value()?.as_str() {
                    "tams" => true,
                    "tams+10" => false,
                    s => return Err(format!("unknown stop `{s}`")),
                };
            }
            "--coeffs" if converge => {
                o.coeffs =
                    value()?.split(',').map(num).collect::<Result<_, _>>()?;
            }
            "--axis" if converge => {
                o.axis = match value()?.as_str() {
                    "both" => Axis::Both,
                    "mesh" => Axis::Mesh,
                    "dt" => Axis::Dt,
                    s => return Err(format!("unknown axis `{s}`")),
                };
            }
            "--policy" => {
                o.fast = match value()?.as_str() {
                    "exact" => false,
                    "fast" => true,
                    s => return Err(format!("unknown policy `{s}`")),
                };
            }
            "--ledger" => o.ledger = Some(PathBuf::from(value()?)),
            _ => return Err(format!("unknown option `{flag}`")),
        }
    }
    if o.mass.is_nan() {
        return Err("`--mass` is required".to_owned());
    }
    if o.out.as_os_str().is_empty() {
        return Err("`--out` is required".to_owned());
    }
    if o.coeffs.is_empty() {
        return Err("`--coeffs` needs at least one value".to_owned());
    }
    Ok(o)
}

fn int(n: u64) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

/// Age (yr) at which central hydrogen first falls to `xc`, linear between
/// the bracketing history rows, or `None` if it never does.
fn age_at_xc(out: &RunOutput, xc: f64) -> Option<f64> {
    out.history.windows(2).find_map(|w| {
        let (a, b) = (w[0], w[1]);
        (a.center_h1 > xc && b.center_h1 <= xc).then(|| {
            let f = (a.center_h1 - xc) / (a.center_h1 - b.center_h1);
            a.star_age + f * (b.star_age - a.star_age)
        })
    })
}

/// Runs one configuration between its ledger rows and writes its outputs.
fn run_one(
    cfg: &ToyConfig,
    fast: bool,
    dir: &Path,
    ledger: &Ledger,
    hash: &str,
) -> Result<bool, String> {
    let io = |e: LedgerError| format!("{}: {e}", ledger.path().display());
    let recipe = Value::Object(BTreeMap::from([
        ("dt_coeff".to_owned(), Value::Float(cfg.dt_coeff)),
        ("engine".to_owned(), Value::from("spyres")),
        ("mass_msun".to_owned(), Value::Float(cfg.mass_msun)),
        ("mesh_coeff".to_owned(), Value::Float(cfg.mesh.coeff)),
        (
            "policy".to_owned(),
            Value::from(if fast { "fast" } else { "exact" }),
        ),
        ("recipe".to_owned(), Value::from("toy-baseline")),
        (
            "stop".to_owned(),
            Value::from(if cfg.stop_at_tams { "tams" } else { "tams+10" }),
        ),
        ("threads".to_owned(), int(1)),
    ]));
    let start = RunStart::begin(EXPERIMENT, hash, ARM, recipe);
    ledger.start_run(&start).map_err(io)?;
    let mut output: Option<RunOutput> = None;
    let timed = TimedRun::measure(
        || -> Result<(CostCounters, CostCounters), ToyError> {
            let out = if fast {
                evolve::<Fast>(cfg)?
            } else {
                evolve::<Exact>(cfg)?
            };
            let w = (out.work, out.wasted);
            output = Some(out);
            Ok(w)
        },
    );
    let (end, ok) = match (&timed, &output) {
        (Ok(t), Some(out)) => {
            let mut metrics = t.metrics(0, 1);
            metrics.remove("repeat");
            metrics.remove("threads");
            metrics.insert("steps".to_owned(), int(out.work.steps));
            metrics.insert("relax_steps".to_owned(), int(out.relax_steps));
            metrics.insert(
                "final_zones".to_owned(),
                int(u64::try_from(out.final_state.n_zones())
                    .unwrap_or(u64::MAX)),
            );
            metrics.insert("t_tams_yr".to_owned(), Value::Float(out.t_tams_yr));
            metrics.insert(
                "t_xc_half_yr".to_owned(),
                age_at_xc(out, 0.5).map_or(Value::Null, Value::Float),
            );
            metrics
                .insert("termination".to_owned(), Value::from(out.termination));

            let meta = [
                ("wall_s", format!("{:e}", t.wall_s)),
                ("ledger_run", format!("\"{}\"", start.run)),
                ("relax_steps", out.relax_steps.to_string()),
                ("tries", out.work.tries.to_string()),
                ("iterations", out.work.iterations.to_string()),
                ("zone_iterations", out.work.zone_iterations.to_string()),
                ("final_zones", out.final_state.n_zones().to_string()),
                // Not a ledger metric: adding one would change the toy
                // registration that existing ledgers hold.
                ("split_error", format!("\"{}\"", LieSplitting::ESTIMATE)),
            ];
            out.write(dir, &meta)
                .map_err(|e| format!("{}: {e}", dir.display()))?;
            println!(
                "{}: {} Msun, mesh {} dt {}: {} steps, {} zones at end, t_TAMS \
                 {:.6e} yr, wall {:.2} s ({}); splitting error {}",
                dir.display(),
                cfg.mass_msun,
                cfg.mesh.coeff,
                cfg.dt_coeff,
                out.work.steps,
                out.final_state.n_zones(),
                out.t_tams_yr,
                t.wall_s,
                out.termination,
                LieSplitting::ESTIMATE,
            );
            (
                RunEnd::finish(&start, ExitStatus::Ok, Some(t.cost()), metrics),
                true,
            )
        }
        (Err(e), _) => {
            eprintln!("spyres-lab: {}: run failed: {e}", dir.display());
            (
                RunEnd::finish(
                    &start,
                    ExitStatus::Failed,
                    None,
                    BTreeMap::new(),
                ),
                false,
            )
        }
        (Ok(_), None) => unreachable!("a successful run stores its output"),
    };
    ledger.finish_run(&end).map_err(io)?;
    Ok(ok)
}

/// Directory label of a ladder coefficient (`c0.125`).
fn label(c: f64) -> String {
    format!("c{c}")
}

/// Runs `spyres-lab toy <args>`; returns the process exit status (0 when
/// every run finished, 1 when one failed).
///
/// # Errors
///
/// Returns a message for usage errors and ledger or output I/O failures.
pub fn run(args: &[String]) -> Result<u8, String> {
    let o = parse(args).map_err(|e| format!("{e}\nusage:\n{USAGE}"))?;
    let ledger = Ledger::new(resolve_path(o.ledger.as_deref()));
    let hash = ensure_registered(&ledger)
        .map_err(|e| format!("{}: {e}", ledger.path().display()))?;
    let mut base = ToyConfig::baseline(o.mass);
    base.stop_at_tams = o.stop_at_tams;
    let mut all_ok = true;
    if o.converge {
        for &c in &o.coeffs {
            let (mc, dc) = match o.axis {
                Axis::Both => (c, c),
                Axis::Mesh => (c, 1.0),
                Axis::Dt => (1.0, c),
            };
            let cfg = base.clone().with_resolution(mc, dc);
            all_ok &=
                run_one(&cfg, o.fast, &o.out.join(label(c)), &ledger, &hash)?;
        }
    } else {
        let cfg = base.with_resolution(o.mesh_coeff, o.dt_coeff);
        all_ok &= run_one(&cfg, o.fast, &o.out, &ledger, &hash)?;
    }
    Ok(u8::from(!all_ok))
}

#[cfg(test)]
mod tests {
    use super::{parse, registration, Axis};

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn options_parse_with_defaults_and_refuse_bad_input() {
        let o = parse(&args("run --mass 1.3 --out d")).unwrap();
        assert_eq!(
            (o.mesh_coeff, o.dt_coeff, o.stop_at_tams),
            (1.0, 1.0, false)
        );
        let o =
            parse(&args("converge --mass 16 --out d --coeffs 1,0.5 --axis dt"))
                .unwrap();
        assert_eq!(
            (o.coeffs.clone(), o.axis, o.stop_at_tams),
            (vec![1.0, 0.5], Axis::Dt, true)
        );
        assert!(parse(&args("run --out d")).is_err());
        assert!(parse(&args("run --mass 1.3")).is_err());
        assert!(parse(&args("run --mass -1 --out d")).is_err());
        assert!(parse(&args("run --mass 1 --out d --coeffs 1")).is_err());
        assert!(
            parse(&args("converge --mass 1 --out d --mesh-coeff 1")).is_err()
        );
        assert!(parse(&args("walk --mass 1 --out d")).is_err());
    }

    #[test]
    fn registration_is_valid() {
        registration("2026-12-24T00:00:00.000000Z").check().unwrap();
    }
}
