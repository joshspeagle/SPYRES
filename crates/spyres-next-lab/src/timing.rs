// SPDX-License-Identifier: GPL-3.0-or-later
//! In-process timing of `spyres`-engine runs (`I0.4`, `#2214`).
//!
//! A timed run records wall time ([`std::time::Instant`]), the engine's
//! work counters ([`CostCounters`], total and wasted, see
//! [`CostCounters::wasted_fraction`]) and the peak resident set size of the
//! process. Each run writes a `run_started` row before any work and a
//! `run_finished` row after it, under the standard registration
//! [`registration`] (experiment [`EXPERIMENT`]).
//!
//! **Peak RSS.** On Linux the peak is `VmHWM` of `/proc/self/status`, in
//! KiB. It is a process-lifetime high-water mark, so before each repeat
//! [`reset_peak_rss`] writes `5` to `/proc/self/clear_refs`, which resets
//! it to the current RSS. When the reset is refused, the recorded peak
//! covers everything the process did before the run as well, and the run
//! says so (`peak_rss_reset = false`). Elsewhere the peak is not measured.
//!
//! The frozen `mesa-26.4.1` engine is never timed here: it is measured from
//! outside, as a child process, by the Python harness
//! (`spyres.lab.timing`).

use std::collections::BTreeMap;
use std::time::Instant;

use spyres_next_num::CostCounters;

use crate::json::Value;
use crate::ledger::{
    cost_map, parse_lines, utc_now, CostMap, Ledger, LedgerError, Named,
    Registration, Row,
};

/// Experiment id of the standard in-process timing registration.
pub const EXPERIMENT: &str = "lab-time/spyres";

/// The one arm of [`EXPERIMENT`]; the recipe is recorded per run.
pub const ARM: &str = "spyres";

/// Author recorded in the standard registration.
pub const AUTHOR: &str = "spyres-lab time";

/// Prefix of the wasted-work entries in a run's cost map.
pub const WASTED_PREFIX: &str = "wasted_";

/// The standard timing registration, stamped `registered_at`.
///
/// Its hypothesis is the repeatability requirement of `#2214`: repeated
/// runs at a fixed thread count agree to a coefficient of variation of
/// wall time below 5%.
#[must_use]
pub fn registration(registered_at: &str) -> Registration {
    Registration {
        experiment: EXPERIMENT.to_owned(),
        hypothesis: "In-process timing of a spyres-engine recipe at a fixed \
                     thread count is repeatable: the coefficient of \
                     variation of wall time over the repeats of one \
                     invocation is below 5%."
            .to_owned(),
        arms: vec![Named::new(
            ARM,
            "the spyres engine run in process by spyres-lab; the recipe, \
             policy, step count and thread count are in each run's recipe",
        )],
        metrics: vec![
            Named::new("wall_s", "wall time of the run (s); lower is better"),
            Named::new(
                "peak_rss_kib",
                "peak resident set size of the process (KiB), or null \
                 where not measured; lower is better",
            ),
            Named::new(
                "peak_rss_reset",
                "true when the peak RSS was reset before the run, so the \
                 peak covers this run only",
            ),
            Named::new(
                "wasted_work_fraction",
                "zone-iterations in rejected tries over all zone-iterations, \
                 or null before any; lower is better",
            ),
            Named::new("repeat", "index of the repeat (0-based)"),
            Named::new("threads", "thread count the run was pinned to"),
        ],
        kill_criterion: "A coefficient of variation of wall time of 5% or \
                         more over 3 repeats at a fixed thread count: \
                         in-process timings are then not used for speed \
                         claims until the noise source is found."
            .to_owned(),
        author: AUTHOR.to_owned(),
        registered_at: registered_at.to_owned(),
    }
}

/// Returns the hash of the standard registration in `ledger`, registering
/// it now if the ledger has none.
///
/// An existing registration of [`EXPERIMENT`] is reused only if its stored
/// hash matches its fields and its arms and metrics are those of
/// [`registration`]; otherwise this refuses rather than running under a
/// registration that does not list what the run reports.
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

/// Reads a `key:   <n> kB` line of a `/proc/<pid>/status` text, in KiB.
#[must_use]
pub fn parse_status_kib(status: &str, key: &str) -> Option<u64> {
    status.lines().find_map(|line| {
        let rest = line.strip_prefix(key)?.strip_prefix(':')?;
        let mut parts = rest.split_whitespace();
        let value = parts.next()?.parse().ok()?;
        (parts.next() == Some("kB")).then_some(value)
    })
}

/// Peak resident set size of this process (`VmHWM`, KiB), or `None` where
/// `/proc/self/status` is not available.
#[must_use]
pub fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_status_kib(&status, "VmHWM")
}

/// Current resident set size of this process (`VmRSS`, KiB), or `None`
/// where `/proc/self/status` is not available.
#[must_use]
pub fn current_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_status_kib(&status, "VmRSS")
}

/// Resets the peak RSS of this process to its current RSS (Linux
/// `clear_refs` value `5`); returns whether the kernel accepted it.
#[must_use]
pub fn reset_peak_rss() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

/// Mean, sample standard deviation and coefficient of variation of a set
/// of repeated measurements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spread {
    /// Number of measurements.
    pub n: usize,
    /// Arithmetic mean.
    pub mean: f64,
    /// Sample standard deviation (divisor `n - 1`), or `None` for `n < 2`.
    pub sd: Option<f64>,
    /// `sd / mean`, or `None` for `n < 2` or a zero mean.
    pub cv: Option<f64>,
}

impl Spread {
    /// The spread of `xs`, or `None` when `xs` is empty or holds a
    /// non-finite value.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // repeat counts are tiny
    pub fn of(xs: &[f64]) -> Option<Self> {
        if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let n = xs.len();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let sd = (n >= 2).then(|| {
            let ss: f64 = xs.iter().map(|x| (x - mean) * (x - mean)).sum();
            (ss / (n - 1) as f64).sqrt()
        });
        let cv = sd.filter(|_| mean != 0.0).map(|s| s / mean.abs());
        Some(Self { n, mean, sd, cv })
    }
}

/// What one timed in-process run measured.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedRun {
    /// Wall time of the run (s).
    pub wall_s: f64,
    /// Total work of the run.
    pub work: CostCounters,
    /// Work in tries that were not accepted.
    pub wasted: CostCounters,
    /// Peak RSS (KiB), when measured.
    pub peak_rss_kib: Option<u64>,
    /// Whether the peak RSS was reset before the run.
    pub peak_rss_reset: bool,
}

impl TimedRun {
    /// Times `run`, which does the work and returns the total and wasted
    /// counters.
    ///
    /// # Errors
    ///
    /// Returns the error of `run`.
    pub fn measure<E>(
        run: impl FnOnce() -> Result<(CostCounters, CostCounters), E>,
    ) -> Result<Self, E> {
        let peak_rss_reset = reset_peak_rss();
        let t0 = Instant::now();
        let (work, wasted) = run()?;
        let wall_s = t0.elapsed().as_secs_f64();
        Ok(Self {
            wall_s,
            work,
            wasted,
            peak_rss_kib: peak_rss_kib(),
            peak_rss_reset,
        })
    }

    /// The ledger cost map: every counter of [`TimedRun::work`], plus
    /// every counter of [`TimedRun::wasted`] prefixed by
    /// [`WASTED_PREFIX`].
    #[must_use]
    pub fn cost(&self) -> CostMap {
        let mut map = cost_map(&self.work);
        for (k, v) in cost_map(&self.wasted) {
            map.insert(format!("{WASTED_PREFIX}{k}"), v);
        }
        map
    }

    /// The ledger metrics of this run as repeat `repeat` at `threads`
    /// threads (names as in [`registration`]).
    #[must_use]
    pub fn metrics(
        &self,
        repeat: usize,
        threads: usize,
    ) -> BTreeMap<String, Value> {
        let int = |n: u64| Value::Int(i64::try_from(n).unwrap_or(i64::MAX));
        let usize_int = |n: usize| int(u64::try_from(n).unwrap_or(u64::MAX));
        [
            ("wall_s", Value::Float(self.wall_s)),
            ("peak_rss_kib", self.peak_rss_kib.map_or(Value::Null, int)),
            ("peak_rss_reset", Value::Bool(self.peak_rss_reset)),
            (
                "wasted_work_fraction",
                self.work
                    .wasted_fraction(&self.wasted)
                    .map_or(Value::Null, Value::Float),
            ),
            ("repeat", usize_int(repeat)),
            ("threads", usize_int(threads)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_status_kib, Spread};

    #[test]
    fn status_lines_parse_in_kib_and_reject_other_units() {
        let status = "Name:\tspyres-lab\nVmPeak:\t  20000 kB\n\
                      VmHWM:\t   1234 kB\nVmRSS:\t    999 kB\nThreads:\t1\n";
        assert_eq!(parse_status_kib(status, "VmHWM"), Some(1234));
        assert_eq!(parse_status_kib(status, "VmRSS"), Some(999));
        assert_eq!(parse_status_kib(status, "Threads"), None);
        assert_eq!(parse_status_kib(status, "VmSwap"), None);
        assert_eq!(parse_status_kib("VmHWMX:\t5 kB\n", "VmHWM"), None);
    }

    #[test]
    fn spread_uses_the_sample_standard_deviation() {
        // 1, 2, 3: mean 2, sample variance 1, so sd 1 and cv 0.5 exactly.
        let s = Spread::of(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!((s.n, s.mean, s.sd, s.cv), (3, 2.0, Some(1.0), Some(0.5)));
        let one = Spread::of(&[4.0]).unwrap();
        assert_eq!((one.sd, one.cv), (None, None));
        assert_eq!(Spread::of(&[]), None);
        assert_eq!(Spread::of(&[1.0, f64::NAN]), None);
        assert_eq!(Spread::of(&[0.0, 0.0]).unwrap().cv, None);
    }
}
