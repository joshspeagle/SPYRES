// SPDX-License-Identifier: GPL-3.0-or-later
//! The run a star belongs to (#1656).
//!
//! Upstream's rates caches and `approx21` positions are process globals, so
//! every star of one `./star` (or `./binary`) process shares them, and each
//! `do_one` of a test case is a new process. A [`RatesRunScope`] stands for
//! one such process: stars built while it is entered join its
//! [`RatesRun`], and when it ends it appends what the run did with the
//! rate-table cache to the file `SPYRES_RATES_CACHE_REPORT` names, one JSON
//! object per line, for the harness to record.

use std::cell::{Cell, RefCell};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use spyres_net::{NetGeneralInfo, RateTableCache, RatesRun};

use crate::controls::StarError;

thread_local! {
    static CURRENT: RefCell<Vec<RatesRun>> = const { RefCell::new(Vec::new()) };
    static CURRENT_STAR: Cell<Option<u64>> = const { Cell::new(None) };
}

static NEXT_NET_DEFINITION: AtomicU64 = AtomicU64::new(1);

/// A new id for a definition of a star's net: each star defines its own net
/// (`star/private/net.f90:589-691`), and again whenever it changes net.
#[must_use]
pub fn next_net_definition() -> u64 {
    NEXT_NET_DEFINITION.fetch_add(1, Ordering::Relaxed)
}

/// The net definition of the star being built: models a star's
/// initialisation creates share it, so only [`next_net_definition`] at a
/// change of net defines the net again.
#[must_use]
pub fn star_net_definition() -> u64 {
    CURRENT_STAR
        .with(Cell::get)
        .unwrap_or_else(next_net_definition)
}

/// Starts building the next star of the current run, which defines its
/// own net.
pub fn begin_star() {
    CURRENT_STAR.with(|c| c.set(Some(next_net_definition())));
}

/// The run of the innermost [`RatesRunScope`] on this thread, or else a run
/// of its own with no rate-table cache.
#[must_use]
pub fn current_rates_run() -> RatesRun {
    CURRENT
        .with(|c| c.borrow().last().cloned())
        .unwrap_or_else(RatesRun::uncached)
}

/// Fills the rate-table cache of [`RatesRun::from_env`] with the tables of
/// `net_names`, without evolving a model (#1656).
///
/// Each net is defined in one run through
/// [`NetGeneralInfo::from_name_or_dir_in_run`], whose table build
/// (`do_make_rate_tables`, `rates/private/rates_support.f90:182-317`) reads
/// the tables the cache holds and creates and writes the rest. The harness
/// calls this before a judged run so that run starts from the warm cache a
/// MESA test suite runs from. Without a case's `filename_of_special_rate`
/// overrides this can only create more `which = 1` tables than the case
/// would, never fewer.
///
/// # Errors
/// The cache directory cannot be created, or a net cannot be read or built.
pub fn prewarm_rate_tables(
    net_names: &[String],
    search_dir: Option<&std::path::Path>,
) -> Result<usize, StarError> {
    let run =
        RatesRun::from_env().map_err(|e| StarError::IoError(e.to_string()))?;
    for name in net_names {
        NetGeneralInfo::from_name_or_dir_in_run(name, search_dir, &[], &run)
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "pre-warming the rates cache for '{name}': {e}"
                ))
            })?;
    }
    let summary = run
        .cache_summary()
        .map_err(|e| StarError::IoError(e.to_string()))?;
    Ok(summary.created.iter().filter(|c| c.which == 1).count())
}

/// Runs `f` on the current thread with `RatesRunScope::enter_from_env`
/// resolving its rate-table cache to `cache_dir` instead of reading
/// `SPYRES_RATES_CACHE` or the user's persisted cache directory (#1656).
pub fn with_pinned_rates_cache_dir<R>(
    cache_dir: impl AsRef<std::path::Path>,
    f: impl FnOnce() -> R,
) -> R {
    RatesRun::with_cache_override(
        RateTableCache::Dir(cache_dir.as_ref().to_path_buf()),
        f,
    )
}

/// One program run: see the module documentation.
pub struct RatesRunScope {
    run: RatesRun,
}

impl RatesRunScope {
    /// Enters a run using the rate-table cache of [`RatesRun::from_env`].
    ///
    /// # Errors
    /// The cache directory cannot be created.
    pub fn enter_from_env() -> Result<Self, StarError> {
        let run = RatesRun::from_env()
            .map_err(|e| StarError::IoError(e.to_string()))?;
        Ok(Self::enter(run))
    }

    /// Enters `run`.
    #[must_use]
    pub fn enter(run: RatesRun) -> Self {
        CURRENT.with(|c| c.borrow_mut().push(run.clone()));
        let scope = Self { run };
        scope.begin_star();
        scope
    }

    /// Starts building the next star of the run ([`begin_star`]).
    pub fn begin_star(&self) {
        begin_star();
    }

    /// The run.
    #[must_use]
    pub const fn run(&self) -> &RatesRun {
        &self.run
    }

    fn report(&self) -> Option<String> {
        let s = self.run.cache_summary().ok()?;
        let cache = match &s.cache {
            RateTableCache::Off => "off".to_string(),
            RateTableCache::Dir(d) => d.display().to_string(),
        };
        let created: Vec<String> = s
            .created
            .iter()
            .filter(|c| c.which == 1)
            .map(|c| format!("\"{}\"", c.name))
            .collect();
        Some(format!(
            "{{\"cache\": \"{}\", \"definitions\": {}, \"read_from_cache\": {}, \"created_total\": {}, \"created_cacheable\": [{}]}}",
            cache.replace('\\', "\\\\").replace('"', "\\\""),
            s.definitions,
            s.read_from_cache,
            s.created.len(),
            created.join(", ")
        ))
    }
}

impl Drop for RatesRunScope {
    fn drop(&mut self) {
        CURRENT.with(|c| {
            let _ = c.borrow_mut().pop();
        });
        CURRENT_STAR.with(|c| c.set(None));
        let Some(path) = std::env::var_os("SPYRES_RATES_CACHE_REPORT")
            .filter(|p| !p.is_empty())
        else {
            return;
        };
        if let Some(line) = self.report() {
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = writeln!(f, "{line}");
            }
        }
    }
}
