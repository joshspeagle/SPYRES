// SPDX-License-Identifier: GPL-3.0-or-later
//! Run-scoped rates state (#1656).
//!
//! Upstream keeps four lazily filled caches as process globals
//! (`rates/public/rates_def.f90:288-290`): `reaction_is_reverse`,
//! `reaction_reaclib_lo`, `reaction_reaclib_hi` and `reverse_reaction_id`.
//! Defining a net writes `reverse_reaction_id` (the net-file pairs,
//! `net/private/net_initialize.f90:785-951`, and `check_pair`, `:1393-1409`)
//! and creating a rate table that is not in the rate-table cache fills all
//! four (`rates/private/raw_rates.f90:1032-1120`). `set_reaction_kinds`
//! (`net_initialize.f90:1454`) then orders every net defined later from
//! what earlier definitions left behind, and the `approx21` reaction
//! positions are module globals that the last `approx21` net defined sets
//! (`net/private/net_approx21.f90:74-140, 2981-3159`).
//!
//! [`RatesRun`] holds that state for one run: one `star`, `binary` or
//! `astero` program, shared by all its stars. The rate-table cache of
//! `rates/private/rates_support.f90:182-514` decides which tables a
//! definition creates; [`RateTableCache`] says where it lives.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use spyres_rates::{OtherRateGet, RatesCatalog};

use crate::approx21::Approx21Indices;
use crate::types::NetError;

thread_local! {
    static CACHE_OVERRIDE: RefCell<Vec<RateTableCache>> =
        const { RefCell::new(Vec::new()) };
}

struct CacheOverrideGuard;

impl Drop for CacheOverrideGuard {
    fn drop(&mut self) {
        CACHE_OVERRIDE.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

/// Shared `approx21` positions: the module globals of
/// `net/private/net_approx21.f90:38-140`.
pub type SharedApprox21 = Arc<RwLock<Option<Approx21Indices>>>;

/// Where a run keeps its rate-table cache (`rates_use_cache`,
/// `rates_cache_dir`, `rates/public/rates_def.f90:270-276`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RateTableCache {
    /// `rates_use_cache = .false.`: every definition creates every table.
    Off,
    /// `rates_use_cache = .true.` with this `rates_cache_dir`.
    Dir(PathBuf),
}

/// A table a definition created (`do_make_rate_tables`,
/// `rates/private/rates_support.f90:218-222`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreatedTable {
    /// Reaction name.
    pub name: String,
    /// `which` of `write_reaction_to_cache` (`rates_support.f90:478-485`):
    /// `1` for a table later runs read back, `0` for a rate table or the
    /// reverse of one, which is never read (`rates_support.f90:376-380`).
    pub which: i32,
}

/// The lazily filled caches of `rates/public/rates_def.f90:288-290`, keyed
/// by reaction name (a name has one id for the whole run).
#[derive(Debug, Default, Clone)]
pub(crate) struct LazyRates {
    /// `reaction_is_reverse`: `0` unknown, `-1` not a reverse handle, else
    /// the `reverse_dict` index.
    pub(crate) is_reverse: HashMap<String, i32>,
    /// `reaction_reaclib_lo`, `reaction_reaclib_hi`.
    pub(crate) lo_hi: HashMap<String, (usize, usize)>,
    /// `reverse_reaction_id` (absent is `0`).
    pub(crate) reverse_id: HashMap<String, String>,
}

/// The state behind a [`RatesRun`].
#[derive(Debug)]
pub struct RatesRunState {
    pub(crate) lazy: LazyRates,
    /// Reactions a net added beyond `reactions.list`, in id order
    /// (`increase_num_reactions`, `rates/private/rates_initialize.f90:1143`).
    dynamic: Vec<String>,
    cache: RateTableCache,
    cache_suffix: Option<String>,
    created: Vec<CreatedTable>,
    read_from_cache: usize,
    definitions: usize,
    /// `rates_other_rate_get` (`rates/public/rates_def.f90:797`).
    other_rate_get: Option<Arc<dyn OtherRateGet>>,
}

static NEXT_RUN_ID: AtomicU64 = AtomicU64::new(1);

/// Handle on one run's rates state; clones share it.
#[derive(Debug, Clone)]
pub struct RatesRun {
    id: u64,
    state: Arc<Mutex<RatesRunState>>,
    approx21: SharedApprox21,
}

/// What a run did with the rate-table cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RatesCacheSummary {
    /// The cache the run used.
    pub cache: RateTableCache,
    /// Net definitions in the run.
    pub definitions: usize,
    /// Tables read from the cache.
    pub read_from_cache: usize,
    /// Tables created, in creation order.
    pub created: Vec<CreatedTable>,
}

impl RatesCacheSummary {
    /// Created tables a later run reads from the cache (`which = 1`); only
    /// these leave a run's state depending on the cache it started with.
    #[must_use]
    pub fn created_cacheable(&self) -> usize {
        self.created.iter().filter(|c| c.which == 1).count()
    }
}

impl RatesRun {
    /// A new run using `cache`.
    #[must_use]
    pub fn new(cache: RateTableCache) -> Self {
        Self {
            id: NEXT_RUN_ID.fetch_add(1, Ordering::Relaxed),
            state: Arc::new(Mutex::new(RatesRunState {
                lazy: LazyRates::default(),
                dynamic: Vec::new(),
                cache,
                cache_suffix: None,
                created: Vec::new(),
                read_from_cache: 0,
                definitions: 0,
                other_rate_get: None,
            })),
            approx21: Arc::new(RwLock::new(None)),
        }
    }

    /// The key a persisted rate-table cache is stored under: the
    /// `rates_data` bundle's `archive_sha256` and a hash of the source that
    /// generates raw tables (`build.rs`).
    #[must_use]
    pub fn cache_key() -> String {
        let data = env!("SPYRES_RATES_DATA_SHA256");
        format!(
            "{}-{}",
            &data[..data.len().min(16)],
            env!("SPYRES_RATE_TABLE_SOURCE_HASH")
        )
    }

    /// The persisted rate-table cache `<derived cache dir>/rates_cache/
    /// <cache_key>` a run uses when `SPYRES_RATES_CACHE` is unset, or
    /// `None` when runtime caches are disabled.
    #[must_use]
    pub fn persisted_cache_dir() -> Option<PathBuf> {
        spyres_utils::resolve_spyres_cache_dir()
            .map(|d| d.join("rates_cache").join(Self::cache_key()))
    }

    /// The run a `star`, `binary` or `astero` program starts, with the
    /// rate-table cache `SPYRES_RATES_CACHE` names: unset or empty for the
    /// persisted cache `<derived cache dir>/rates_cache/<cache_key>` beside
    /// the other runtime caches (upstream keeps one under `MESA_CACHES_DIR`,
    /// `rates/public/rates_lib.f90:47-62`), `off` for
    /// `rates_use_cache = .false.`, or any other value for that directory.
    /// With runtime caches disabled (`SPYRES_DISABLE_RUNTIME_CACHE`) the
    /// default is `off`.
    ///
    /// When [`Self::with_cache_override`] is active on the current thread,
    /// its explicit [`RateTableCache`] takes precedence over the environment
    /// and persisted cache directory.
    ///
    /// # Errors
    /// The cache directory cannot be created.
    pub fn from_env() -> Result<Self, NetError> {
        let override_cache =
            CACHE_OVERRIDE.with(|stack| stack.borrow().last().cloned());
        let cache = match override_cache {
            Some(RateTableCache::Off) => return Ok(Self::uncached()),
            Some(RateTableCache::Dir(d)) => d,
            None => {
                let var = std::env::var("SPYRES_RATES_CACHE").unwrap_or_default();
                match var.trim() {
                    "off" => return Ok(Self::uncached()),
                    "" => match Self::persisted_cache_dir() {
                        Some(d) => d,
                        None => return Ok(Self::uncached()),
                    },
                    dir => PathBuf::from(dir),
                }
            }
        };
        std::fs::create_dir_all(&cache).map_err(|e| {
            NetError::IntegrationError(format!(
                "cannot create rates cache dir {}: {e}",
                cache.display()
            ))
        })?;
        Ok(Self::new(RateTableCache::Dir(cache)))
    }

    /// Evaluates `f` on the current thread while forcing
    /// [`Self::from_env`] to use `cache` instead of reading
    /// `SPYRES_RATES_CACHE` or the user's persisted cache directory (#1656).
    pub fn with_cache_override<R>(
        cache: RateTableCache,
        f: impl FnOnce() -> R,
    ) -> R {
        CACHE_OVERRIDE.with(|stack| stack.borrow_mut().push(cache));
        let _guard = CacheOverrideGuard;
        f()
    }

    /// A new run with `rates_use_cache = .false.`.
    #[must_use]
    pub fn uncached() -> Self {
        Self::new(RateTableCache::Off)
    }

    /// Identifies the run within the process.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// The shared `approx21` positions of this run.
    #[must_use]
    pub fn approx21(&self) -> SharedApprox21 {
        Arc::clone(&self.approx21)
    }

    /// What the run has done with the rate-table cache so far.
    ///
    /// # Errors
    /// The state lock is poisoned.
    pub fn cache_summary(&self) -> Result<RatesCacheSummary, NetError> {
        let st = self.lock()?;
        Ok(RatesCacheSummary {
            cache: st.cache.clone(),
            definitions: st.definitions,
            read_from_cache: st.read_from_cache,
            created: st.created.clone(),
        })
    }

    /// `rates_cache_suffix_for_star`, set by the first star initialised
    /// (`star/private/star_private_def.f90:442`); it names only `which = 0`
    /// files, which are never read.
    ///
    /// # Errors
    /// The state lock is poisoned.
    pub fn set_cache_suffix_once(&self, suffix: &str) -> Result<(), NetError> {
        let mut st = self.lock()?;
        if st.cache_suffix.is_none() {
            st.cache_suffix = Some(suffix.trim().to_string());
        }
        Ok(())
    }

    /// Installs or clears the `other_rate_get` hook that `set_raw_rate`
    /// applies while the run creates rate tables; star does this before each
    /// net's `net_setup_tables`: `rates_other_rate_get => null()`, then
    /// `=> s% other_rate_get` when `use_other_rate_get`
    /// (`star/private/net.f90:754-757`).
    ///
    /// # Errors
    /// The state lock is poisoned.
    pub fn set_other_rate_get(
        &self,
        hook: Option<Arc<dyn OtherRateGet>>,
    ) -> Result<(), NetError> {
        self.lock()?.other_rate_get = hook;
        Ok(())
    }

    pub(crate) fn lock(
        &self,
    ) -> Result<MutexGuard<'_, RatesRunState>, NetError> {
        self.state.lock().map_err(|e| {
            NetError::IntegrationError(format!("rates run state poisoned: {e}"))
        })
    }

    /// The lazily filled caches as `(name, reverse name, is_reverse, lo,
    /// hi)` rows for every reaction with a nonzero entry, as the
    /// `rates_cache_oracles` generator writes them.
    ///
    /// # Errors
    /// The state lock is poisoned.
    pub fn lazy_rows(
        &self,
    ) -> Result<Vec<(String, Option<String>, i32, usize, usize)>, NetError>
    {
        let st = self.lock()?;
        let lz = &st.lazy;
        let mut names: Vec<&String> = lz
            .is_reverse
            .keys()
            .chain(lz.lo_hi.keys())
            .chain(lz.reverse_id.keys())
            .collect();
        names.sort_unstable();
        names.dedup();
        Ok(names
            .into_iter()
            .filter_map(|n| {
                let rev = lz.reverse_id.get(n).cloned();
                let is_rev = lz.is_reverse.get(n).copied().unwrap_or(0);
                let (lo, hi) = lz.lo_hi.get(n).copied().unwrap_or((0, 0));
                (rev.is_some() || is_rev != 0 || lo != 0 || hi != 0)
                    .then(|| (n.clone(), rev, is_rev, lo, hi))
            })
            .collect())
    }
}

impl RatesRunState {
    pub(crate) fn other_rate_get(&self) -> Option<Arc<dyn OtherRateGet>> {
        self.other_rate_get.clone()
    }

    pub(crate) const fn cache(&self) -> &RateTableCache {
        &self.cache
    }

    pub(crate) fn cache_suffix(&self) -> &str {
        self.cache_suffix.as_deref().unwrap_or("")
    }

    pub(crate) fn begin_definition(&mut self) {
        self.definitions += 1;
    }

    pub(crate) fn record_read(&mut self) {
        self.read_from_cache += 1;
    }

    pub(crate) fn record_created(&mut self, name: &str, which: i32) {
        self.created.push(CreatedTable {
            name: name.to_string(),
            which,
        });
    }

    /// `rates_reaction_id(name)`: the reaction's id for this run, `0` when
    /// the run has no such reaction.
    pub(crate) fn reaction_id(&self, name: &str) -> usize {
        let cat = RatesCatalog::builtin();
        cat.reaction_id_by_name(name).unwrap_or_else(|| {
            self.dynamic
                .iter()
                .position(|d| d == name)
                .map_or(0, |k| cat.reactions.len() + 1 + k)
        })
    }

    /// The run id of a reaction a net adds beyond `reactions.list`, given
    /// the first time a net adds it (`add_reaction_for_handle`,
    /// `rates/private/rates_initialize.f90:1143-1160`).
    pub(crate) fn dynamic_reaction_id(&mut self, name: &str) -> usize {
        let id = self.reaction_id(name);
        if id != 0 {
            return id;
        }
        self.dynamic.push(name.to_string());
        RatesCatalog::builtin().reactions.len() + self.dynamic.len()
    }

    /// `reverse_reaction_id(ir) = r_ir`; `None` is `0`.
    pub(crate) fn set_reverse(&mut self, ir: &str, r_ir: Option<&str>) {
        match r_ir {
            Some(r) => {
                self.lazy.reverse_id.insert(ir.to_string(), r.to_string());
            }
            None => {
                self.lazy.reverse_id.remove(ir);
            }
        }
    }

    /// `reverse_reaction_id(ir)`.
    pub(crate) fn reverse_of(&self, ir: &str) -> Option<&str> {
        self.lazy.reverse_id.get(ir).map(String::as_str)
    }

    /// `check_pair` (`net/private/net_initialize.f90:1393-1409`).
    pub(crate) fn check_pair(&mut self, s1: &str, s2: &str) {
        if self.reaction_id(s1) == 0 || self.reaction_id(s2) == 0 {
            return;
        }
        self.set_reverse(s1, Some(s2));
        self.set_reverse(s2, Some(s1));
    }

    /// The lazy fills of `get_reaclib_rate_and_dlnT`
    /// (`rates/private/raw_rates.f90:1023-1120`) for reaction `name` on the
    /// default (`do_default`) path: whether the rate is the reverse of the
    /// reaclib entries, and the entries `lo..=hi` it is evaluated from.
    ///
    /// # Errors
    /// Where upstream stops (`mesa_error` in `do_jina_reaclib_reverse`,
    /// `raw_rates.f90:1123-1128`), where it leaves the rate unset
    /// (`do_jina_reaclib`, `raw_rates.f90:1083-1093`, #896), and where the
    /// reverse handle names no reaction so that `get_reaclib_lo_hi` reads
    /// `reaction_reaclib_lo(0)`, outside the array (`raw_rates.f90:1112-1121`,
    /// #1656).
    pub(crate) fn default_reaclib_entries(
        &mut self,
        name: &str,
    ) -> Result<(bool, usize, usize), NetError> {
        let cat = RatesCatalog::builtin();
        // `raw_rates.f90:1032-1041`.
        let mut reverse = self.lazy.is_reverse.get(name).copied().unwrap_or(0);
        if reverse == 0 {
            let r = i32::try_from(cat.reaclib_reverse(name)).unwrap_or(0);
            reverse = if r > 0 { r } else { -1 };
            self.lazy.is_reverse.insert(name.to_string(), reverse);
        }
        if reverse > 0 {
            // `do_jina_reaclib_reverse` (`raw_rates.f90:1108-1135`).
            let reverse_handle = cat
                .reaclib_reaction_handle(reverse as usize)
                .ok_or_else(|| {
                    NetError::MissingReaction(format!(
                        "reaclib entry {reverse} for {name}"
                    ))
                })?
                .to_string();
            let r_id = if let Some(r) = self.reverse_of(name) {
                r.to_string()
            } else {
                if self.reaction_id(&reverse_handle) == 0 {
                    return Err(NetError::MissingReaction(format!(
                        "{reverse_handle} failed in reaclib_index: get_reaclib_lo_hi then reads reaction_reaclib_lo(0) outside the array (rates/private/raw_rates.f90:1112-1121, #1656)"
                    )));
                }
                self.set_reverse(name, Some(&reverse_handle));
                reverse_handle.clone()
            };
            let (lo, hi) =
                self.get_reaclib_lo_hi(&r_id, &reverse_handle).ok_or_else(
                    || {
                        NetError::MissingReaction(format!(
                            "{reverse_handle} failed in do_jina_reaclib_reverse (rates/private/raw_rates.f90:1123-1128)"
                        ))
                    },
                )?;
            return Ok((true, lo, hi));
        }
        // `do_jina_reaclib` (`raw_rates.f90:1083-1103`).
        let (lo, hi) = self.get_reaclib_lo_hi(name, name).ok_or_else(|| {
            NetError::MissingReaction(format!(
                "{name} failed in do_jina_reaclib: upstream leaves the rate unset (rates/private/raw_rates.f90:1083-1093, #896)"
            ))
        })?;
        Ok((false, lo, hi))
    }

    /// `get_reaclib_lo_hi` (`rates/private/raw_rates.f90:1062-1078`).
    fn get_reaclib_lo_hi(
        &mut self,
        ir: &str,
        handle: &str,
    ) -> Option<(usize, usize)> {
        if let Some(&lh) = self.lazy.lo_hi.get(ir) {
            return Some(lh);
        }
        let lh =
            RatesCatalog::builtin().reaclib_indices_for_reaction(handle)?;
        self.lazy.lo_hi.insert(ir.to_string(), lh);
        Some(lh)
    }
}
