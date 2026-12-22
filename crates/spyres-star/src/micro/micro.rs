// SPDX-License-Identifier: GPL-3.0-or-later
//! Zone-level equation of state (`do_eos`), thermal neutrino loss (`do_neu`),
//! Rosseland mean opacity and optical depth (`do_kap`, `get_tau`), and nuclear
//! reaction network (`do_net`) evaluation (`star/private/micro.f90` and
//! `star/private/net.f90`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_chem::{
    get_composition_info, get_composition_info_from_props, NuclideCatalog,
    SpeciesProps,
};
use spyres_const::{
    AVO, CRAD, FOUR_PI, FOUR_THIRDS_PI, KERG, LN10, ONE_THIRD, QE,
};
use spyres_eos::{
    eos_dt_get_from_weights_with_tables, eos_dt_get_zones_with_logs,
    CmsTableSet, EosConfig, EosDtTableSet, EosEvalOutput, HelmTable, I_CHI_RHO,
    I_CHI_T, I_CP, I_CV, I_DE_DRHO, I_ETA, I_FRAC_CMS, I_FRAC_FREE_EOS,
    I_FRAC_HELM, I_FRAC_IDEAL, I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE,
    I_GAMMA1, I_GAMMA3, I_GRAD_AD, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS, I_LN_S, I_MU, NUM_EOS_BASIC_RESULTS,
};
use spyres_kap::{get_kap_results_with_hooks, KapError, KapHooks};
use spyres_net::NetGeneralInfo;
use spyres_neu::{neu_get, NeuFlags, NeuResult};
use spyres_rates::{
    CoulombMuiOption, CoulombVsOption, EcaptureTables, RateTable1D,
    SpecialWeakRates,
};
use spyres_utils::is_bad;

use crate::controls::{StarError, VarLayout};
pub use crate::micro::net::{build_rate_factors, do_net};
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

static BASIC_NET_INFO: OnceLock<NetGeneralInfo> = OnceLock::new();
type NetCacheKey = (
    String,
    Option<PathBuf>,
    u64,
    u64,
    u64,
    u64,
    u64,
    bool,
    bool,
    u64,
    Vec<(String, String)>,
    // (local file stamp, special weak rates, local rate lists): nested
    // because `Hash` and `Eq` stop at 12-element tuples.
    (
        Option<(u64, u64)>,
        Option<SpecialWeakSpec>,
        Option<LocalRateTables>,
        // (run id, net definition): each star's definition in a run (#1656).
        (u64, u64),
    ),
);
static NET_CACHE: OnceLock<Mutex<HashMap<NetCacheKey, Arc<NetGeneralInfo>>>> =
    OnceLock::new();

#[inline]
fn resolve_local_file(dir: &Path, file_name: &str) -> Option<PathBuf> {
    let trimmed = file_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = dir.join(trimmed);
    if direct.is_file() {
        return Some(direct);
    }
    let nested = dir.join("nets").join(trimmed);
    if nested.is_file() {
        return Some(nested);
    }
    None
}

#[inline]
fn hash_bytes_fnv1a(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
    *hash ^= 0xff;
    *hash = hash.wrapping_mul(FNV_PRIME);
}

fn local_net_files_stamp(
    net_name: &str,
    canonical_dir: Option<&Path>,
    special_rate_files: &[(String, String)],
) -> Option<(u64, u64)> {
    let dir = canonical_dir?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut total_len = 0_u64;
    let mut found_local = false;
    for file_name in std::iter::once(net_name).chain(
        special_rate_files
            .iter()
            .map(|(_, file_name)| file_name.as_str()),
    ) {
        if let Some(bytes) = resolve_local_file(dir, file_name)
            .and_then(|path| fs::read(&path).ok())
        {
            found_local = true;
            total_len = total_len
                .saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
            hash_bytes_fnv1a(&mut hash, &bytes);
        }
    }
    found_local.then_some((total_len, hash))
}

thread_local! {
    static ACTIVE_NET_SEARCH_DIR: RefCell<Vec<PathBuf>> =
        const { RefCell::new(Vec::new()) };
}

/// RAII guard pushing a canonicalized case directory onto the thread-local
/// `.net` search stack used by [`resolve_model_net`].
pub struct NetSearchDirGuard {
    _private: (),
}

impl NetSearchDirGuard {
    /// Enters a scoped network search directory for the current thread.
    pub fn new(dir: &Path) -> Self {
        let canonical = canonical_dir_path(dir);
        ACTIVE_NET_SEARCH_DIR.with(|stack| stack.borrow_mut().push(canonical));
        Self { _private: () }
    }
}

impl Drop for NetSearchDirGuard {
    fn drop(&mut self) {
        ACTIVE_NET_SEARCH_DIR.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

pub(crate) fn active_net_search_dir() -> Option<PathBuf> {
    ACTIVE_NET_SEARCH_DIR.with(|stack| stack.borrow().last().cloned())
}

fn canonical_dir_path(dir: &Path) -> PathBuf {
    std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf())
}

/// Returns the cached [`NetGeneralInfo`] for `"basic.net"`.
#[must_use]
pub fn global_basic_net() -> &'static NetGeneralInfo {
    BASIC_NET_INFO.get_or_init(|| {
        NetGeneralInfo::from_name("basic.net")
            .expect("valid built-in basic.net")
    })
}

/// Returns a cached [`Arc<NetGeneralInfo>`] for `net_name`, searching
/// optional `search_dir` (`<dir>/<file>`, then `<dir>/nets/<file>`) before
/// falling back to the embedded network bundle
/// (`net/private/net_initialize.f90:286-302`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if the `.net` file cannot be parsed.
pub fn get_or_load_net(
    net_name: &str,
    search_dir: Option<&Path>,
) -> Result<Arc<NetGeneralInfo>, StarError> {
    get_or_load_net_with_fe56ec(net_name, search_dir, 1.0e-7, 3.0e9)
}

/// Returns a cached [`Arc<NetGeneralInfo>`] for `net_name` with explicit
/// `fe56ec_fake_factor` and `min_t_for_fe56ec_fake_factor` applied.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if the `.net` file cannot be parsed.
pub fn get_or_load_net_with_fe56ec(
    net_name: &str,
    search_dir: Option<&Path>,
    fe56ec_fake_factor: f64,
    min_t_for_fe56ec_fake_factor: f64,
) -> Result<Arc<NetGeneralInfo>, StarError> {
    get_or_load_net_with_star_params(
        net_name,
        search_dir,
        fe56ec_fake_factor,
        min_t_for_fe56ec_fake_factor,
        -1.0,
        -1.0,
        1.0,
        false,
        false,
        spyres_net::MAX_SAFE_LOGT_FOR_RATES,
        &[],
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn get_or_load_net_with_star_params(
    net_name: &str,
    search_dir: Option<&Path>,
    fe56ec_fake_factor: f64,
    min_t_for_fe56ec_fake_factor: f64,
    net_logtcut_lo: f64,
    net_logtcut_lim: f64,
    reaction_neuqs_factor: f64,
    use_3a_fl87: bool,
    use_suzuki_weak_rates: bool,
    max_safe_logt_for_rates: f64,
    special_rate_files: &[(String, String)],
    special_weak: Option<&SpecialWeakSpec>,
) -> Result<Arc<NetGeneralInfo>, StarError> {
    let canonical_dir = search_dir.map(canonical_dir_path);
    get_or_load_net_with_canonical_dir(
        net_name,
        canonical_dir.as_deref(),
        fe56ec_fake_factor,
        min_t_for_fe56ec_fake_factor,
        net_logtcut_lo,
        net_logtcut_lim,
        reaction_neuqs_factor,
        use_3a_fl87,
        use_suzuki_weak_rates,
        max_safe_logt_for_rates,
        special_rate_files,
        special_weak,
        None,
        None,
    )
}

/// The `&star_job` special weak-rate controls a network is loaded with
/// (`use_special_weak_rates = .true.`): resolved states and transitions file
/// paths and the two Coulomb option strings.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct SpecialWeakSpec {
    states_file: String,
    transitions_file: String,
    ion_coulomb_corrections: String,
    electron_coulomb_corrections: String,
}

impl SpecialWeakSpec {
    /// Returns the spec for `job`, or `None` when `use_special_weak_rates` is
    /// false (upstream `do_ecapture = .false.`, `rates/public/rates_lib.f90:74`).
    pub(crate) fn from_job(
        job: &crate::controls::star_job::StarJobControls,
    ) -> Option<Self> {
        job.use_special_weak_rates.then(|| Self {
            states_file: job.special_weak_states_file.clone(),
            transitions_file: job.special_weak_transitions_file.clone(),
            ion_coulomb_corrections: job.ion_coulomb_corrections.clone(),
            electron_coulomb_corrections: job
                .electron_coulomb_corrections
                .clone(),
        })
    }

    /// Loads the tables (`load_ecapture_data`, `rates/public/rates_lib.f90:81`)
    /// and maps the option strings (`star/job/run_star_support.f90:2053-2054`).
    fn load(
        &self,
        canonical_dir: Option<&Path>,
    ) -> Result<SpecialWeakRates, StarError> {
        let resolve = |f: &str| {
            let p = Path::new(f.trim());
            match canonical_dir {
                Some(dir) if p.is_relative() => dir.join(p),
                _ => p.to_path_buf(),
            }
        };
        let tables = EcaptureTables::load_special_weak_files(
            resolve(&self.states_file),
            resolve(&self.transitions_file),
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "failed to load special weak rates: {e}"
            ))
        })?;
        let which_mui = CoulombMuiOption::from_star_job_option(
            &self.ion_coulomb_corrections,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let which_vs = CoulombVsOption::from_star_job_option(
            &self.electron_coulomb_corrections,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        Ok(SpecialWeakRates {
            tables,
            which_mui,
            which_vs,
        })
    }
}

/// The local rate list files found in `rate_tables_dir`
/// (`rates/private/rates_initialize.f90:533-549`,
/// `rates/private/load_weak.f90:491-503`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LocalRateTables {
    /// `rates_table_dir` as resolved against the run directory.
    dir: PathBuf,
    /// `<dir>/rate_list.txt`, when it exists.
    rate_list: Option<PathBuf>,
    /// `<dir>/weak_rate_list.txt`, when it exists.
    weak_rate_list: Option<PathBuf>,
}

/// Resolves `&star_job::rate_tables_dir` against the run directory (upstream
/// opens `trim(rates_table_dir) // '/rate_list.txt'` relative to the working
/// directory) and returns the local list files it holds, if any.
///
/// When a list is absent upstream reads the default list in
/// `<rates_dir>/rate_tables` instead; SPYRES's built-in rates already
/// contain those defaults, so `None` keeps them.
fn find_local_rate_tables(
    rate_tables_dir: &str,
    run_dir: Option<&Path>,
) -> Option<LocalRateTables> {
    let raw = Path::new(rate_tables_dir.trim());
    if raw.as_os_str().is_empty() {
        return None;
    }
    let dir = match run_dir {
        Some(d) if raw.is_relative() => d.join(raw),
        _ => raw.to_path_buf(),
    };
    let rate_list = Some(dir.join("rate_list.txt")).filter(|p| p.is_file());
    let weak_rate_list =
        Some(dir.join("weak_rate_list.txt")).filter(|p| p.is_file());
    (rate_list.is_some() || weak_rate_list.is_some()).then_some(
        LocalRateTables {
            dir,
            rate_list,
            weak_rate_list,
        },
    )
}

/// Raw rate table overrides from a local `rate_list.txt`
/// (`init_raw_rates_records` -> `rate_from_file`,
/// `rates/private/rates_initialize.f90:519-662`); each file is resolved as
/// `get_interp_table` does (`rates/private/raw_rates.f90:944-958`).
fn local_rate_list_overrides(
    local: &LocalRateTables,
    run_dir: Option<&Path>,
) -> Result<Vec<(String, Arc<RateTable1D>)>, StarError> {
    let Some(list) = &local.rate_list else {
        return Ok(Vec::new());
    };
    let to_err = |e: spyres_rates::RatesError| {
        StarError::MicrophysicsError(format!(
            "rate_tables_dir '{}': {e}",
            local.dir.display()
        ))
    };
    let run_dir = run_dir.unwrap_or_else(|| Path::new("."));
    let mut out = Vec::new();
    for (rate_name, fname) in
        spyres_rates::user_tables::read_rate_list(list).map_err(to_err)?
    {
        // `rate_from_file` skips blank names or file names (`:642`).
        if rate_name.trim().is_empty() || fname.trim().is_empty() {
            continue;
        }
        let path = spyres_rates::user_tables::resolve_rate_table_file(
            fname.trim(),
            run_dir,
            &local.dir,
        )
        .map_err(to_err)?;
        let table = RateTable1D::from_file(&path).map_err(to_err)?;
        out.push((rate_name, Arc::new(table)));
    }
    Ok(out)
}

/// Loads a `filename_of_special_rate` table. `get_interp_table` opens the
/// file name relative to the run directory first, then under
/// `rates_table_dir` (`rates/private/raw_rates.f90:946-958`), which
/// `init_raw_rates_records` sets to the directory its `rate_list.txt` came
/// from (`rates/private/rates_initialize.f90:539-552`): the local
/// `rate_tables_dir` when it holds one, else `<rates_dir>/rate_tables`
/// ([`RateTable1D::resolve_and_load`]).
fn load_special_rate_table(
    file_name: &str,
    run_dir: Option<&Path>,
    local_tables: Option<&LocalRateTables>,
) -> Result<RateTable1D, spyres_rates::RatesError> {
    match local_tables {
        Some(local) if local.rate_list.is_some() => {
            let path = spyres_rates::user_tables::resolve_rate_table_file(
                file_name.trim(),
                run_dir.unwrap_or_else(|| Path::new(".")),
                &local.dir,
            )?;
            RateTable1D::from_file(&path)
        }
        _ => RateTable1D::resolve_and_load(file_name, run_dir),
    }
}

#[allow(clippy::too_many_arguments)]
fn get_or_load_net_with_canonical_dir(
    net_name: &str,
    canonical_dir: Option<&Path>,
    fe56ec_fake_factor: f64,
    min_t_for_fe56ec_fake_factor: f64,
    net_logtcut_lo: f64,
    net_logtcut_lim: f64,
    reaction_neuqs_factor: f64,
    use_3a_fl87: bool,
    use_suzuki_weak_rates: bool,
    max_safe_logt_for_rates: f64,
    special_rate_files: &[(String, String)],
    special_weak: Option<&SpecialWeakSpec>,
    local_tables: Option<&LocalRateTables>,
    run: Option<(&spyres_net::RatesRun, u64)>,
) -> Result<Arc<NetGeneralInfo>, StarError> {
    let key = net_name.trim();
    let local_stamp =
        local_net_files_stamp(key, canonical_dir, special_rate_files);
    let cache_key = (
        key.to_string(),
        canonical_dir.map(Path::to_path_buf),
        fe56ec_fake_factor.to_bits(),
        min_t_for_fe56ec_fake_factor.to_bits(),
        net_logtcut_lo.to_bits(),
        net_logtcut_lim.to_bits(),
        reaction_neuqs_factor.to_bits(),
        use_3a_fl87,
        use_suzuki_weak_rates,
        max_safe_logt_for_rates.to_bits(),
        special_rate_files.to_vec(),
        (
            local_stamp,
            special_weak.cloned(),
            local_tables.cloned(),
            run.map_or((0, 0), |(r, d)| (r.id(), d)),
        ),
    );
    let cache = NET_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(info) = guard.get(&cache_key) {
            return Ok(Arc::clone(info));
        }
    }
    // `read_rates_from_files` records `filename_of_special_rate`
    // (`star/private/net.f90:735`) before `net_setup_tables` reads
    // `rate_list.txt` (`:759` -> `net/public/net_lib.f90:341` ->
    // `init_raw_rates_records`), so a list entry for the same reaction
    // replaces the special rate (`rate_from_file`,
    // `rates/private/rates_initialize.f90:654-657`).
    let mut rate_overrides: Vec<(String, Arc<RateTable1D>)> =
        Vec::with_capacity(special_rate_files.len());
    for (rxn_name, file_name) in special_rate_files {
        let tbl = load_special_rate_table(file_name, canonical_dir, local_tables)
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "failed to load filename_of_special_rate '{file_name}' for '{rxn_name}': {e}"
                ))
            })?;
        rate_overrides.push((rxn_name.clone(), Arc::new(tbl)));
    }
    if let Some(local) = local_tables {
        for (name, tbl) in local_rate_list_overrides(local, canonical_dir)? {
            rate_overrides.retain(|(n, _)| n.trim() != name.trim());
            rate_overrides.push((name, tbl));
        }
    }
    let isolated;
    let rates_run = if let Some((r, _)) = run {
        r
    } else {
        isolated = spyres_net::RatesRun::uncached();
        &isolated
    };
    let use_default_rate_tables =
        local_tables.is_none_or(|local| local.rate_list.is_none());
    let mut loaded = NetGeneralInfo::from_name_or_dir_in_run_with_policy(
        key,
        canonical_dir,
        &rate_overrides,
        use_default_rate_tables,
        rates_run,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!(
            "failed to load network '{key}': {e}"
        ))
    })?;
    // `star/private/net.f90:685,741-748` and `net/public/net_def.f90:588-606`:
    // unconditionally assign `s% net_logTcut_{lo,lim}` and `s% fe56ec_*`
    // (overriding standalone `net_def` defaults despite the stale `<= 0`
    // comment in `controls.defaults:6786`), plus `s% reaction_neuQs_factor`
    // (`star/private/net.f90:202-210`) and `use_3a_fl87` / `use_suzuki_weak_rates`.
    loaded.fe56ec_fake_factor = fe56ec_fake_factor;
    loaded.min_t_for_fe56ec_fake_factor = min_t_for_fe56ec_fake_factor;
    loaded.log_tcut_lo = net_logtcut_lo;
    loaded.log_tcut_lim = net_logtcut_lim;
    loaded.reaction_neuqs_factor = reaction_neuqs_factor;
    loaded.use_3a_fl87 = use_3a_fl87;
    loaded.use_suzuki_weak_rates = use_suzuki_weak_rates;
    loaded.max_safe_logt_for_rates = max_safe_logt_for_rates;
    // `rates/public/rates_lib.f90:74-81`: `do_ecapture = use_special_weak_rates`
    // and the special weak tables are loaded once at `rates_init`.
    if let Some(spec) = special_weak {
        let sw = spec.load(canonical_dir)?;
        loaded.special_weak_rates = Some(Arc::new(sw));
    }
    if let Some(local) = local_tables {
        if let Some(list) = &local.weak_rate_list {
            // Upstream loads the user weak tables once per process, at
            // `rates_init` (`rates/public/rates_lib.f90:70` ->
            // `rates/private/load_weak.f90:41`); SPYRES loads them for each
            // network it builds (and caches the network). When a local
            // `weak_rate_list.txt` omits `be7 -> li7` (`S13_r_be7_wk_li7.h5`),
            // `set_local_weak_tables` clears `weaklib_ids` for `be7 -> li7` so
            // `net_derivs` evaluates the raw/REACLIB fallback (`#897`).
            let tables = spyres_rates::user_tables::load_user_weak_tables(
                list, &local.dir,
            )
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "failed to load user weak tables: {e}"
                ))
            })?;
            let tables: Vec<Arc<spyres_rates::WeakTable>> =
                tables.into_iter().map(Arc::new).collect();
            loaded.set_local_weak_tables(&tables);
        }
    }
    let info = Arc::new(loaded);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(cache_key, Arc::clone(&info));
    }
    Ok(info)
}

/// Resolves `net_name` in `rates_run` (`net_definition`) using the rate,
/// screening, and local-table controls in `controls` and `job`.
///
/// Matches `starlib_init`'s one-time `rates_cache_suffix` capture
/// (`star/public/star_lib.f90:154-171`, `star/private/star_private_def.f90:442`)
/// and `net_tables` (`star/private/net.f90:708-766`), including wiring
/// `rates_other_rate_get` immediately before `net_setup_tables` (`:754-762`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `rates_run` cannot be updated or
/// the network / tables fail to load.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_net_parts(
    net_name: &str,
    search_dir: Option<&Path>,
    controls: &crate::controls::StarControls,
    job: &crate::controls::StarJobControls,
    other_rate_get: Option<Arc<dyn spyres_rates::OtherRateGet>>,
    rates_run: &spyres_net::RatesRun,
    net_definition: u64,
) -> Result<Arc<NetGeneralInfo>, StarError> {
    rates_run
        .set_cache_suffix_once(&job.rate_cache_suffix)
        .map_err(|e| StarError::MicrophysicsError(e.to_string()))?;
    // `star/private/net.f90:735` -> `rates/public/rates_lib.f90:135-150`:
    // every slot with non-empty `(reaction_for_special_factor(i),
    // filename_of_special_rate(i))` overrides that reaction's raw rate table.
    let special_rate_files: Vec<(String, String)> = job
        .reaction_for_special_factor
        .iter()
        .zip(&job.filename_of_special_rate)
        .filter_map(|(rxn, fname)| {
            let r = rxn.trim();
            let f = fname.trim();
            if r.is_empty() || f.is_empty() {
                None
            } else {
                Some((r.to_string(), f.to_string()))
            }
        })
        .collect();
    let canonical_dir = search_dir
        .map(canonical_dir_path)
        .or_else(active_net_search_dir);
    let local_tables =
        find_local_rate_tables(&job.rate_tables_dir, canonical_dir.as_deref());
    // `net_tables` points `rates_other_rate_get` at this star's hook, or at
    // nothing, just before `net_setup_tables` builds the rate tables
    // (`star/private/net.f90:754-762`); a definition already built keeps its
    // tables.
    rates_run
        .set_other_rate_get(other_rate_get)
        .map_err(|e| StarError::MicrophysicsError(e.to_string()))?;
    get_or_load_net_with_canonical_dir(
        net_name,
        canonical_dir.as_deref(),
        controls.fe56ec_fake_factor,
        controls.min_t_for_fe56ec_fake_factor,
        controls.net_logtcut_lo,
        controls.net_logtcut_lim,
        controls.reaction_neuqs_factor,
        job.use_3a_fl87,
        job.use_suzuki_weak_rates,
        controls.output.max_safe_logt_for_rates,
        &special_rate_files,
        SpecialWeakSpec::from_job(job).as_ref(),
        local_tables.as_ref(),
        Some((rates_run, net_definition)),
    )
}

/// Records the `.net` search directory on `model.aux.net_search_dir` from
/// `search_dir` or the active [`NetSearchDirGuard`].
pub(crate) fn record_net_search_dir(
    model: &mut StarModel,
    search_dir: Option<&Path>,
) {
    model.aux.net_search_dir = search_dir
        .map(canonical_dir_path)
        .or_else(active_net_search_dir);
}

/// Resolves `net_name` for `model` using `model.rates_run` and
/// `model.net_definition`, preferring `search_dir`, then
/// `model.aux.net_search_dir`, then the scoped case directory.
///
/// # Errors
/// Propagates [`resolve_net_parts`] errors.
pub(crate) fn resolve_net_with_dir(
    model: &StarModel,
    net_name: &str,
    search_dir: Option<&Path>,
) -> Result<Arc<NetGeneralInfo>, StarError> {
    resolve_net_parts(
        net_name,
        search_dir.or(model.aux.net_search_dir.as_deref()),
        &model.controls,
        &model.job,
        crate::micro::other_hooks::other_rate_get_for(model),
        &model.rates_run,
        model.net_definition,
    )
}

/// Returns a cached [`Arc<NetGeneralInfo>`] matching `model.job.net_name`,
/// `model.species`, and `model.controls` / `model.job` rate settings.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `model.job.net_name` cannot be
/// loaded or if `net_info.num_isos != model.species`.
pub fn resolve_model_net(
    model: &StarModel,
) -> Result<Arc<NetGeneralInfo>, StarError> {
    let net_info = resolve_net_with_dir(model, &model.job.net_name, None)?;
    if net_info.num_isos != model.species {
        return Err(StarError::MicrophysicsError(format!(
            "network '{}' has {} species, expected model.species={}",
            model.job.net_name, net_info.num_isos, model.species
        )));
    }
    Ok(net_info)
}

#[inline]
const fn net_composition_bucket(z: usize) -> usize {
    match z {
        0 => 0,   // neut
        1 => 1,   // h
        2 => 2,   // he
        6 => 3,   // c
        7 => 4,   // n
        8 => 5,   // o
        10 => 6,  // ne
        12 => 7,  // mg
        14 => 8,  // si
        16 => 9,  // s
        18 => 10, // ar
        20 => 11, // ca
        // `star/private/adjust_xyz.f90:342-343,431-432,533-536` accumulates
        // `Z = 28` (Ni) into `total_fe`, leaving the `ni` bucket (14) zero.
        26 | 28 => 12, // fe
        27 => 13,      // co
        _ => 15,       // other
    }
}

/// Evaluate the test $\log_{10} T$ used for light-element abundance injection
/// (`get_test_lgT` in `star/private/adjust_xyz.f90:617-627`).
#[inline]
fn get_test_log10_t(ln_t: &[f64], mlt_d: &[f64], nz: usize, loc: usize) -> f64 {
    let mut lg_t = ln_t.get(loc).copied().unwrap_or(0.0) / LN10;
    let kmax = nz.min(ln_t.len()).min(mlt_d.len());
    for (k, &d) in mlt_d.iter().enumerate().take(kmax).skip(loc + 1) {
        if d < 100.0 {
            break;
        }
        lg_t = ln_t[k] / LN10;
    }
    lg_t
}

/// Remap an abundance array from the previous network onto the new network
/// (`set_x_new` / `set_new_abundances` in `star/private/adjust_xyz.f90:203-629`
/// and `do_clean1` in `net/private/net_eval.f90:822-850`).
#[allow(clippy::too_many_arguments)]
fn remap_xa_for_network(
    nz: usize,
    old_species: usize,
    old_buckets: &[usize],
    old_net_iso: &[Option<usize>],
    old_xa: &[f64],
    new_species: usize,
    new_iso_names: &[String],
    new_z: &[usize],
    new_buckets: &[usize],
    new_chem_id: &[usize],
    ln_t: &[f64],
    mlt_d: &[f64],
    initial_z: f64,
    adjust_abundances_for_new_isos: bool,
    lgt_lo: f64,
    lgt_hi: f64,
) -> Result<Vec<f64>, StarError> {
    const MAX_SUM_ABS: f64 = 10.0;
    const XSUM_TOL: f64 = 1.0e-2;
    const TINY_X: f64 = 1.0e-99;

    let zsol = spyres_chem::ag89_zsol();
    let zfrac = initial_z / zsol;
    let mut new_xa = vec![0.0_f64; nz * new_species];
    let last = new_species - 1;

    for k in 0..nz {
        let old_row = &old_xa[k * old_species..(k + 1) * old_species];
        let new_row = &mut new_xa[k * new_species..(k + 1) * new_species];

        let mut old_totals = [0.0_f64; 16];
        for (j_old, &b) in old_buckets.iter().enumerate() {
            old_totals[b] += old_row[j_old];
        }

        let lg_t = get_test_log10_t(ln_t, mlt_d, nz, k);
        for (j, &cid) in new_chem_id.iter().enumerate() {
            if let Some(Some(i_old)) = old_net_iso.get(cid) {
                new_row[j] = old_row[*i_old];
            } else if !adjust_abundances_for_new_isos {
                new_row[j] = 0.0;
            } else if new_z[j] > 5 {
                let xsol = spyres_chem::chem_xsol(&new_iso_names[j]);
                new_row[j] = zfrac * xsol;
            } else if lg_t >= lgt_hi {
                new_row[j] = 0.0;
            } else {
                let xsol = spyres_chem::chem_xsol(&new_iso_names[j]);
                if lg_t > lgt_lo {
                    let phase = (lg_t - lgt_lo) / (lgt_hi - lgt_lo);
                    new_row[j] =
                        (xsol * 0.5) * (1.0 + spyres_math::cospi(phase));
                } else {
                    new_row[j] = xsol;
                }
            }
        }

        let mut totals = [0.0_f64; 16];
        for (j, &b) in new_buckets.iter().enumerate() {
            totals[b] += new_row[j];
        }

        let mut did = [false; 16];
        for (j, &b) in new_buckets.iter().enumerate() {
            if totals[b] > 0.0 {
                new_row[j] = (new_row[j] * old_totals[b]) / totals[b];
                did[b] = true;
            }
        }

        for (&old_total, &did_flag) in old_totals.iter().zip(&did) {
            if old_total > 0.0 && !did_flag {
                new_row[last] += old_total;
            }
        }

        let pre_clean_sum: f64 = new_row.iter().sum();
        if !pre_clean_sum.is_finite() || (pre_clean_sum - 1.0).abs() > 0.1 {
            return Err(StarError::InvalidInput(format!(
                "set_new_abundances sum out of range at zone {k}: {pre_clean_sum}"
            )));
        }

        // `net/private/net_eval.f90:822-850` (`do_clean1`)
        let abs_sum: f64 = new_row.iter().map(|v| v.abs()).sum();
        if is_bad(abs_sum) || abs_sum > MAX_SUM_ABS {
            return Err(StarError::InvalidInput(format!(
                "clean1 invalid abundance sum at zone {k}: {abs_sum}"
            )));
        }
        // `net/private/net_eval.f90:822-850` (`do_clean1`, `net_eval.o:12e..148`):
        // explicit threshold comparisons leave `NaN` untouched.
        #[allow(clippy::manual_clamp)]
        for val in &mut *new_row {
            if *val < TINY_X {
                *val = TINY_X;
            } else if *val > 1.0 {
                *val = 1.0;
            }
        }
        let xsum: f64 = new_row.iter().sum();
        if is_bad(xsum) || (xsum - 1.0).abs() > XSUM_TOL {
            return Err(StarError::InvalidInput(format!(
                "clean1 mass-fraction sum out of tolerance at zone {k}: {xsum}"
            )));
        }
        for val in &mut *new_row {
            *val /= xsum;
        }
    }

    Ok(new_xa)
}

/// Projects `model` from its current isotope set onto `new_net_name`
/// (`change_net` / `do_composition_fixup` in
/// `star/private/adjust_xyz.f90:51-629`), initializing missing isotopes via
/// `set_new_abundances`, conserving elemental totals, and finalizing via
/// `clean1`.
///
/// # Errors
/// Returns [`StarError`] if `new_net_name` cannot be loaded or mass fractions
/// cannot be normalized cleanly.
pub fn change_model_network(
    model: &mut StarModel,
    new_net_name: &str,
    search_dir: Option<&Path>,
) -> Result<(), StarError> {
    change_model_network_with_adjust(model, new_net_name, search_dir, true)
}

/// Updates `model.job.net_name` to `new_net_name` and calls [`set_net`]
/// (`do_micro_change_net` in `star/private/net.f90:578-586`).
///
/// # Errors
/// Propagates [`set_net`] errors.
pub fn do_micro_change_net(
    model: &mut StarModel,
    new_net_name: &str,
    search_dir: Option<&Path>,
) -> Result<(), StarError> {
    do_micro_change_net_with_extras(
        model,
        new_net_name,
        search_dir,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
}

/// [`do_micro_change_net`] with a [`crate::inlist::runner::StarExtras`] handle
/// for `s% set_rate_factors` (`star/private/net.f90:578-586, 670, 729`).
///
/// # Errors
/// Propagates [`set_net_with_extras`] errors.
pub fn do_micro_change_net_with_extras(
    model: &mut StarModel,
    new_net_name: &str,
    search_dir: Option<&Path>,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    let next_name = new_net_name.trim().to_string();
    model.with_internal_job_diff(
        "net:net_name:l578",
        "star/private/net.f90:578-586",
        |j| j.net_name = next_name,
    );
    set_net_with_extras(model, new_net_name, search_dir, extras)
}

/// Reloads the reaction network named in `model.job.net_name` without altering
/// existing mass fractions (`set_net` / `net_tables` in
/// `star/private/net.f90:589-691, 714`, where the `new_net_name` argument only
/// annotates `ih1`/`ihe4` errors and `read_net_file` reads `s% net_name`).
///
/// # Errors
/// Returns [`StarError`] if the network cannot be loaded or contains no species.
pub fn set_net(
    model: &mut StarModel,
    new_net_name: &str,
    search_dir: Option<&Path>,
) -> Result<(), StarError> {
    set_net_with_extras(
        model,
        new_net_name,
        search_dir,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
}

/// [`set_net`] invoking `extras.set_rate_factors` at both upstream call sites
/// (`star/private/net.f90:670-674, 729-733`).
///
/// # Errors
/// Returns [`StarError`] if the network cannot be loaded, lacks `h1`/`he4`, or
/// `set_rate_factors` fails.
pub fn set_net_with_extras(
    model: &mut StarModel,
    new_net_name: &str,
    search_dir: Option<&Path>,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    let trimmed = model.job.net_name.trim().to_string();
    // `net_tables` (`star/private/net.f90:708-712`), then `set_net`'s
    // report of its failure (`:619-622`).
    if trimmed.is_empty() {
        println!(" missing net_name -- please set it and try again");
        println!(" set_net failed in net_tables");
        return Err(StarError::InvalidInput(String::from(
            "missing net_name -- please set it and try again \
             (star/private/net.f90:708-712)",
        )));
    }
    // A new definition of the star's net (`star/private/net.f90:589-691`).
    model.net_definition = crate::micro::rates_run::next_net_definition();
    record_net_search_dir(model, search_dir);
    let report_ierr = model.controls.output.report_ierr;
    let net_info = resolve_net_with_dir(model, &trimmed, search_dir)
        .inspect_err(|_| {
            // `read_net_file` / `net_setup_tables` failing inside
            // `net_tables` (`star/private/net.f90:715-764`), then
            // `set_net`'s report (`:619-622`).
            if report_ierr {
                println!(" failed in read_net_file {trimmed}");
            }
            println!(" set_net failed in net_tables");
        })?;
    // `s% set_rate_factors` inside `net_tables` (`star/private/net.f90:729`),
    // before `species`/`chem_id`/`iso_names`/`layout` updates (`:638-668`) and
    // before the `h1`/`he4` check (`:658-663`).
    crate::micro::net::call_set_rate_factors_in_net_tables(
        model, &net_info, extras,
    )?;
    let new_chem_id = net_info.chem_id.clone();
    let new_species = new_chem_id.len();
    let nz = model.nz;
    let old_species = model.species;
    let catalog = NuclideCatalog::builtin_ref();
    let mut new_iso_names = Vec::with_capacity(new_species);
    let mut new_net_iso = vec![None; 7857];
    for (j_new, &cid) in new_chem_id.iter().enumerate() {
        let entry = catalog.get_by_id(cid);
        let name =
            entry.map_or_else(|| format!("iso_{cid}"), |n| n.name.clone());
        new_iso_names.push(name);
        if cid < new_net_iso.len() {
            new_net_iso[cid] = Some(j_new);
        }
    }

    // `star/private/net.f90:658-663`.
    let in_net = |name: &str| {
        catalog
            .get_nuclide_index(name)
            .and_then(|cid| new_net_iso.get(cid).copied().flatten())
            .is_some()
    };
    if !(in_net("h1") && in_net("he4")) {
        println!(" mesa/star requires both h1 and he4 in net isotopes");
        println!(" but they are not included in {}", new_net_name.trim_end());
        return Err(StarError::InvalidInput(format!(
            "mesa/star requires both h1 and he4 in net isotopes but they are \
             not included in {} (star/private/net.f90:658-663)",
            new_net_name.trim_end()
        )));
    }

    // `xa`, `xa_start` and `xa_old` keep the shape and isotope order of the
    // old net: `update_nvar_allocs` does not reallocate them
    // (`star/private/alloc.f90:154-216`). Record that layout until
    // `do_composition_fixup` maps `xa` onto the new net.
    let changed = new_chem_id != model.chem_id;
    if changed && !model.xa.is_empty() && model.aux.xa_net_before.is_none() {
        model.aux.xa_net_before = Some(XaNetLayout {
            species: old_species,
            chem_id: model.chem_id.clone(),
            net_iso: model.net_iso.clone(),
        });
    }
    let _ = nz;
    model.with_internal_job_diff(
        "net:net_name:l670",
        "star/private/net.f90:589-691",
        |j| j.net_name = trimmed,
    );
    model.species = new_species;
    model.chem_id = new_chem_id;
    model.iso_names = new_iso_names;
    model.net_iso = new_net_iso;
    model.layout = VarLayout::from_controls(new_species, &model.controls);
    // `s% set_rate_factors` after `set_chem_names` (`star/private/net.f90:670`).
    crate::micro::net::call_set_rate_factors_after_chem_names(
        model, &net_info, extras,
    )?;
    // `s% need_to_setvars = .true.` (`star/private/net.f90:687`); the
    // microphysics results cached for the old net are no longer valid.
    model.aux.need_to_setvars = true;
    model.aux.micro_cache.clear();
    if old_species != new_species {
        model.set_prev_mesh_species_or_nvar_hydro_changed(true);
    }
    Ok(())
}

/// Deferred-register issue for reads of `xa` between `set_net` and
/// `do_composition_fixup` when the net changed its isotopes.
pub const XA_NET_CHANGE_ISSUE: &str = "#1717";

/// The isotope layout of a net, as `do_composition_fixup` saves it before
/// `do_micro_change_net` (`old_num_isos`, `old_chem_id`, `old_net_iso`,
/// `star/private/adjust_xyz.f90:95-99`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XaNetLayout {
    /// `old_num_isos`.
    pub species: usize,
    /// `old_chem_id(1:old_num_isos)`.
    pub chem_id: Vec<usize>,
    /// `old_net_iso`.
    pub net_iso: Vec<Option<usize>>,
}

/// Checks that `xa` follows the star's net before code reads it with the
/// star's `species`. After `set_net` changes the isotopes, upstream's `xa`
/// keeps the old net's shape until `do_composition_fixup` maps it, and a
/// read with the new `species` crosses columns of the old array
/// (`star/private/net.f90:589-691`): there is no defined result, so it is
/// an explicit error ([`XA_NET_CHANGE_ISSUE`]).
///
/// # Errors
/// [`StarError::InvalidInput`] while `xa` holds the old net's layout.
pub fn check_xa_follows_net(model: &StarModel) -> Result<(), StarError> {
    if let Some(old) = &model.aux.xa_net_before {
        return Err(StarError::InvalidInput(format!(
            "xa still holds the {} isotopes of the net before set_net \
             changed it to {} (star/private/net.f90:589-691, \
             adjust_xyz.f90:148): reading it with the new species has no \
             defined result ({XA_NET_CHANGE_ISSUE})",
            old.species, model.species
        )));
    }
    Ok(())
}

/// [`change_model_network`] with an explicit `adjust_abundances_for_new_isos`
/// (`change_net(id, adjust_abundances_for_new_isos, new_net_name, ierr)`,
/// `star/private/adjust_xyz.f90:51-59`): when `false`, isotopes absent from
/// the old net start at zero before `clean1` (`adjust_xyz.f90:357-358`).
///
/// # Errors
/// Returns [`StarError`] if `new_net_name` cannot be loaded or mass fractions
/// cannot be normalized cleanly.
pub fn change_model_network_with_adjust(
    model: &mut StarModel,
    new_net_name: &str,
    search_dir: Option<&Path>,
    adjust_abundances_for_new_isos: bool,
) -> Result<(), StarError> {
    change_model_network_with_adjust_and_extras(
        model,
        new_net_name,
        search_dir,
        adjust_abundances_for_new_isos,
        &mut crate::inlist::runner::DefaultStarExtras,
    )
}

/// [`change_model_network_with_adjust`] forwarding `extras` to
/// `do_micro_change_net_with_extras` (`star/private/adjust_xyz.f90:51-59`).
///
/// # Errors
/// Returns [`StarError`] if `new_net_name` cannot be loaded or mass fractions
/// cannot be normalized cleanly.
pub fn change_model_network_with_adjust_and_extras(
    model: &mut StarModel,
    new_net_name: &str,
    search_dir: Option<&Path>,
    adjust_abundances_for_new_isos: bool,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    let trimmed = new_net_name.trim();
    // `if (new_net_name == s% net_name) return` (`adjust_xyz.f90:93`).
    if model.job.net_name.trim() == trimmed {
        return Ok(());
    }
    // `old_num_isos`, `old_net_iso`, `old_chem_id` (`:95-99`): the layout
    // `xa` holds, which is the star's net unless an earlier `set_net`
    // changed it without a fixup.
    let old = model
        .aux
        .xa_net_before
        .clone()
        .unwrap_or_else(|| XaNetLayout {
            species: model.species,
            chem_id: model.chem_id.clone(),
            net_iso: model.net_iso.clone(),
        });
    // `call do_micro_change_net(s, new_net_name, ierr)` (`:101-106`).
    if let Err(e) =
        do_micro_change_net_with_extras(model, trimmed, search_dir, extras)
    {
        model.retry_message = String::from("micro_change_net failed");
        if model.controls.output.report_ierr {
            println!(" micro_change_net failed");
        }
        return Err(e);
    }
    // `:113-114`.
    println!(" change to \"{trimmed}\"");
    {
        use spyres_utils::fortran_format::FortranValue as V;
        let line = spyres_utils::fortran_write::write_list_directed(
            &[
                V::Str("number of species"),
                V::Int(i64::try_from(model.species).unwrap_or(i64::MAX)),
            ],
            false,
        )
        .map_err(StarError::InvalidInput)?;
        println!("{line}");
    }

    let nz = model.nz;
    let new_species = model.species;
    let new_chem_id = model.chem_id.clone();
    let catalog = NuclideCatalog::builtin_ref();
    let new_z: Vec<usize> = new_chem_id
        .iter()
        .map(|&cid| catalog.get_by_id(cid).map_or(15, |n| n.z))
        .collect();
    let new_buckets: Vec<usize> =
        new_z.iter().map(|&z| net_composition_bucket(z)).collect();
    let old_buckets: Vec<usize> = old
        .chem_id
        .iter()
        .map(|&cid| {
            let z = catalog.get_by_id(cid).map_or(15, |n| n.z);
            net_composition_bucket(z)
        })
        .collect();
    let new_iso_names = model.iso_names.clone();
    // `do_xa(s% nz, s% xh, s% xa)` and, with `generations > 1`,
    // `do_xa(s% nz_old, s% xh_old, s% xa_old)` (`:147-148`). Both read the
    // test temperature from the current `xh` (`get_test_lgT`,
    // `get_lnT_from_xh(s, loc)`, `:617-627`).
    let remap = |rows: usize, src: &[f64]| {
        remap_xa_for_network(
            rows,
            old.species,
            &old_buckets,
            &old.net_iso,
            src,
            new_species,
            &new_iso_names,
            &new_z,
            &new_buckets,
            &new_chem_id,
            &model.ln_t,
            &model.mlt_d,
            model.controls.initial_z,
            adjust_abundances_for_new_isos,
            model.controls.misc.lgt_lo_for_set_new_abundances,
            model.controls.misc.lgt_hi_for_set_new_abundances,
        )
    };
    let new_xa = remap(nz, &model.xa)?;
    let new_xa_old = if model.generations > 1 {
        let nz_old = model.xa_old.len() / old.species.max(1);
        if nz_old > nz || model.xa_old.len() != nz_old * old.species {
            // `get_test_lgT(loc)` reads `xh(i_lnT, loc)` up to `nz_old`
            // (`adjust_xyz.f90:617-627`), past the current model when
            // `nz_old > nz` (#169).
            return Err(StarError::InvalidInput(format!(
                "change_net with generations > 1 maps xa_old of {nz_old} \
                 cells reading lnT of the current {nz} (adjust_xyz.f90:148, \
                 617-627): no defined result ({XA_NET_CHANGE_ISSUE})"
            )));
        }
        Some(remap(nz_old, &model.xa_old)?)
    } else {
        None
    };
    model.xa = new_xa;
    if let Some(xo) = new_xa_old {
        model.xa_old = xo;
    }
    // `realloc(s% xa_start)` (`:145`) leaves it without values until the
    // next `save_start_values`; SPYRES starts it from the new `xa`.
    model.xa_start.clone_from(&model.xa);
    model.aux.xa_net_before = None;
    // The reallocations of `:116-146` (`dxdt_nuc`, `d_epsnuc_dX`,
    // `d_dXdt_nuc_dX`, `d_eps_grav_dX`, `dlnE_dxa_for_partials`, ...).
    model.d_epsnuc_dx.resize(nz * new_species, 0.0);
    model.d_epsnuc_dx.fill(0.0);
    model.dxdt_nuc.resize(nz * new_species, 0.0);
    model.dxdt_nuc.fill(0.0);
    model.d_dxdt_nuc_dlnd.resize(nz * new_species, 0.0);
    model.d_dxdt_nuc_dlnd.fill(0.0);
    model.d_dxdt_nuc_dlnt.resize(nz * new_species, 0.0);
    model.d_dxdt_nuc_dlnt.fill(0.0);
    model
        .d_dxdt_nuc_dx
        .resize(nz * new_species * new_species, 0.0);
    model.d_dxdt_nuc_dx.fill(0.0);
    model.aux.resize(nz, new_species);
    model.aux.d_eps_grav_dx.fill(0.0);
    model.aux.dln_e_dxa_for_partials.fill(0.0);
    model.aux.dln_peos_dxa_for_partials.fill(0.0);
    model.aux.micro_cache.clear();
    // `:159-160`.
    model.aux.need_to_setvars = true;
    model.set_prev_mesh_species_or_nvar_hydro_changed(true);
    Ok(())
}

/// Clamps each mass fraction of one zone to `[0, 1]`, then divides all by
/// their sequential sum when `|sum - 1| > 1e-12`
/// (`star/private/hydro_vars.f90:746-754`). Values already in range that sum
/// to 1 within the tolerance are left untouched.
pub(crate) fn clamp_and_renormalize_xa(xa: &mut [f64]) {
    for x in xa.iter_mut() {
        // `star/private/hydro_vars.f90:746-754`, `hydro_vars.o:527-52b`:
        // `minsd 1.0, x` then `maxsd 0.0, result`.
        *x = f_max_mesa(f_min_mesa(*x, 1.0), 0.0);
    }
    let mut sum_xa = 0.0;
    for &x in xa.iter() {
        sum_xa += x;
    }
    if (sum_xa - 1.0).abs() > 1.0e-12 {
        for x in xa.iter_mut() {
            *x /= sum_xa;
        }
    }
}

/// Evaluates `rho`, `t`, `r`, `rmid`, `grav`, and composition moments (`abar`,
/// `zbar`, `z2bar`, `z53bar`, `ye`, `xh_mass`, `yhe_mass`, `z_mass`) across all
/// `nz` zones (`set_basic_vars` in `star/private/hydro_vars.f90:696-760`).
///
/// # Errors
/// Returns [`StarError`] if gravitational mass computation or composition
/// lookup fails (non-finite `lnd`/`ln_t` propagate cleanly into `do_eos` as in
/// upstream `star/private/hydro_vars.f90:696-760`).
pub fn set_basic_vars(model: &mut StarModel) -> Result<(), StarError> {
    set_basic_vars_with(model, true)
}

/// Stores cell `k`'s composition moments, `mass_correction`
/// (`star/private/micro.f90:321-324`), and `(xh, yhe, z)` mass fractions from
/// `comp` (`star/private/star_utils.f90:2029-2043`).
fn write_cell_comp_moments(
    model: &mut StarModel,
    k: usize,
    comp: &spyres_chem::CompositionResult,
) {
    model.abar[k] = comp.abar;
    model.zbar[k] = comp.zbar;
    model.z2bar[k] = comp.z2bar;
    model.z53bar[k] = comp.z53bar;
    model.ye[k] = comp.ye;
    // `star/private/micro.f90:321-324`.
    model.aux.mass_correction[k] = comp.mass_correction;
    // `star/private/star_utils.f90:2029-2043` (`get_XYZ`, `star_utils.o:b5bb..b638`).
    let xh = f_min_mesa(f_max_mesa(comp.xh, 0.0), 1.0);
    let xhe = f_min_mesa(f_max_mesa(comp.xhe, 0.0), 1.0);
    model.xh_mass[k] = xh;
    model.yhe_mass[k] = xhe;
    model.z_mass[k] = f_min_mesa(f_max_mesa(1.0 - (xh + xhe), 0.0), 1.0);
}

/// [`set_basic_vars`] with the clamp and renormalization of `xa` made
/// optional. Upstream's `set_vars_for_solver` passes `skip_basic_vars =
/// .true.` (`star/private/solver_support.f90:824`), so inside the solver
/// `xa` keeps whatever sum it has (`star/private/hydro_vars.f90:746-754`
/// runs only from `set_vars`), while the composition moments and
/// `mass_correction` are still refreshed per cell by `do_eos_for_cell`
/// (`star/private/micro.f90:321-324`).
pub(crate) fn set_basic_vars_with(
    model: &mut StarModel,
    fix_xa: bool,
) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;

    model.set_m_and_dm();
    model.set_m_grav_and_grav()?;
    if model.aux.mass_correction.len() != nz {
        model.aux.mass_correction.resize(nz, 1.0);
    }
    for k in 0..nz {
        let lnd_k = model.lnd[k];
        let lnt_k = model.ln_t[k];
        model.rho[k] = spyres_math::exp(lnd_k);
        model.t[k] = spyres_math::exp(lnt_k);
        // The start-value latch and `set_rv_info`
        // (`star/private/hydro_vars.f90:719-745`).
        crate::state::star_utils_start::latch_start_values(model, k, k + 1);

        if fix_xa {
            clamp_and_renormalize_xa(
                &mut model.xa[k * species..(k + 1) * species],
            );
        }
        set_cell_composition(model, k)?;
    }
    // `star/private/hydro_vars.f90:758`: `set_vars_for_solver` passes
    // `skip_basic_vars = .true.` (`solver_support.f90:824`) and sets
    // `rmid` in `edit_lnR` (`solver_support.f90:1085`) instead.
    if fix_xa {
        model.set_rmid()?;
    }
    Ok(())
}

/// Composition moments of cell `k` as [`set_basic_vars`] refreshes them
/// for every cell before `do_eos` (the `basic_composition_info` call of
/// `do_eos_for_cell`, `star/private/micro.f90:321-324`, with the `get_XYZ`
/// clamps of `star/private/star_utils.f90:2029-2043`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] for an unknown isotope.
pub fn set_cell_composition(
    model: &mut StarModel,
    k: usize,
) -> Result<(), StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    let species = model.species;
    let xa_k = &model.xa[k * species..(k + 1) * species];
    let comp = get_composition_info(catalog, &model.chem_id, xa_k, true)
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "composition error at zone {k}: {e}"
            ))
        })?;
    if model.aux.mass_correction.len() != model.nz {
        model.aux.mass_correction.resize(model.nz, 1.0);
    }
    write_cell_comp_moments(model, k, &comp);
    Ok(())
}

/// Returns the shared [`HelmTable`] or maps table I/O errors into [`StarError`].
#[inline]
pub(crate) fn builtin_helm_table() -> Result<&'static HelmTable, StarError> {
    HelmTable::builtin()
        .map_err(|e| StarError::MicrophysicsError(e.to_string()))
}

/// Ensures EOS-populated auxiliary buffers on `model.aux` match `nz` and
/// `nz * species`.
fn ensure_eos_aux_len(model: &mut StarModel) {
    let nz = model.nz;
    let n_sp = nz * model.species;
    if model.aux.mass_correction.len() != nz {
        model.aux.mass_correction.resize(nz, 1.0);
    }
    if model.aux.eos_frac_pc.len() != nz {
        model.aux.eos_frac_pc.resize(nz, 0.0);
    }
    if model.aux.latent_ddlnt.len() != nz {
        model.aux.latent_ddlnt.resize(nz, 0.0);
    }
    if model.aux.latent_ddlnrho.len() != nz {
        model.aux.latent_ddlnrho.resize(nz, 0.0);
    }
    if model.aux.dln_e_dxa_for_partials.len() != n_sp {
        model.aux.dln_e_dxa_for_partials.resize(n_sp, 0.0);
    }
    if model.aux.dln_peos_dxa_for_partials.len() != n_sp {
        model.aux.dln_peos_dxa_for_partials.resize(n_sp, 0.0);
    }
    if model.aux.d_eos_dxa.len() != 2 * n_sp {
        model.aux.d_eos_dxa.resize(2 * n_sp, 0.0);
    }
    for v in [
        &mut model.aux.cv_for_partials,
        &mut model.aux.de_drho_for_partials,
        &mut model.aux.ds_drho_for_partials,
        &mut model.aux.ds_dt_for_partials,
        &mut model.aux.qq,
    ] {
        if v.len() != nz {
            v.resize(nz, 0.0);
        }
    }
}

/// `s% d_eos_dxa(:, :, k)` as `get_eos` leaves it in `do_eos_for_cell`
/// (`star/private/micro.f90:357-361`), in MESA's column-major order
/// (`(i_lnPgas, i_lnE)` per species). `store_eos_for_cell` does not write
/// it: RSP passes its own local array (`rsp_eval_eos_and_kap.f90:235`).
pub fn store_d_eos_dxa(model: &mut StarModel, k: usize, out: &EosEvalOutput) {
    ensure_eos_aux_len(model);
    let sp_base = k * model.species;
    for (j, [d_lnpgas_dxa, d_lne_dxa]) in
        out.d_dxa.iter().take(model.species).enumerate()
    {
        model.aux.d_eos_dxa[2 * (sp_base + j)] = *d_lnpgas_dxa;
        model.aux.d_eos_dxa[2 * (sp_base + j) + 1] = *d_lne_dxa;
    }
}

fn store_eos_fail(model: &StarModel, msg: String) -> StarError {
    if model.controls.stop_for_bad_nums {
        crate::solver::support::fatal_bad_num_error("store_eos_for_cell", msg)
    } else {
        StarError::MicrophysicsError(msg)
    }
}

/// Validates and stores one zone's EOS output (`store_eos_for_cell` in
/// `star/private/micro.f90:416-545`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if any thermodynamic output or
/// derivative is non-finite, out of physical range (`T, rho > 1e15`), or
/// non-positive (`cs^2 < 0`, `gamma1`, `grada`, `csound`, `chiT`, `chiRho`,
/// `Cv`, `Cp`), or fatal [`StarError::InvalidInput`] when
/// `stop_for_bad_nums` triggers (`star/private/micro.f90:448, 541`).
pub fn store_eos_for_cell(
    model: &mut StarModel,
    k: usize,
    out: &EosEvalOutput,
) -> Result<(), StarError> {
    if crate::io::replay_tap::active(model) {
        crate::io::replay_tap::eos(model, k, out);
    }
    ensure_eos_aux_len(model);
    for i in 0..NUM_EOS_BASIC_RESULTS {
        if is_bad(out.res[i] + out.d_dlnd[i] + out.d_dln_t[i]) {
            return Err(store_eos_fail(
                model,
                format!(
                    "store_eos_for_cell: non-finite EOS result[{i}] at zone {k}"
                ),
            ));
        }
    }

    let t_k = model.t[k];
    let rho_k = model.rho[k];
    if t_k > 1.0e15 || rho_k > 1.0e15 {
        return Err(store_eos_fail(
            model,
            format!(
                "store_eos_for_cell: T ({t_k}) or rho ({rho_k}) > 1e15 at zone {k}"
            ),
        ));
    }

    let ln_pgas = out.res[I_LN_PGAS];
    let pgas = spyres_math::exp(ln_pgas);
    // `star/private/micro.f90:464`: `s% Prad(k) = crad * T*T*T*T / 3d0`.
    let prad = ((((CRAD * t_k) * t_k) * t_k) * t_k) / 3.0;
    let peos = prad + pgas;
    let ln_peos = spyres_math::log(peos);

    let d_lnpgas_dlnd = out.d_dlnd[I_LN_PGAS];
    let d_lnpgas_dlnt = out.d_dln_t[I_LN_PGAS];
    let d_lnpeos_dlnd = pgas * d_lnpgas_dlnd / peos;
    let d_lnpeos_dlnt = (pgas * d_lnpgas_dlnt + 4.0 * prad) / peos;

    let ln_e = out.res[I_LN_E];
    let energy = spyres_math::exp(ln_e);
    let ln_s = out.res[I_LN_S];
    let entropy = spyres_math::exp(ln_s);
    let grada = out.res[I_GRAD_AD];
    let cv = out.res[I_CV];
    let cp = out.res[I_CP];
    let chi_rho = out.res[I_CHI_RHO];
    let chi_t = out.res[I_CHI_T];
    let gamma1 = out.res[I_GAMMA1];

    // `star/private/micro.f90:499-502, 508`: stored before `eval_csound`
    // and the key-value check, so a failed call leaves them as MESA does.
    model.aux.de_drho_for_partials[k] = out.d_dlnd[I_LN_E] * energy / rho_k;
    model.aux.cv_for_partials[k] = out.d_dln_t[I_LN_E] * energy / t_k;
    model.aux.ds_drho_for_partials[k] = out.d_dlnd[I_LN_S] * entropy / rho_k;
    model.aux.ds_dt_for_partials[k] = out.d_dln_t[I_LN_S] * entropy / t_k;
    model.aux.qq[k] = chi_t / (rho_k * t_k * chi_rho);

    let cs2 = gamma1 * peos / rho_k;
    if cs2 < 0.0 {
        return Err(store_eos_fail(
            model,
            format!("eval_csound: negative cs^2 ({cs2}) at zone {k}"),
        ));
    }
    let csound = cs2.sqrt();
    if gamma1 <= 0.0
        || grada <= 0.0
        || csound <= 0.0
        || is_bad(csound)
        || chi_t <= 0.0
        || chi_rho <= 0.0
        || cv <= 0.0
        || cp <= 0.0
    {
        return Err(store_eos_fail(
            model,
            format!(
                concat!(
                    "store_eos_for_cell: non-positive thermodynamic state at zone {} ",
                    "(gamma1={}, grada={}, csound={}, chiT={}, chiRho={}, Cv={}, Cp={})"
                ),
                k, gamma1, grada, csound, chi_t, chi_rho, cv, cp
            ),
        ));
    }

    // `star/private/micro.f90:480-481`.
    let gam = model.z53bar[k]
        * QE
        * QE
        * spyres_math::pow(
            FOUR_THIRDS_PI * AVO * rho_k * model.zbar[k] / model.abar[k],
            ONE_THIRD,
        )
        / (KERG * t_k);

    model.pgas[k] = pgas;
    model.ln_pgas[k] = ln_pgas;
    model.prad[k] = prad;
    model.peos[k] = peos;
    model.ln_peos[k] = ln_peos;
    model.energy[k] = energy;
    model.ln_e[k] = ln_e;
    model.entropy[k] = entropy;
    model.ln_s[k] = ln_s;
    model.grada[k] = grada;
    model.cv[k] = cv;
    model.cp[k] = cp;
    model.chi_rho[k] = chi_rho;
    model.chi_t[k] = chi_t;
    model.gamma1[k] = gamma1;
    model.gamma3[k] = out.res[I_GAMMA3];
    model.eta[k] = out.res[I_ETA];
    model.gam[k] = gam;
    model.mu[k] = out.res[I_MU];
    model.lnfree_e[k] = out.res[I_LN_FREE_E];
    model.csound[k] = csound;

    model.aux.eos_frac_pc[k] = out.res[I_FRAC_PC];
    model.aux.latent_ddlnt[k] = out.res[I_LATENT_DDLNT];
    model.aux.latent_ddlnrho[k] = out.res[I_LATENT_DDLNRHO];
    let species = model.species;
    let sp_base = k * species;
    for j in 0..species {
        let [d_lnpgas_dxa, d_lne_dxa] = out.d_dxa[j];
        model.aux.dln_e_dxa_for_partials[sp_base + j] = d_lne_dxa;
        model.aux.dln_peos_dxa_for_partials[sp_base + j] =
            pgas * d_lnpgas_dxa / peos;
    }

    model.ln_peos_ad[k] =
        StarAdOrder1::from_dlnd_dlnt_00(ln_peos, d_lnpeos_dlnd, d_lnpeos_dlnt);
    model.ln_e_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
        ln_e,
        out.d_dlnd[I_LN_E],
        out.d_dln_t[I_LN_E],
    );
    model.ln_s_ad[k] = StarAdOrder1::from_dlnd_dlnt_00(
        ln_s,
        out.d_dlnd[I_LN_S],
        out.d_dln_t[I_LN_S],
    );

    model.eos_res[k] = out.res;
    model.eos_d_dlnd[k] = out.d_dlnd;
    model.eos_d_dlnt[k] = out.d_dln_t;
    Ok(())
}

/// Tolerances of the constant-`(Pgas, T)` density solve
/// (`LOGRHO_TOL`, `LOGPGAS_TOL` in `star/private/micro.f90:311`).
const LOGRHO_TOL: f64 = 1.0e-8;
const LOGPGAS_TOL: f64 = 1.0e-8;

/// One cell of `do_eos_for_cell` with `fix_Pgas = .true.`
/// (`star/private/micro.f90:326-361`): solves for density at fixed
/// `(Pgas, T)` through `solve_eos_given_PgasT`
/// (`star/private/eos_support.f90:315-358`), sets `lnd = logRho*ln10` and
/// `rho = exp(lnd)`, then evaluates the EOS again at that state.
///
/// Returns `(lnd, rho, eos)`.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if the density solve or the EOS
/// evaluation fails, or if `logRho < -25`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_fix_pgas_cell(
    ht: &HelmTable,
    chem_id: &[usize],
    xa_k: &[f64],
    k: usize,
    ln_t: f64,
    t: f64,
    ln_pgas: f64,
    lnd_guess: f64,
    cfg: &spyres_eos::EosConfig,
) -> Result<(f64, f64, EosEvalOutput), StarError> {
    let log_t = ln_t / LN10;
    let log_pgas = ln_pgas / LN10;
    let inv = crate::micro::eos_support::solve_eos_given_pgas_t_with_cfg(
        ht,
        chem_id,
        xa_k,
        k,
        log_t,
        log_pgas,
        lnd_guess / LN10,
        LOGRHO_TOL,
        LOGPGAS_TOL,
        cfg,
    )?;
    if inv.log10_result < -25.0 {
        return Err(StarError::MicrophysicsError(format!(
            "do_eos_for_cell failed at zone {k}: logRho ({}) < -25",
            inv.log10_result
        )));
    }
    let lnd = inv.log10_result * LN10;
    let rho = spyres_math::exp(lnd);
    let log_rho = lnd / LN10;
    let mut out = eos_dt_get_zones_with_logs(
        ht,
        &[rho],
        &[log_rho],
        &[t],
        &[log_t],
        chem_id,
        xa_k,
        cfg,
    )
    .map_err(|e| {
        StarError::MicrophysicsError(format!(
            "do_eos_for_cell: get_eos failed at zone {k}: {e}"
        ))
    })?;
    let eos = out.pop().ok_or_else(|| {
        StarError::MicrophysicsError(format!(
            "do_eos_for_cell: get_eos returned no result at zone {k}"
        ))
    })?;
    Ok((lnd, rho, eos))
}

/// Evaluates constant-`(Pgas, T)` EOS (`fix_Pgas = .true.`) over zones
/// `k_lo..=k_hi`, updating composition moments, `lnd`/`rho`, and all
/// cell-centered thermodynamic fields through [`store_eos_for_cell`]
/// (`set_eos_with_mask` / `do_eos_for_cell` in `star/private/micro.f90:321-385`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if composition evaluation,
/// density inversion, `logRho >= -25`, or thermodynamic validation fails.
pub(crate) fn do_eos_fix_pgas_range(
    model: &mut StarModel,
    k_lo: usize,
    k_hi: usize,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || k_lo >= nz || k_lo > k_hi {
        return Ok(());
    }
    let k_end = k_hi.min(nz - 1);
    let species = model.species;
    let ht = builtin_helm_table()?;
    let catalog = NuclideCatalog::builtin_ref();
    ensure_eos_aux_len(model);

    for k in k_lo..=k_end {
        let comp = {
            let xa_k = &model.xa[k * species..(k + 1) * species];
            get_composition_info(catalog, &model.chem_id, xa_k, true).map_err(
                |e| {
                    StarError::MicrophysicsError(format!(
                        "do_eos_fix_pgas_range composition error at zone {k}: {e}"
                    ))
                },
            )?
        };
        write_cell_comp_moments(model, k, &comp);

        let (lnd_new, rho_new, eos) = solve_fix_pgas_cell(
            ht,
            &model.chem_id,
            &model.xa[k * species..(k + 1) * species],
            k,
            model.ln_t[k],
            model.t[k],
            model.ln_pgas[k],
            model.lnd[k],
            &model.eos_config,
        )?;
        model.lnd[k] = lnd_new;
        model.rho[k] = rho_new;
        // From the fresh `get_eos` at the solved density (`micro.f90:357`).
        store_d_eos_dxa(model, k, &eos);
        store_eos_for_cell(model, k, &eos)?;
    }
    Ok(())
}

/// `eos_test_partials` in `Get_eosDT_Results`, reached once through
/// `eosDT_get` (`eos/private/eosdt_eval.f90:264-268`,
/// `eos/public/eos_lib.f90:139`), then copied by the star in
/// `do_eos_for_cell` (`star/private/micro.f90:371-375`): the value is `abar`
/// from the same `basic_composition_info` (#1713). Both EOS loops
/// ([`do_eos_for_cell`] and the parallel `do_eos`) call it after a
/// successful `get_eos` for cell `k` (0-based).
fn copy_eos_test_partials(model: &mut StarModel, k: usize, abar: f64) {
    if model.controls.solver_test_eos_partials
        && crate::solver::test_partials::is_test_partials_cell(model, k)
    {
        println!(" eos_test_partials");
        model.aux.solver_test_partials_val = abar;
        model.aux.solver_test_partials_dval_dx = 0.0;
    }
}

/// Evaluates single-cell EOS and stores all cell-centered thermodynamic fields
/// including composition moments and `mass_correction` (`do_eos_for_cell` and
/// `store_stuff` in `star/private/micro.f90:292-413`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if composition lookup, `get_eos`, or
/// `store_eos_for_cell` fails, or fatal [`StarError::InvalidInput`] when
/// `stop_for_bad_nums` triggers (`star/private/micro.f90:367, 407`).
pub fn do_eos_for_cell(
    model: &mut StarModel,
    k: usize,
) -> Result<(), StarError> {
    ensure_eos_aux_len(model);
    let species = model.species;
    let xa_k = model.xa[k * species..(k + 1) * species].to_vec();
    let catalog = NuclideCatalog::builtin_ref();
    let comp = get_composition_info(catalog, &model.chem_id, &xa_k, true)
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "basic_composition_info failed in do_eos_for_cell at zone {k}: {e}"
            ))
        })?;
    write_cell_comp_moments(model, k, &comp);
    let log_t = model.ln_t[k] / LN10;
    let log_rho = model.lnd[k] / LN10;
    let stop_for_bad_nums = model.controls.stop_for_bad_nums;
    let out = match crate::micro::eos_support::get_eos(
        model,
        k,
        &xa_k,
        model.rho[k],
        log_rho,
        model.t[k],
        log_t,
    ) {
        Ok(out) => out,
        Err(err) => {
            if stop_for_bad_nums && err.is_retriable() {
                return Err(crate::solver::support::fatal_bad_num_error(
                    "do_eos_for_cell",
                    err,
                ));
            }
            return Err(err);
        }
    };
    let test_cell =
        crate::solver::test_partials::is_test_partials_cell(model, k);
    copy_eos_test_partials(model, k, comp.abar);
    store_d_eos_dxa(model, k, &out);
    model.ln_pgas[k] = out.res[I_LN_PGAS];
    model.pgas[k] = spyres_math::exp(model.ln_pgas[k]);
    if let Err(err) = store_eos_for_cell(model, k, &out) {
        if stop_for_bad_nums && err.is_retriable() {
            return Err(crate::solver::support::fatal_bad_num_error(
                "do_eos_for_cell",
                err,
            ));
        }
        return Err(err);
    }
    // `star/private/micro.f90:382-388`.
    if model.controls.solver_test_partials_write_eos_call_info && test_cell {
        write_eos_call_info(model, k, &comp, &out.res);
        if stop_for_bad_nums {
            return Err(StarError::InvalidInput(String::from(
                "mesa_error: do_eos_for_cell: write_eos_call_info \
                 (star/private/micro.f90:386)",
            )));
        }
    }
    Ok(())
}

/// `write_eos_call_info` (`star/private/star_utils.f90:3549-3608`) for cell
/// `k` (0-based), right after `store_stuff`, so `s% eos_frac_*(k)` and
/// `s% dE_dRho(k)` equal this call's `res` and `s% X(k)`, `s% Z(k)` its
/// `basic_composition_info` (`star/private/micro.f90:320-323, 472, 489-495`).
fn write_eos_call_info(
    model: &StarModel,
    k: usize,
    comp: &spyres_chem::CompositionResult,
    res: &[f64],
) {
    use crate::solver::progress::fmt1;
    use spyres_utils::fortran_format::FortranValue;
    let species = model.species;
    let (vars, _) =
        crate::state::star_utils_ext::model_var_and_equ_names(model);
    let nvar_hydro = vars.len().saturating_sub(species) as i64;
    let k1 = k as i64 + 1;
    let catalog = NuclideCatalog::builtin_ref();
    let xa_k = &model.xa[k * species..(k + 1) * species];
    let mut out = String::new();
    let mut line = |s: String| {
        out.push_str(&s);
        out.push('\n');
    };
    line(String::new());
    let mut sum = 0.0;
    for (j, &x) in xa_k.iter().enumerate() {
        let name = catalog
            .get_by_id(model.chem_id[j])
            .map_or(String::new(), |n| n.name.trim_end().to_string());
        let j1 = j as i64 + 1;
        // `write(*,4)`: `(a55,3i12,99(1pd26.16))` (`include/formats`).
        line(format!(
            "{}{:>12}{:>12}{:>12}{}",
            spyres_kap::op_mono::fortran_write::a55(&format!("xa(j,k) {name}")),
            j1,
            j1 + nvar_hydro,
            k1,
            spyres_kap::op_mono::fortran_write::d26_16(x)
        ));
    }
    // `sum(xa(:,k))`: gfortran sums in index order.
    for &x in xa_k {
        sum += x;
    }
    line(fmt1("sum(xa) =", &[sum]));
    line(fmt1("Pgas = ", &[model.pgas[k]]));
    line(fmt1("logPgas = ", &[model.ln_pgas[k] / LN10]));
    line(fmt1("rho = ", &[model.rho[k]]));
    line(fmt1("T = ", &[model.t[k]]));
    line(fmt1(
        "logQ = ",
        &[model.lnd[k] / LN10 - 2.0 * model.ln_t[k] / LN10 + 12.0],
    ));
    line(String::new());
    for (label, i) in [
        ("eos_frac_OPAL_SCVH", I_FRAC_OPAL_SCVH),
        ("eos_frac_HELM", I_FRAC_HELM),
        ("eos_frac_Skye", I_FRAC_SKYE),
        ("eos_frac_PC", I_FRAC_PC),
        ("eos_frac_FreeEOS", I_FRAC_FREE_EOS),
        ("eos_frac_CMS", I_FRAC_CMS),
        ("eos_frac_ideal", I_FRAC_IDEAL),
    ] {
        line(fmt1(label, &[res[i]]));
    }
    line(String::new());
    line(fmt1("Peos = ", &[model.peos[k]]));
    line(fmt1("Prad = ", &[model.prad[k]]));
    line(fmt1("logPeos = ", &[model.ln_peos[k] / LN10]));
    line(fmt1("logS = ", &[model.ln_s[k] / LN10]));
    line(fmt1("logE = ", &[model.ln_e[k] / LN10]));
    line(fmt1("energy = ", &[model.energy[k]]));
    line(fmt1("grada = ", &[model.grada[k]]));
    line(fmt1("Cv = ", &[model.cv[k]]));
    line(fmt1("dE_dRho = ", &[res[I_DE_DRHO]]));
    line(fmt1("cp = ", &[model.cp[k]]));
    line(fmt1("gamma1 = ", &[model.gamma1[k]]));
    line(fmt1("gamma3 = ", &[model.gamma3[k]]));
    line(fmt1("eta = ", &[model.eta[k]]));
    line(fmt1("gam = ", &[model.gam[k]]));
    line(fmt1("mu = ", &[model.mu[k]]));
    line(fmt1("log_free_e = ", &[model.lnfree_e[k] / LN10]));
    line(fmt1("chiRho = ", &[model.chi_rho[k]]));
    line(fmt1("chiT = ", &[model.chi_t[k]]));
    line(String::new());
    line(
        spyres_utils::fortran_write::write_list_directed(
            &[
                FortranValue::Str("do_eos_for_cell k, nz"),
                FortranValue::Int(k1),
                FortranValue::Int(model.nz as i64),
            ],
            false,
        )
        .unwrap_or_default(),
    );
    line(fmt1("logRho = ", &[model.lnd[k] / LN10]));
    line(fmt1("logT = ", &[model.ln_t[k] / LN10]));
    line(fmt1("z = ", &[comp.xz]));
    line(fmt1("x = ", &[comp.xh]));
    line(fmt1("abar = ", &[model.abar[k]]));
    line(fmt1("zbar = ", &[model.zbar[k]]));
    line(String::new());
    line(fmt1("tau = ", &[model.tau[k]]));
    line(String::new());
    line(
        spyres_utils::fortran_write::write_list_directed(
            &[
                FortranValue::Str("s% eos_rq% tiny_fuzz"),
                FortranValue::Real(model.eos_config.free_eos.tiny_fuzz),
            ],
            false,
        )
        .unwrap_or_default(),
    );
    line(String::new());
    print!("{out}");
}

/// Evaluates `do_eos_for_cell` over zones `k_lo..=k_hi` where `mask[k]` holds
/// (`set_eos_with_mask` in `star/private/micro.f90:258-289`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `mask.len() <= k_hi.min(nz - 1)`
/// or propagates any cell error from [`do_eos_for_cell`].
pub fn set_eos_with_mask(
    model: &mut StarModel,
    k_lo: usize,
    k_hi: usize,
    mask: &[bool],
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || k_lo >= nz || k_lo > k_hi {
        return Ok(());
    }
    let k_end = k_hi.min(nz - 1);
    if mask.len() <= k_end {
        return Err(StarError::InvalidInput(format!(
            "set_eos_with_mask: mask len {} <= k_end {k_end}",
            mask.len()
        )));
    }
    for k in k_lo..=k_end {
        if mask[k] {
            do_eos_for_cell(model, k)?;
        }
    }
    Ok(())
}

/// Latches negative `csound_start[k]` entries to the post-EOS `csound[k]`
/// (`star/private/micro.f90:84-88`, called from `set_hydro_vars`).
pub(crate) fn latch_csound_start(model: &mut StarModel) {
    let nz = model.nz;
    if model.aux.csound_start.len() != nz {
        model.aux.csound_start.resize(nz, -1.0e99);
    }
    for k in 0..nz {
        if model.aux.csound_start[k] < 0.0 {
            model.aux.csound_start[k] = model.csound[k];
        }
    }
}

/// Populates post-EOS face pressure values in `aux.p_face_ad[..nz].val` when
/// `!controls.u_flag` (`star/private/micro.f90:90-102`).
pub(crate) fn set_micro_face_values(model: &mut StarModel) {
    let nz = model.nz;
    if nz == 0 || model.controls.u_flag {
        return;
    }
    if model.aux.p_face_ad.len() != nz {
        model.aux.p_face_ad.resize(nz, StarAdOrder1::ZERO);
    }
    model.aux.p_face_ad[0].val = model.peos[0];
    for k in 1..nz {
        model.aux.p_face_ad[k].val = model.face_value_alfa_beta(&model.peos, k);
    }
}

/// Evaluates the equation of state (`do_eos`, `do_eos_for_cell`, and
/// `store_eos_for_cell` in `star/private/micro.f90:292-545`) across all zones.
///
/// Matches `star/private/micro.f90:292-545` and
/// `star/private/eos_support.f90:44-101`.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if EOS evaluation fails or yields
/// non-physical thermodynamic derivatives in any zone, or fatal
/// [`StarError::InvalidInput`] when `stop_for_bad_nums` triggers (`micro.f90:367,407`).
pub fn do_eos(model: &mut StarModel) -> Result<(), StarError> {
    let report = model.controls.output.report_ierr;
    let res = do_eos_inner(model);
    crate::controls::output::report_result_ierr(report, res)
}

fn do_eos_inner(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    let stop_for_bad_nums = model.controls.stop_for_bad_nums;
    let eos_ctx = EosZoneContext::new(&model.chem_id)?;
    let eos_cfg = &model.eos_config;
    let use_other_eos_component = model.aux.use_other_eos_component;
    let use_other_eos_results = model.aux.use_other_eos_results;
    let cell_outputs: Vec<Result<(EosEvalOutput, f64), StarError>> =
        if use_other_eos_component || use_other_eos_results {
            let handle = model.aux.other_eos.clone().ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "use_other_eos_component / use_other_eos_results requires \
                     an other_eos hook (eos/private/eosdt_eval.f90:256,299,345)",
                ))
            })?;
            let mut guard = handle.0.lock().map_err(|_| {
                StarError::InvalidInput(String::from(
                    "other_eos hook mutex poisoned",
                ))
            })?;
            (0..nz)
                .map(|k| {
                    let log_rho = model.lnd[k] / LN10;
                    let log_t = model.ln_t[k] / LN10;
                    let xa_k = &model.xa[k * species..(k + 1) * species];
                    eos_ctx.eval_cell_with_mass_correction_and_hooks(
                        k,
                        xa_k,
                        model.rho[k],
                        log_rho,
                        model.t[k],
                        log_t,
                        eos_cfg,
                        use_other_eos_component,
                        use_other_eos_results,
                        Some(guard.as_mut()),
                    )
                })
                .collect()
        } else {
            (0..nz)
                .into_par_iter()
                .map(|k| {
                    let log_rho = model.lnd[k] / LN10;
                    let log_t = model.ln_t[k] / LN10;
                    let xa_k = &model.xa[k * species..(k + 1) * species];
                    eos_ctx.eval_cell_with_mass_correction(
                        k,
                        xa_k,
                        model.rho[k],
                        log_rho,
                        model.t[k],
                        log_t,
                        eos_cfg,
                    )
                })
                .collect()
        };

    ensure_eos_aux_len(model);
    for (k, cell_res) in cell_outputs.into_iter().enumerate() {
        let (out, mass_corr) = match cell_res {
            Ok(out) => out,
            Err(err) => {
                if stop_for_bad_nums && err.is_retriable() {
                    return Err(crate::solver::support::fatal_bad_num_error(
                        "do_eos_for_cell",
                        err,
                    ));
                }
                return Err(err);
            }
        };
        // `star/private/micro.f90:321-324`.
        model.aux.mass_correction[k] = mass_corr;
        // The self-test hooks of `do_eos_for_cell` (`star/private/
        // micro.f90:371-375, 382-387`) at the one cell the self-test names,
        // with that cell's own `basic_composition_info`.
        let test_comp = if (model.controls.solver_test_eos_partials
            || model.controls.solver_test_partials_write_eos_call_info)
            && crate::solver::test_partials::is_test_partials_cell(model, k)
        {
            let xa_k = &model.xa[k * species..(k + 1) * species];
            Some(
                get_composition_info(
                    NuclideCatalog::builtin_ref(),
                    &model.chem_id,
                    xa_k,
                    true,
                )
                .map_err(|e| {
                    StarError::MicrophysicsError(format!(
                        "basic_composition_info failed in do_eos_for_cell at zone {k}: {e}"
                    ))
                })?,
            )
        } else {
            None
        };
        if let Some(comp) = &test_comp {
            copy_eos_test_partials(model, k, comp.abar);
        }
        store_d_eos_dxa(model, k, &out);
        if let Err(err) = store_eos_for_cell(model, k, &out) {
            if stop_for_bad_nums && err.is_retriable() {
                return Err(crate::solver::support::fatal_bad_num_error(
                    "do_eos_for_cell",
                    err,
                ));
            }
            return Err(err);
        }
        // `star/private/micro.f90:382-387`.
        if model.controls.solver_test_partials_write_eos_call_info {
            if let Some(comp) = &test_comp {
                write_eos_call_info(model, k, comp, &out.res);
                if stop_for_bad_nums {
                    return Err(StarError::InvalidInput(String::from(
                        "mesa_error: do_eos_for_cell: write_eos_call_info \
                         (star/private/micro.f90:386)",
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Pre-extracted nuclide weights and EOS table references for repeated
/// single-zone `get_eos` calls (`star/private/eos_support.f90:44-101`).
pub struct EosZoneContext {
    ht: &'static HelmTable,
    dt_tables: &'static EosDtTableSet,
    cms_tables: &'static CmsTableSet,
    props: SpeciesProps,
    z_int: Vec<usize>,
    azion: Vec<f64>,
    acmi: Vec<f64>,
    a_baryon: Vec<f64>,
}

impl EosZoneContext {
    /// Builds an [`EosZoneContext`] for `chem_id` using the built-in EOS
    /// tables and nuclide catalog.
    pub fn new(chem_id: &[usize]) -> Result<Self, StarError> {
        let ht = builtin_helm_table()?;
        let catalog = NuclideCatalog::builtin_ref();
        let props =
            SpeciesProps::from_catalog(catalog, chem_id).map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "get_eos composition catalog error: {e}"
                ))
            })?;
        let n = chem_id.len();
        let mut z_int = Vec::with_capacity(n);
        let mut azion = Vec::with_capacity(n);
        let mut acmi = Vec::with_capacity(n);
        let mut a_baryon = Vec::with_capacity(n);
        for &cid in chem_id {
            let nuc = catalog.get_by_id(cid).ok_or_else(|| {
                StarError::MicrophysicsError(format!(
                    "get_eos unknown chem_id {cid}"
                ))
            })?;
            z_int.push(nuc.z as usize);
            azion.push(nuc.z as f64);
            acmi.push(nuc.w);
            a_baryon.push(nuc.z_plus_n as f64);
        }
        Ok(Self {
            ht,
            dt_tables: EosDtTableSet::builtin(),
            cms_tables: CmsTableSet::builtin(),
            props,
            z_int,
            azion,
            acmi,
            a_baryon,
        })
    }

    /// Evaluates single-zone `get_eos` at explicit `(xa, rho, log_rho, t, log_t)`
    /// (`get_eos` in `star/private/eos_support.f90:44-101`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_cell(
        &self,
        k: usize,
        xa: &[f64],
        rho: f64,
        log_rho: f64,
        t: f64,
        log_t: f64,
        cfg: &EosConfig,
    ) -> Result<EosEvalOutput, StarError> {
        self.eval_cell_with_mass_correction(k, xa, rho, log_rho, t, log_t, cfg)
            .map(|(eos, _)| eos)
    }

    /// Evaluates single-zone `get_eos` and also returns `comp.mass_correction`
    /// (`basic_composition_info` in `star/private/micro.f90:321-324`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_cell_with_mass_correction(
        &self,
        k: usize,
        xa: &[f64],
        rho: f64,
        log_rho: f64,
        t: f64,
        log_t: f64,
        cfg: &EosConfig,
    ) -> Result<(EosEvalOutput, f64), StarError> {
        self.eval_cell_with_mass_correction_and_hooks(
            k, xa, rho, log_rho, t, log_t, cfg, false, false, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_cell_with_mass_correction_and_hooks(
        &self,
        k: usize,
        xa: &[f64],
        rho: f64,
        log_rho: f64,
        t: f64,
        log_t: f64,
        cfg: &EosConfig,
        use_other_eos_component: bool,
        use_other_eos_results: bool,
        other: Option<&mut dyn spyres_eos::other::OtherEosHooks>,
    ) -> Result<(EosEvalOutput, f64), StarError> {
        // `star/private/eos_support.f90:70-76`: hard lower logRho cutoff.
        if log_rho < -25.0 {
            return Err(StarError::MicrophysicsError(format!(
                "get_eos failed at zone {k}: logRho ({log_rho}) < -25"
            )));
        }
        let comp = get_composition_info_from_props(&self.props, xa, true);
        let eos = if use_other_eos_component || use_other_eos_results {
            spyres_eos::blend_dt::eos_dt_get_from_weights_with_tables_and_hooks(
                self.ht,
                self.dt_tables,
                self.cms_tables,
                comp.xh,
                comp.xz,
                rho,
                log_rho,
                t,
                log_t,
                comp.abar,
                comp.zbar,
                None,
                xa,
                &self.z_int,
                &self.azion,
                &self.acmi,
                &self.a_baryon,
                cfg,
                use_other_eos_component,
                use_other_eos_results,
                other,
            )
        } else {
            eos_dt_get_from_weights_with_tables(
                self.ht,
                self.dt_tables,
                self.cms_tables,
                comp.xh,
                comp.xz,
                rho,
                log_rho,
                t,
                log_t,
                comp.abar,
                comp.zbar,
                xa,
                &self.z_int,
                &self.azion,
                &self.acmi,
                &self.a_baryon,
                cfg,
            )
        }
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "get_eos failed at zone {k}: {e}"
            ))
        })?;
        Ok((eos, comp.mass_correction))
    }
}

/// Minimum composition change `|xa(j, k) - xa_start(j, k)|` required before
/// `fix_d_eos_dxa_partials` evaluates finite-difference EOS composition
/// partials (`dxa_threshold` in `star/private/hydro_eqns.f90:400`).
const FIX_DXA_THRESHOLD: f64 = 1.0e-4;

/// Revises `dln_e_dxa_for_partials` and `dln_peos_dxa_for_partials` via
/// finite differences for zones using EOS components that lack analytic
/// composition derivatives (`PC`, `Skye`, `ideal`)
/// (`fix_d_eos_dxa_partials` in `star/private/hydro_eqns.f90:131-137, 373-544`).
///
/// For each zone `k` with `frac_without_dxa = eos_frac_PC + eos_frac_Skye +
/// eos_frac_ideal > 0` and each species `j` with
/// `|xa(j, k) - xa_start(j, k)| >= 1e-4`, evaluates the EOS at `xa_start` and
/// at `xa_start` with species `j` shifted by `dxa = xa(j, k) - xa_start(j, k)`,
/// combining analytic `dres_dxa` with the `frac_without_dxa`-weighted finite
/// difference. On a perturbed-composition EOS failure or non-finite
/// `res(i_lnPgas)`, zeroes both partial arrays for cell `k` without error
/// (`star/private/hydro_eqns.f90:462-469`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `get_eos` fails at `xa_start` or
/// if any revised composition partial is non-finite (`check_dxa` in
/// `star/private/hydro_eqns.f90:529-544`).
pub fn fix_d_eos_dxa_partials(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    let species = model.species;
    if nz == 0
        || species == 0
        || model.xa_start.len() != nz * species
        || model.eos_res.len() != nz
    {
        return Ok(());
    }
    ensure_eos_aux_len(model);

    let mut active_zones: Vec<(usize, f64)> = Vec::new();
    for k in 0..nz {
        // `star/private/hydro_eqns.f90:410`.
        let frac_without_dxa = model.eos_res[k][I_FRAC_PC]
            + model.eos_res[k][I_FRAC_SKYE]
            + model.eos_res[k][I_FRAC_IDEAL];
        if frac_without_dxa <= 0.0 {
            continue;
        }
        let base = k * species;
        let xa_k = &model.xa[base..base + species];
        let xa_start_k = &model.xa_start[base..base + species];
        if xa_start_k.iter().all(|&x| x == 0.0) {
            continue;
        }
        let has_large_dxa = xa_k
            .iter()
            .zip(xa_start_k.iter())
            .any(|(&x, &xs)| (x - xs).abs() >= FIX_DXA_THRESHOLD);
        if has_large_dxa {
            active_zones.push((k, frac_without_dxa));
        }
    }
    if active_zones.is_empty() {
        return Ok(());
    }

    let ctx = EosZoneContext::new(&model.chem_id)?;
    let updates: Result<Vec<(usize, Vec<f64>, Vec<f64>)>, StarError> =
        active_zones
            .into_par_iter()
            .map(|(k, frac_without_dxa)| {
                let base = k * species;
                let xa_k = &model.xa[base..base + species];
                let xa_start_k = &model.xa_start[base..base + species];
                let rho = model.rho[k];
                let log_rho = model.lnd[k] / LN10;
                let t = model.t[k];
                let log_t = model.ln_t[k] / LN10;
                let pgas = model.pgas[k];
                let peos = model.peos[k];

                // `star/private/hydro_eqns.f90:441-451`: baseline EOS at
                // `xa_start(:, k)` is invariant across species `j`.
                let base_eos = ctx.eval_cell(
                    k,
                    xa_start_k,
                    rho,
                    log_rho,
                    t,
                    log_t,
                    &model.eos_config,
                )?;
                let lne_with_xa_start = base_eos.res[I_LN_E];
                let lnpgas_with_xa_start = base_eos.res[I_LN_PGAS];

                let mut dln_e_k =
                    model.aux.dln_e_dxa_for_partials[base..base + species]
                        .to_vec();
                let mut dln_p_k =
                    model.aux.dln_peos_dxa_for_partials[base..base + species]
                        .to_vec();
                let mut xa_start_1 = xa_start_k.to_vec();

                for j in 0..species {
                    let dxa = xa_k[j] - xa_start_k[j];
                    if dxa.abs() < FIX_DXA_THRESHOLD {
                        continue;
                    }
                    // `star/private/hydro_eqns.f90:455-473`.
                    xa_start_1.copy_from_slice(xa_start_k);
                    xa_start_1[j] = xa_start_k[j] + dxa;
                    let pert = ctx.eval_cell(
                        k,
                        &xa_start_1,
                        rho,
                        log_rho,
                        t,
                        log_t,
                        &model.eos_config,
                    );
                    let out = match pert {
                        Ok(out) if !is_bad(out.res[I_LN_PGAS]) => out,
                        _ => {
                            // `star/private/hydro_eqns.f90:462-469`: punt
                            // silently by zeroing cell partials.
                            dln_e_k.fill(0.0);
                            dln_p_k.fill(0.0);
                            return Ok((k, dln_e_k, dln_p_k));
                        }
                    };
                    let [d_lnpgas_dxa, d_lne_dxa] = out.d_dxa[j];

                    // `star/private/hydro_eqns.f90:480-485`.
                    let dlne = d_lne_dxa
                        + frac_without_dxa
                            * (out.res[I_LN_E] - lne_with_xa_start)
                            / dxa;
                    if is_bad(dlne) {
                        return Err(StarError::MicrophysicsError(format!(
                            "fix_d_eos_dxa_partials: bad dlnE_dxa_for_partials \
                             ({dlne}) at zone {k}, species {j}"
                        )));
                    }
                    dln_e_k[j] = dlne;

                    let dlnp = pgas * d_lnpgas_dxa / peos
                        + frac_without_dxa
                            * (pgas / peos)
                            * (out.res[I_LN_PGAS] - lnpgas_with_xa_start)
                            / dxa;
                    if is_bad(dlnp) {
                        return Err(StarError::MicrophysicsError(format!(
                            "fix_d_eos_dxa_partials: bad dlnPeos_dxa_for_partials \
                             ({dlnp}) at zone {k}, species {j}"
                        )));
                    }
                    dln_p_k[j] = dlnp;
                }
                Ok((k, dln_e_k, dln_p_k))
            })
            .collect();

    for (k, dln_e_k, dln_p_k) in updates? {
        let base = k * species;
        model.aux.dln_e_dxa_for_partials[base..base + species]
            .copy_from_slice(&dln_e_k);
        model.aux.dln_peos_dxa_for_partials[base..base + species]
            .copy_from_slice(&dln_p_k);
    }
    Ok(())
}

/// Evaluates thermal neutrino loss rates `non_nuc_neu`, per-channel losses
/// (`nonnucneu_{plas,brem,phot,pair,reco}`), and partial derivatives across all
/// `nz` zones (`do_neu_for_cell` in `star/private/neu.f90:49-127`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `neu_get` fails, or the
/// installed `other_neu` hook's error.
pub fn do_neu(model: &mut StarModel) -> Result<(), StarError> {
    let report = model.controls.output.report_ierr;
    let res = do_neu_inner(model);
    crate::controls::output::report_result_ierr(report, res)
}

/// Evaluates thermal neutrino energy loss rates and partials across all zones
/// (`do_neu_for_cell` / `do_clear_neu_for_cell` in `star/private/neu.f90:49-127`).
///
/// # Errors
/// Returns [`StarError`] if `neu_get` or the `other_neu` hook fails.
pub fn do_neu_inner(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if model.aux.nonnucneu_channels.len() != nz {
        model.aux.nonnucneu_channels.resize(nz, [0.0; 5]);
    }
    let factor = model.controls.non_nuc_neu_factor;
    // `star/private/neu.f90:67-70`: `do_clear_neu_for_cell` runs before the
    // `use_other_neu` check (`star/private/neu.f90:78`).
    if factor <= 0.0 {
        model.non_nuc_neu.fill(0.0);
        model.d_non_nuc_neu_dlnd.fill(0.0);
        model.d_non_nuc_neu_dlnt.fill(0.0);
        model.aux.nonnucneu_channels.fill([0.0; 5]);
        return Ok(());
    }
    // `star/private/neu.f90:78-88`: `use_other_neu` calls `s% other_neu`,
    // whose default `null_other_neu` calls `neu_get` with the same arguments
    // (`star/other/other_neu.f90:30-52`, `star/private/init.f90:627`).
    let other_neu = if model.controls.use_other_neu {
        model.aux.other_neu.clone()
    } else {
        None
    };
    // `do1_neu_kap` tests `s% T(k) >= Tmin_neu` with the fixed
    // `Tmin_neu = 1d7` (`star/private/micro.f90:221`, `neu/public/neu_def.f90:24`);
    // upstream has no `min_t_for_neu` control.
    const T_MIN_NEU: f64 = 1.0e7;
    let min_t = T_MIN_NEU;
    let stop_for_bad_nums = model.controls.stop_for_bad_nums;

    let flags = NeuFlags::all();
    let results: Result<Vec<(f64, f64, f64, [f64; 5])>, StarError> = (0..nz)
        .into_par_iter()
        .map(|k| {
            let t_k = model.t[k];
            if t_k < min_t {
                return Ok((0.0, 0.0, 0.0, [0.0; 5]));
            }
            let rho_k = model.rho[k];
            let log_t = model.ln_t[k] / LN10;
            let log_rho = model.lnd[k] / LN10;
            let NeuResult {
                total,
                pair,
                plas,
                phot,
                brem,
                reco,
                ..
            } = match &other_neu {
                Some(hook) => hook.0.other_neu(
                    &crate::micro::other_hooks::OtherNeuArgs {
                        k,
                        t: t_k,
                        log10_t: log_t,
                        rho: rho_k,
                        log10_rho: log_rho,
                        abar: model.abar[k],
                        zbar: model.zbar[k],
                        log10_tlim: 7.5,
                        flags,
                    },
                )?,
                None => neu_get(
                    Some(t_k),
                    Some(log_t),
                    Some(rho_k),
                    Some(log_rho),
                    model.abar[k],
                    model.zbar[k],
                    7.5,
                    flags,
                )
                .map_err(|e| {
                    StarError::MicrophysicsError(format!(
                        "neu_get failed at zone {k}: {e}"
                    ))
                })?,
            };
            // `star/private/neu.f90:106-115`: `loss(:)` is scaled by
            // `non_nuc_neu_factor` when `!= 1` before multiplying by `rho`/`T`,
            // while `sources(:, ineu)` channels remain unscaled.
            let (val, d_rho_scaled, d_t_scaled) = if factor == 1.0 {
                (total.val, total.d_rho, total.d_t)
            } else {
                (
                    total.val * factor,
                    total.d_rho * factor,
                    total.d_t * factor,
                )
            };
            if is_bad(val) {
                if stop_for_bad_nums {
                    return Err(crate::solver::support::fatal_bad_num_error(
                        "do_neu_for_cell",
                        format_args!(
                            "bad s% non_nuc_neu({k}) = {val}"
                        ),
                    ));
                }
                return Err(StarError::MicrophysicsError(format!(
                    "do_neu_for_cell: non-finite non_nuc_neu ({val}) at zone {k}"
                )));
            }
            Ok((
                val,
                d_rho_scaled * rho_k,
                d_t_scaled * t_k,
                [plas.val, brem.val, phot.val, pair.val, reco.val],
            ))
        })
        .collect();

    for (k, (val, dlnd, dlnt, channels)) in results?.into_iter().enumerate() {
        model.non_nuc_neu[k] = val;
        model.d_non_nuc_neu_dlnd[k] = dlnd;
        model.d_non_nuc_neu_dlnt[k] = dlnt;
        model.aux.nonnucneu_channels[k] = channels;
    }
    Ok(())
}

/// Evaluates Rosseland mean opacity `opacity` (radiative + Compton + electron
/// conduction, or simple electron scattering) in parallel across all `nz` zones
/// and integrates optical depth `tau` inward from the surface (`do_kap_for_cell`
/// in `star/private/micro.f90:548-664` and `star/private/kap_support.f90:245-307`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `use_other_kap` is active without a
/// hook, or [`StarError::MicrophysicsError`] if opacity evaluation fails.
pub fn do_kap(model: &mut StarModel) -> Result<(), StarError> {
    eval_kap_all_cells(model)?;
    do_get_tau(model)
}

/// `s% extra_opacity_factor(1:nz)` in `set_micro_vars`
/// (`star/private/micro.f90:152-156`): the `other_opacity_factor` hook under
/// `use_other_opacity_factor` (upstream's `default_other_opacity_factor`,
/// `star/other/other_opacity_factor.f90:30-39`, when no case hook is
/// installed), else `opacity_factor`.
///
/// # Errors
/// Propagates an error from the hook.
pub fn set_extra_opacity_factor(
    model: &mut StarModel,
) -> Result<(), StarError> {
    let nz = model.nz;
    model.aux.extra_opacity_factor.resize(nz, 0.0);
    if model.controls.use_other_opacity_factor {
        if let Some(hook) = model.aux.other_opacity_factor.clone() {
            return hook.apply(model);
        }
    }
    model.aux.extra_opacity_factor[..nz].fill(model.controls.opacity_factor);
    Ok(())
}

/// Opacity for every zone without touching `tau` (the `do_kap_for_cell` part
/// of `do1_neu_kap`, `star/private/micro.f90:219-237`).
///
/// # Errors
/// As [`do_kap`].
pub(crate) fn eval_kap_all_cells(
    model: &mut StarModel,
) -> Result<(), StarError> {
    let report = model.controls.output.report_ierr;
    let res = if model.nz > 0 {
        eval_kap_for_range(model, 0, model.nz - 1)
    } else if model.controls.use_other_kap && model.aux.other_kap_get.is_none()
    {
        Err(StarError::InvalidInput(String::from(
            crate::micro::other_hooks::NULL_OTHER_KAP_GET_ERROR,
        )))
    } else {
        Ok(())
    };
    crate::controls::output::report_result_ierr(report, res)
}

fn tau_bad_value_error(report_ierr: bool, detail: String) -> StarError {
    if report_ierr {
        StarError::InvalidInput(format!("mesa_error (report_ierr) in {detail}"))
    } else {
        StarError::MicrophysicsError(detail)
    }
}

/// Evaluates surface-cell optical-depth increment $\Delta\tau_1$ (`get_dtau1`
/// in `star/private/star_utils.f90:846-868`).
///
/// # Errors
/// Returns non-retriable [`StarError::InvalidInput`] when `report_ierr` is
/// active (matching `mesa_error` at `star_utils.f90:866`) or retriable
/// [`StarError::MicrophysicsError`] when `dm(0)*opacity(0)/(pi4*rmid(0)^2)`
/// is non-finite (`#719`).
pub fn get_dtau1(model: &StarModel) -> Result<f64, StarError> {
    if model.nz == 0 {
        return Ok(0.0);
    }
    let dtau1 = model.dm[0] * model.opacity[0]
        / (FOUR_PI * model.rmid[0] * model.rmid[0]);
    if is_bad(dtau1) {
        let report = model.controls.output.report_ierr;
        if report {
            let r2 = model.r.get(1).copied().unwrap_or(model.r_center);
            eprintln!(
                "get_dtau1 error: dtau1 = {dtau1:.16e}, dm(1) = {:.16e}, \
                 opacity(1) = {:.16e}, rmid(1) = {:.16e}, r(1) = {:.16e}, r(2) = {r2:.16e}",
                model.dm[0], model.opacity[0], model.rmid[0], model.r[0]
            );
        }
        return Err(tau_bad_value_error(
            report,
            format!(
                "get_dtau1 failed at surface cell 0: non-finite dtau1 ({dtau1})"
            ),
        ));
    }
    Ok(dtau1)
}

/// Checked optical-depth integration returning `tau_center`
/// (`get_tau` in `star/private/star_utils.f90:871-902`).
pub(crate) fn get_tau_checked_inner(
    model: &mut StarModel,
) -> Result<f64, StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(0.0);
    }
    let report = model.controls.output.report_ierr;
    let mut dtau = get_dtau1(model)?;
    model.tau[0] = model.controls.tau_factor * model.tau_base;
    let mut tau_center = model.tau[0] + dtau;
    for k in 1..nz {
        model.tau[k] = model.tau[k - 1] + dtau;
        dtau = model.dm[k] * model.opacity[k]
            / (FOUR_PI * model.rmid[k] * model.rmid[k]);
        if is_bad(dtau) {
            let zone1 = k + 1;
            if report {
                eprintln!(
                    "get_tau error: dtau({zone1}) = {dtau:.16e}, dm = {:.16e}, \
                     opacity = {:.16e}, rmid = {:.16e}",
                    model.dm[k], model.opacity[k], model.rmid[k]
                );
            }
            return Err(tau_bad_value_error(
                report,
                format!("get_tau failed at zone {k}: non-finite dtau ({dtau})"),
            ));
        }
        if k + 1 == nz {
            tau_center = model.tau[k] + dtau;
        }
    }
    Ok(tau_center)
}

/// `get_tau` with early error on `get_dtau1` or bad `dtau(k)`, as
/// `set_hydro_vars` calls it after `set_micro_vars`
/// (`star/private/hydro_vars.f90:527`, `star_utils.f90:846-902`).
///
/// Diagnostics are already printed inside [`get_dtau1`] and
/// [`get_tau_checked_inner`] when `report_ierr` is active, so this wrapper
/// forwards their result directly without duplicate logging.
///
/// # Errors
/// Returns non-retriable [`StarError::InvalidInput`] on a non-finite `dtau`
/// when `report_ierr` is active (`star_utils.f90:866, 895`), else retriable
/// [`StarError::MicrophysicsError`].
pub(crate) fn do_get_tau(model: &mut StarModel) -> Result<(), StarError> {
    get_tau_checked_inner(model).map(|_| ())
}

/// Validates optical-depth increments against non-finite values, emitting
/// upstream cell diagnostics when `report_ierr` is active
/// (`get_dtau1` and `get_tau` in `star/private/star_utils.f90:846-902`).
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if any zone produces a non-finite
/// `dtau` or `tau`.
pub fn check_tau_with_report_ierr(model: &StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    let report = model.controls.output.report_ierr;
    for k in 0..nz {
        let dtau = model.dm[k] * model.opacity[k]
            / (FOUR_PI * model.rmid[k] * model.rmid[k]);
        if is_bad(dtau) || is_bad(model.tau[k]) {
            let zone1 = k + 1;
            if report {
                eprintln!(
                    "get_tau error: dtau({zone1}) = {dtau:.16e}, dm = {:.16e}, opacity = {:.16e}, rmid = {:.16e}",
                    model.dm[k], model.opacity[k], model.rmid[k]
                );
            }
            return Err(StarError::MicrophysicsError(format!(
                "get_tau failed at zone {k}: non-finite dtau ({dtau})"
            )));
        }
    }
    Ok(())
}

/// `(opacity, d_opacity_dlnd, d_opacity_dlnT, kap_fracs, kap_frac_op_mono)`
/// of one cell of [`eval_kap_for_range`].
type KapCell = (f64, f64, f64, [f64; 4], f64);

/// Evaluates `do_kap_for_cell` (`star/private/micro.f90:548-664` and
/// `star/private/kap_support.f90:245-307`) in parallel across cells
/// `k_lo..=k_hi`, updating `opacity`, `d_opacity_dlnd`, `d_opacity_dlnt`, and
/// `aux.kap_frac` and `aux.kap_frac_op_mono` in deterministic index order
/// without touching `tau`.
///
/// Shared by [`do_kap`], `predictive_mix::eval_mixing_coeffs`,
/// `conv_premix::update_model`, and `phase_separation::update_model_range`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `use_other_kap` is active without a
/// hook, or [`StarError::MicrophysicsError`] if composition or opacity
/// evaluation fails.
pub fn eval_kap_for_range(
    model: &mut StarModel,
    k_lo: usize,
    k_hi: usize,
) -> Result<(), StarError> {
    // `s% op_mono_factors` (`star/private/net.f90:676-683`), which the
    // `'hu'` OP mono opacity reads (`star/private/kap_support.f90:320-322`).
    let op_mono_factors = if model.controls.op_mono.is_hu()
        && crate::micro::op_mono::op_mono_may_be_active(&model.controls.op_mono)
    {
        crate::micro::other_hooks::op_mono_factors(model)?
    } else {
        Vec::new()
    };
    // `star/private/kap_support.f90:481-487`: `other_kap_get` replaces
    // `kap_get` when `use_other_kap` is set.
    let other_kap = if model.controls.use_other_kap {
        Some(model.aux.other_kap_get.clone().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                crate::micro::other_hooks::NULL_OTHER_KAP_GET_ERROR,
            ))
        })?)
    } else {
        None
    };
    let use_other_elect_cond = model.aux.use_other_elect_cond_opacity;
    let use_other_compton = model.aux.use_other_compton_opacity;
    let use_other_radiative = model.aux.use_other_radiative_opacity;
    let other_kap_hooks =
        if use_other_elect_cond || use_other_compton || use_other_radiative {
            Some(model.aux.other_kap_hooks.clone().ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "use_other_*_opacity = .true. requires an other_kap_hooks \
                     handler (kap/private/kap_eval.f90:145, 175, 726)",
                ))
            })?)
        } else {
            None
        };
    let other_op_mono_hook = model.aux.other_kap_get_op_mono.clone();
    struct GatedKapHooks<'a> {
        inner: &'a (dyn KapHooks + Send + Sync),
        use_elect_cond: bool,
        use_compton: bool,
        use_radiative: bool,
    }
    impl KapHooks for GatedKapHooks<'_> {
        fn other_elect_cond_opacity(
            &self,
            cfg: &spyres_kap::KapConfig,
            zbar: f64,
            log_rho: f64,
            log_t: f64,
        ) -> Option<Result<(f64, f64, f64), KapError>> {
            self.use_elect_cond.then(|| {
                self.inner.other_elect_cond_opacity(cfg, zbar, log_rho, log_t)
            })?
        }
        fn other_compton_opacity(
            &self,
            cfg: &spyres_kap::KapConfig,
            rho: f64,
            t: f64,
            lnfree_e: f64,
            d_lnfree_e_dln_rho: f64,
            d_lnfree_e_dln_t: f64,
            eta: f64,
            d_eta_dln_rho: f64,
            d_eta_dln_t: f64,
        ) -> Option<Result<(f64, f64, f64), KapError>> {
            self.use_compton.then(|| {
                self.inner.other_compton_opacity(
                    cfg,
                    rho,
                    t,
                    lnfree_e,
                    d_lnfree_e_dln_rho,
                    d_lnfree_e_dln_t,
                    eta,
                    d_eta_dln_rho,
                    d_eta_dln_t,
                )
            })?
        }
        fn other_radiative_opacity(
            &self,
            cfg: &spyres_kap::KapConfig,
            x: f64,
            z: f64,
            xc: f64,
            xn: f64,
            xo: f64,
            xne: f64,
            log_rho: f64,
            log_t: f64,
        ) -> Option<Result<(f64, f64, f64, f64, f64, f64), KapError>> {
            self.use_radiative.then(|| {
                self.inner.other_radiative_opacity(
                    cfg, x, z, xc, xn, xo, xne, log_rho, log_t,
                )
            })?
        }
    }
    let gated_kap_hooks = other_kap_hooks.as_ref().map(|h| GatedKapHooks {
        inner: h.0.as_ref(),
        use_elect_cond: use_other_elect_cond,
        use_compton: use_other_compton,
        use_radiative: use_other_radiative,
    });
    let kap_hooks_ref = gated_kap_hooks.as_ref();
    let nz = model.nz;
    if nz == 0 || k_lo >= nz || k_lo > k_hi {
        return Ok(());
    }
    let k_end = k_hi.min(nz - 1);
    // One `get_kap` per cell, each counted under `doing_timing`
    // (`star/private/kap_support.f90:255`).
    for _ in k_lo..=k_end {
        model.aux.timing.count_get_kap();
    }
    let species = model.species;
    if model.aux.kap_frac.len() != nz {
        model.aux.kap_frac.resize(nz, [0.0; 4]);
    }
    if model.aux.kap_frac_op_mono.len() != nz {
        model.aux.kap_frac_op_mono.resize(nz, 0.0);
    }
    let catalog = NuclideCatalog::builtin_ref();
    let iso_z: Vec<usize> = model
        .chem_id
        .iter()
        .map(|&cid| catalog.get_by_id(cid).map_or(0, |n| n.z))
        .collect();
    let iso_h12: Vec<bool> = model
        .chem_id
        .iter()
        .map(|&cid| {
            catalog.get_by_id(cid).is_some_and(|n| {
                n.z == 1 && (n.z_plus_n == 1 || n.z_plus_n == 2)
            })
        })
        .collect();
    let iso_he34: Vec<bool> = model
        .chem_id
        .iter()
        .map(|&cid| {
            catalog.get_by_id(cid).is_some_and(|n| {
                n.z == 2 && (n.z_plus_n == 3 || n.z_plus_n == 4)
            })
        })
        .collect();
    // `opacity_factor = s% extra_opacity_factor(k)` (`micro.f90:622`). Without
    // `use_other_opacity_factor` that array holds `opacity_factor`
    // (`:155`), read here directly; with it, the hook's values, which must
    // already be there.
    let use_other_opacity_factor = model.controls.use_other_opacity_factor;
    let base_kap_factor = model.controls.opacity_factor;
    if use_other_opacity_factor && model.aux.extra_opacity_factor.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "extra_opacity_factor holds {} values for nz = {nz}: \
             set_micro_vars has not filled it (star/private/micro.f90:152-156)",
            model.aux.extra_opacity_factor.len()
        )));
    }
    let use_simple_es = model.controls.use_simple_es_for_kap;
    // `micro.f90:589-595` reads `xa_start` and `zbar_start` whenever the control
    // is set, with no fallback to the current composition.
    let use_start_comp = model.controls.use_starting_composition_for_kap;
    if use_start_comp && model.xa_start.len() != nz * species {
        return Err(StarError::InvalidInput(format!(
            "use_starting_composition_for_kap = .true. but xa_start holds {} \
             values where nz * species = {}",
            model.xa_start.len(),
            nz * species
        )));
    }
    let opacity_max = model.controls.opacity_max;
    let opacity_min = model.controls.opacity_min;
    let min_off = model.controls.rsp.min_logt_for_opacity_factor_off;
    let min_on = model.controls.rsp.min_logt_for_opacity_factor_on;
    let max_on = model.controls.rsp.max_logt_for_opacity_factor_on;
    let max_off = model.controls.rsp.max_logt_for_opacity_factor_off;
    let kap_cfg = &model.kap_config;
    let chem_id = &model.chem_id;
    let op_mono = &model.controls.op_mono;
    // `(chem_isos% name, chem_isos% W)` per species for the OP mono mixture
    // (`star/private/kap_support.f90:415-434`), built only when OP mono can
    // be reached, so runs without it neither pay for it nor fail on it.
    let op_mono_species =
        if crate::micro::op_mono::op_mono_may_be_active(op_mono) {
            crate::micro::op_mono::species_names_and_weights(chem_id)?
        } else {
            Vec::new()
        };
    // `(chem_isos% Z, chem_isos% Z_plus_N)` per species for `'hu'`
    // (`kap/public/kap_lib.f90:641-663`).
    let op_mono_z_a = if crate::micro::op_mono::op_mono_may_be_active(op_mono) {
        crate::micro::op_mono::species_z_and_a(chem_id)?
    } else {
        Vec::new()
    };
    let model_ref: &StarModel = model;

    let kap_cell = |k: usize| -> Result<KapCell, StarError> {
        let (xa_k, zbar_k, xh_k, xhe_k, z_k) = if use_start_comp {
            let xs = &model.xa_start[k * species..(k + 1) * species];
            let comp = get_composition_info(catalog, chem_id, xs, true)
                .map_err(|e| {
                    StarError::MicrophysicsError(format!(
                        "get_kap starting composition error at zone {k}: {e}"
                    ))
                })?;
            let xh_s = f_min_mesa(f_max_mesa(comp.xh, 0.0), 1.0);
            let xhe_s = f_min_mesa(f_max_mesa(comp.xhe, 0.0), 1.0);
            let z_s = f_min_mesa(f_max_mesa(1.0 - (xh_s + xhe_s), 0.0), 1.0);
            // `zbar = s% zbar_start(k)` (`star/private/micro.f90:591`).
            let zbar_s =
                model.aux.zbar_start.get(k).copied().ok_or_else(|| {
                    StarError::InvalidInput(format!(
                    "use_starting_composition_for_kap: zbar_start holds {} \
                     values for nz = {nz}",
                    model.aux.zbar_start.len()
                ))
                })?;
            (xs, zbar_s, xh_s, xhe_s, z_s)
        } else {
            // `star/private/kap_support.f90:250` + `star/private/star_utils.f90:2029-2043`
            // (`get_XYZ` directly from `s% xa(:, k)`, `star_utils.o:b5bb..b638`).
            let xa_slice = &model.xa[k * species..(k + 1) * species];
            let mut xh_s = 0.0;
            let mut xhe_s = 0.0;
            for (j, &xj) in xa_slice.iter().enumerate() {
                if iso_h12[j] {
                    xh_s += xj;
                } else if iso_he34[j] {
                    xhe_s += xj;
                }
            }
            let xh_c = f_min_mesa(f_max_mesa(xh_s, 0.0), 1.0);
            let xhe_c = f_min_mesa(f_max_mesa(xhe_s, 0.0), 1.0);
            let z_c = f_min_mesa(f_max_mesa(1.0 - (xh_c + xhe_c), 0.0), 1.0);
            (xa_slice, model.zbar[k], xh_c, xhe_c, z_c)
        };

        let (mut xc, mut xn, mut xo, mut xne) = (0.0, 0.0, 0.0, 0.0);
        for (&z, &xj) in iso_z.iter().zip(xa_k.iter()) {
            match z {
                6 => xc += xj,
                7 => xn += xj,
                8 => xo += xj,
                10 => xne += xj,
                _ => {}
            }
        }
        // `star/private/kap_support.f90:251,276-288`: `eps = 1d-6`.
        const EPS: f64 = 1.0e-6;
        if !(-EPS..=1.0 + EPS).contains(&xc)
            || !(-EPS..=1.0 + EPS).contains(&xn)
            || !(-EPS..=1.0 + EPS).contains(&xo)
            || !(-EPS..=1.0 + EPS).contains(&xne)
            || xh_k < 0.0
            || xhe_k < 0.0
            || z_k < 0.0
        {
            return Err(StarError::MicrophysicsError(format!(
                concat!(
                    "get_kap: invalid mass fractions at zone {} ",
                    "(xh={}, xhe={}, z={}, xc={}, xn={}, xo={}, xne={})"
                ),
                k, xh_k, xhe_k, z_k, xc, xn, xo, xne
            )));
        }

        let log_rho = model.lnd[k] / LN10;
        let log_t = model.ln_t[k] / LN10;
        // `star/private/kap_support.f90:309-466`: after the
        // `use_simple_es_for_kap` return, the OP mono part of `get_kap` runs
        // before the standard opacity.
        let op_mono_kap = if use_simple_es {
            crate::micro::op_mono::OpMonoKap::Standard
        } else {
            crate::micro::op_mono::get_kap_op_mono_with_hook(
                op_mono,
                kap_cfg,
                &crate::micro::op_mono::OpMonoCell {
                    k: k + 1,
                    log_rho,
                    log_t,
                    zbar: zbar_k,
                    xa: xa_k,
                    species: &op_mono_species,
                    z_and_a: &op_mono_z_a,
                    factors: &op_mono_factors,
                    use_other_kap: model.controls.use_other_kap,
                },
                other_op_mono_hook.as_ref(),
            )?
        };
        // `s% kap_frac_op_mono(k)`: `0` on entry (`star/private/kap_support.f90:258`),
        // then `beta% val` after the `use_simple_es_for_kap` return (`:315`),
        // and `0` again on the `ierr` fallback (`:450`). Only the fallback
        // gives `Standard` with a positive fraction.
        let frac_op_mono = if use_simple_es {
            0.0
        } else {
            match op_mono_kap {
                crate::micro::op_mono::OpMonoKap::Blend { beta, .. } => {
                    beta.val
                }
                crate::micro::op_mono::OpMonoKap::OpMono { .. } => 1.0,
                crate::micro::op_mono::OpMonoKap::Standard => {
                    let beta = crate::micro::op_mono::op_mono_beta_for_cell(
                        op_mono,
                        k + 1,
                        log_t,
                    )?
                    .val;
                    if beta > 0.0 {
                        0.0
                    } else {
                        beta
                    }
                }
            }
        };
        let (kap_raw, dlnkap_dlnd, dlnkap_dlnt, kap_fracs) = if use_simple_es {
            // `star/private/kap_support.f90:302-307` returns before `kap_fracs` is set, so
            // `do_kap_for_cell` copies its unset local (`micro.f90:569,
            // 605-608`), which `-finit-real=snan` leaves `7FF4000000000000`
            // (`#1491`).
            (
                0.2 * (1.0 + xh_k),
                0.0,
                0.0,
                crate::micro::op_mono::kap_fracs_unset(),
            )
        } else if let crate::micro::op_mono::OpMonoKap::OpMono {
            kap,
            dlnkap_dlnd,
            dlnkap_dlnt,
        } = op_mono_kap
        {
            // `star/private/kap_support.f90:451-456`: `get_kap` returns
            // the OP mono opacity before the standard one and leaves
            // `kap_fracs` unset. They are read only for output, which
            // errors on the marker (#169, #907).
            (
                kap,
                dlnkap_dlnd,
                dlnkap_dlnt,
                crate::micro::op_mono::kap_fracs_unset(),
            )
        } else if let Some(hook) = &other_kap {
            let args = crate::micro::other_hooks::OtherKapGetArgs {
                model: model_ref,
                k: k + 1,
                kap_config: kap_cfg,
                chem_id,
                xa: xa_k,
                log10_rho: log_rho,
                log10_t: log_t,
                lnfree_e: model_ref.lnfree_e[k],
                d_lnfree_e_dlnrho: model_ref.eos_d_dlnd[k][I_LN_FREE_E],
                d_lnfree_e_dlnt: model_ref.eos_d_dlnt[k][I_LN_FREE_E],
                eta: model_ref.eta[k],
                d_eta_dlnrho: model_ref.eos_d_dlnd[k][I_ETA],
                d_eta_dlnt: model_ref.eos_d_dlnt[k][I_ETA],
            };
            let out = hook.0.other_kap_get(&args).map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "other_kap_get failed at zone {k}: {e}"
                ))
            })?;
            (out.kap, out.dlnkap_dlnrho, out.dlnkap_dlnt, out.kap_fracs)
        } else {
            // `kap_get` recomputes `X`, `Z` and `zbar` from `xa` with
            // `basic_composition_info` (`kap/public/kap_lib.f90:207-209`):
            // `X` sums every `Z = 1` species (`prot` included) without the
            // `get_XYZ` clamp (`chem/public/chem_lib.f90:204-219`).
            let kap_comp = get_composition_info(catalog, chem_id, xa_k, true)
                .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "kap_get composition error at zone {k}: {e}"
                ))
            })?;
            let out = get_kap_results_with_hooks(
                kap_cfg,
                kap_comp.zbar,
                kap_comp.xh,
                kap_comp.xz,
                xc,
                xn,
                xo,
                xne,
                log_rho,
                log_t,
                model.lnfree_e[k],
                model.eos_d_dlnd[k][I_LN_FREE_E],
                model.eos_d_dlnt[k][I_LN_FREE_E],
                model.eta[k],
                model.eos_d_dlnd[k][I_ETA],
                model.eos_d_dlnt[k][I_ETA],
                kap_hooks_ref.map(|g| g as &dyn KapHooks),
            )
            .map_err(|e| {
                StarError::MicrophysicsError(format!(
                    "get_kap_results failed at zone {k}: {e}"
                ))
            })?;
            (out.kap, out.dlnkap_dln_rho, out.dlnkap_dln_t, out.kap_fracs)
        };

        // `star/private/kap_support.f90:499-523`: blend with OP mono.
        let (kap_raw, dlnkap_dlnd, dlnkap_dlnt) =
            if let crate::micro::op_mono::OpMonoKap::Blend { beta, lnkap_op } =
                op_mono_kap
            {
                crate::micro::op_mono::blend_op_mono(
                    beta,
                    lnkap_op,
                    kap_raw,
                    dlnkap_dlnd,
                    dlnkap_dlnt,
                )
            } else {
                (kap_raw, dlnkap_dlnd, dlnkap_dlnt)
            };

        if is_bad(kap_raw) {
            if model_ref.controls.stop_for_bad_nums {
                return Err(crate::solver::support::fatal_bad_num_error(
                    "do_kap_for_cell",
                    format_args!("non-finite opacity ({kap_raw}) at zone {k}"),
                ));
            }
            return Err(StarError::MicrophysicsError(format!(
                "do_kap_for_cell: non-finite opacity ({kap_raw}) at zone {k}"
            )));
        }

        // `star/private/micro.f90:622-652`: piecewise-linear `log10_T` ramp
        // on `opacity_factor` (held constant in `d_opacity_dlnT`) followed
        // by `opacity_max` and `opacity_min` clamps.
        let mut opacity_factor = if use_other_opacity_factor {
            model_ref.aux.extra_opacity_factor[k]
        } else {
            base_kap_factor
        };
        if min_off > 0.0 {
            if log_t >= max_off || log_t <= min_off {
                opacity_factor = 1.0;
            } else if log_t > max_on {
                opacity_factor = 1.0
                    + (opacity_factor - 1.0) * (log_t - max_off)
                        / (max_on - max_off);
            } else if log_t < min_on {
                opacity_factor = 1.0
                    + (opacity_factor - 1.0) * (log_t - min_off)
                        / (min_on - min_off);
            }
        }

        let mut kap = kap_raw * opacity_factor;
        let mut dlnd = kap * dlnkap_dlnd;
        let mut dlnt = kap * dlnkap_dlnt;
        if opacity_max > 0.0 && kap > opacity_max {
            kap = opacity_max;
            dlnd = 0.0;
            dlnt = 0.0;
        }
        if opacity_min > 0.0 && kap < opacity_min {
            kap = opacity_min;
            dlnd = 0.0;
            dlnt = 0.0;
        }
        if is_bad(kap) {
            if model_ref.controls.stop_for_bad_nums {
                return Err(crate::solver::support::fatal_bad_num_error(
                    "do_kap_for_cell",
                    format_args!(
                        "non-finite scaled opacity ({kap}) at zone {k}"
                    ),
                ));
            }
            return Err(StarError::MicrophysicsError(format!(
                "do_kap_for_cell: non-finite scaled opacity ({kap}) at zone {k}"
            )));
        }
        Ok((kap, dlnd, dlnt, kap_fracs, frac_op_mono))
    };
    // A hook that must not be called concurrently (`parallel_safe`) is
    // evaluated cell by cell on this thread; cells are independent, so the
    // results are the same.
    let serial = other_kap.as_ref().is_some_and(|h| !h.0.parallel_safe());
    let kap_results: Result<Vec<KapCell>, StarError> = if serial {
        (k_lo..=k_end).map(kap_cell).collect()
    } else {
        (k_lo..=k_end).into_par_iter().map(kap_cell).collect()
    };

    for (offset, (kap, dlnd, dlnt, fracs, frac_op_mono)) in
        kap_results?.into_iter().enumerate()
    {
        let k = k_lo + offset;
        model.opacity[k] = kap;
        model.d_opacity_dlnd[k] = dlnd;
        model.d_opacity_dlnt[k] = dlnt;
        model.aux.kap_frac[k] = fracs;
        model.aux.kap_frac_op_mono[k] = frac_op_mono;
        // `star/private/kap_support.f90:406-409, 501-504`: the star copies
        // `kap_test_partials_val` and `kap_test_partials_dval_dx`, which no
        // kap routine assigns (`kap/private/op_eval.f90:31`,
        // `kap/private/op_ev.f90:26` only import them); they are static
        // module storage (`kap/public/kap_def.f90:497`, `.bss`), so zero
        // (#1713).
        if model.controls.solver_test_kap_partials
            && crate::solver::test_partials::is_test_partials_cell(model, k)
        {
            model.aux.solver_test_partials_val = 0.0;
            model.aux.solver_test_partials_dval_dx = 0.0;
        }
    }
    Ok(())
}

/// Integrates optical depth $\tau_k$ inward from $\tau_0 = \tau_{\mathrm{factor}} \tau_{\mathrm{base}}$
/// (`get_tau` in `star/private/star_utils.f90:871-902`), stopping early if
/// `get_dtau1` or any cell `dtau` is non-finite.
///
/// # Errors
/// Returns non-retriable [`StarError::InvalidInput`] on a non-finite `dtau`
/// when `report_ierr` is active (`star_utils.f90:866, 895`), else retriable
/// [`StarError::MicrophysicsError`].
pub fn get_tau(model: &mut StarModel) -> Result<(), StarError> {
    get_tau_checked_inner(model).map(|_| ())
}

#[cfg(test)]
#[path = "../unit_tests/inline/micro_micro_local_rate_tables_tests.rs"]
mod local_rate_tables_tests;
