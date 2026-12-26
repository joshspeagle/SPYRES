// SPDX-License-Identifier: GPL-3.0-or-later
//! A derived image of what one network needs, so that set-up skips the
//! frozen rates catalogue (#2228).
//!
//! `NetGeneralInfo::from_name` and `ParsedNetDef` build the frozen
//! `RatesCatalog` first, parsing the whole `REACLIB` text and the weak
//! tables (about 0.7 s and 36 MB, whatever the network), and every weak
//! rate evaluation reads the catalogue again. The image keeps, for one
//! network:
//!
//! - every field of its frozen [`NetGeneralInfo`] (the rate splines
//!   included);
//! - for each weak reaction, the frozen low-`T` rate and its weak table;
//! - the catalogue's reaction ids by name (`reactions.list`).
//!
//! It is built once from the frozen objects and written to
//! `<cache>/next_net/<net>.<mode>.v<N>.img` through a temporary file and a
//! rename. Its header records the builder version, the numerics mode, a
//! hash of the data compiled into the frozen crates (the bundled network
//! files and the nuclide table), the length, device, inode and change
//! time of every file under `rates_data` and their joint SHA-256, and the
//! payload's SHA-256, which is checked on every load. On load the sources
//! are checked by metadata, or by hashing `rates_data` when the metadata
//! differ or full hashing is forced; any mismatch rebuilds. Networks the
//! image does not cover (`approx21`, special or user weak rates, Suzuki
//! rates), runs with local network files or rate lists in the working
//! directory ([`work_dir_override`]), and any failure take the frozen path.
//!
//! Borrowed from the frozen engine (labelled): the weak-rate evaluation
//! [`weak_rates`] transcribes `get_weaklib_rates` (pass 1, no special
//! rates) and `eval_weak_blended_no_special_ierr`, and [`low_t_rate`]
//! transcribes `weak_low_t_rate` (`spyres-net` `weak_eval.rs`, upstream
//! `rates/private/eval_weak.f90:50-310`, `rates_initialize.f90:403-459`);
//! the table evaluation itself is the frozen
//! `try_eval_weak_reaction_with_table_ierr`.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use spyres_chem::NuclideCatalog;
use spyres_net::{
    NetGeneralInfo, NetWorkState, ReaclibKind, ReactionKind, ScreenPairParams,
};
use spyres_rates::{
    eval_reaclib_terms, try_eval_weak_reaction_with_table_ierr, weaklib_blend,
    RatesCatalog, ReactionInfo, WeakRateEval, WeakTable,
    DEFAULT_REACLIB_MIN_T9,
};

const MAGIC: &[u8; 8] = b"SPNXNET1";
/// Bumped whenever the image layout or its contents change.
const BUILDER_VERSION: u32 = 2;

/// The frozen weak-rate evaluation's zero result.
const ZERO_WEAK: WeakRateEval = WeakRateEval {
    lambda: 0.0,
    dlambda_dln_t: 0.0,
    dlambda_dln_rho: 0.0,
    q: 0.0,
    dq_dln_t: 0.0,
    dq_dln_rho: 0.0,
    qneu: 0.0,
    dqneu_dln_t: 0.0,
    dqneu_dln_rho: 0.0,
};

/// One weak reaction of the network, in `weak_reaction_num` order.
#[derive(Debug, Clone)]
pub struct WeakEntry {
    /// Reactant and product names (from `weak_isos`), empty when either id
    /// is zero.
    pub names: Option<(String, String)>,
    /// The frozen `weak_low_t_rate` of the reaction.
    pub low_t_rate: f64,
    /// Its weak table when it has one (`weaklib_ids > 0`); `Err` holds the
    /// frozen lookup error, returned on evaluation as the frozen path would.
    pub table: Result<Arc<WeakTable>, String>,
    /// Charge of the reactant (selects the high-`Z` blend window).
    pub lhs_z: usize,
}

/// What one network needs after start-up.
#[derive(Debug)]
pub struct NetImage {
    /// The frozen network definition.
    pub g: Arc<NetGeneralInfo>,
    /// The weak reactions.
    pub weak: Vec<WeakEntry>,
    /// The catalogue's reaction ids by name (`reactions.list`).
    pub catalog_ids: HashMap<String, usize>,
    /// How the image's sources were checked when it was loaded.
    pub check: String,
}

/// Where images live and how their sources are checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreOptions {
    /// Directory of the images; `None` turns the store off.
    pub dir: Option<PathBuf>,
    /// The `rates_data` directory.
    pub rates_dir: PathBuf,
    /// Hash `rates_data` on every load instead of trusting its metadata.
    pub full_hash: bool,
    /// The run's working directory, where the frozen path looks for local
    /// network files and rate lists first ([`work_dir_override`]).
    pub work_dir: PathBuf,
}

impl StoreOptions {
    /// `<cache>/next_net` and `<data>/rates_data`.
    /// `SPYRES_NEXT_NET_STORE=off` turns the store off, any other value
    /// names its directory; `SPYRES_NEXT_NET_VERIFY=full` forces hashing.
    #[must_use]
    pub fn from_env() -> Self {
        let var = std::env::var("SPYRES_NEXT_NET_STORE").unwrap_or_default();
        let dir = if var.eq_ignore_ascii_case("off") {
            None
        } else if var.is_empty() {
            spyres_utils::resolve_spyres_cache_dir().map(|d| d.join("next_net"))
        } else {
            Some(PathBuf::from(var))
        };
        Self {
            dir,
            rates_dir: spyres_utils::resolve_spyres_data_dir()
                .join("rates_data"),
            full_hash: std::env::var("SPYRES_NEXT_NET_VERIFY")
                .is_ok_and(|v| v.eq_ignore_ascii_case("full")),
            work_dir: PathBuf::from("."),
        }
    }
}

// ---------------------------------------------------------------------
// Process-wide images and the run record.

static IMAGES: Mutex<Vec<(String, Arc<NetImage>)>> = Mutex::new(Vec::new());
static BY_IDENTITY: RwLock<Vec<(u64, Arc<NetImage>)>> = RwLock::new(Vec::new());
static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn log(line: String) {
    let mut l = LOG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !l.contains(&line) {
        l.push(line);
    }
}

/// One line per network image loaded or refused in this process, for the
/// run record: how its sources were checked, or why the frozen path was
/// taken.
#[must_use]
pub fn source_log() -> Vec<String> {
    LOG.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// The image of `net_name` with the options of [`StoreOptions::from_env`],
/// loaded or built once per process; `None` sends the caller to the frozen
/// path (the reason is in [`source_log`]).
#[must_use]
pub fn image(net_name: &str) -> Option<Arc<NetImage>> {
    image_with(net_name, &StoreOptions::from_env())
}

/// As [`image`] with explicit options (not cached across options).
#[must_use]
pub fn image_with(
    net_name: &str,
    opts: &StoreOptions,
) -> Option<Arc<NetImage>> {
    let Some(dir) = opts.dir.as_ref() else {
        log(format!("{net_name}: frozen path (store off)"));
        return None;
    };
    if let Some(why) = work_dir_override(&opts.work_dir, net_name) {
        log(format!("{net_name}: frozen path ({why})"));
        return None;
    }
    let mut images = IMAGES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let key = format!("{}|{net_name}", dir.display());
    if let Some((_, im)) = images.iter().find(|(k, _)| *k == key) {
        return Some(Arc::clone(im));
    }
    match load_or_build(dir, &opts.rates_dir, net_name, opts.full_hash) {
        Ok(im) => {
            log(format!(
                "{net_name}: image, sources checked by {}",
                im.check
            ));
            let im = Arc::new(im);
            images.push((key, Arc::clone(&im)));
            BY_IDENTITY
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push((im.g.identity_id, Arc::clone(&im)));
            Some(im)
        }
        Err(e) => {
            log(format!("{net_name}: frozen path ({e})"));
            None
        }
    }
}

/// Files in the working directory that the frozen set-up would read in
/// place of the bundled ones, found by watching the files it opens
/// (#2228): a network file or an include of it as `<file>` or
/// `nets/<file>` (`spyres-net` `parser.rs:134-156`, upstream
/// `net_initialize.f90:286-302`), and `reactions.list` and
/// `skip_warnings.list` (`spyres-rates` `rates_state/mod.rs:483-490`,
/// upstream `rates_def.f90:916-973`). Any of them, or a network that is not
/// bundled or is given as a path, sends the run to the frozen path. Every
/// bundled name is checked, not only the includes of `net_name`.
#[must_use]
pub fn work_dir_override(work_dir: &Path, net_name: &str) -> Option<String> {
    let nets = spyres_net::builtin_net_files();
    let name = net_name.trim();
    if name.contains('/') || !nets.contains_key(name) {
        return Some(format!("'{name}' is not a bundled network name"));
    }
    for f in ["reactions.list", "skip_warnings.list"] {
        if work_dir.join(f).is_file() {
            return Some(format!("local {f} in the working directory"));
        }
    }
    // The bundle also holds the folder's README.rst, which no network reads.
    for n in nets.keys().filter(|n| {
        !std::path::Path::new(n)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("rst"))
    }) {
        for p in [work_dir.join(n), work_dir.join("nets").join(n)] {
            if p.is_file() {
                return Some(format!("local network file {}", p.display()));
            }
        }
    }
    None
}

/// The image whose network is `g` (the same `Arc`), if one was loaded.
#[must_use]
pub fn image_of(g: &NetGeneralInfo) -> Option<Arc<NetImage>> {
    BY_IDENTITY
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(id, im)| {
            *id == g.identity_id && std::ptr::eq(Arc::as_ptr(&im.g), g)
        })
        .map(|(_, im)| Arc::clone(im))
}

/// The catalogue's id of reaction `name` (`RatesCatalog::reaction_id_by_name`),
/// from a loaded image when there is one, else from the frozen catalogue.
#[must_use]
pub fn catalog_reaction_id(g: &NetGeneralInfo, name: &str) -> Option<usize> {
    match image_of(g) {
        Some(im) => im.catalog_ids.get(name.trim()).copied(),
        None => RatesCatalog::builtin().reaction_id_by_name(name),
    }
}

// ---------------------------------------------------------------------
// Weak rates.

/// `get_weaklib_rates` for `g`: from `im` when given, else the frozen
/// evaluation, with the degeneracy `eta = [eta, d/d ln rho, d/d ln T]`
/// (read only by special weak rates, which an image never has). `im` is [`image_of`]`(g)`, resolved once by the caller when
/// it compiles the network, so the hot path takes no lock.
///
/// # Errors
///
/// As the frozen `get_weaklib_rates`.
#[allow(clippy::too_many_arguments)]
pub fn weaklib_rates(
    im: Option<&NetImage>,
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    ye: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    eta: [f64; 3],
) -> Result<(), String> {
    match im {
        Some(im) => {
            debug_assert!(std::ptr::eq(Arc::as_ptr(&im.g), g));
            weak_rates(im, w, temp, rho, ye)
        }
        None => spyres_net::weak_eval::get_weaklib_rates(
            g, w, temp, log_t, rho, log_rho, ye, abar, zbar, z2bar, eta[0],
            eta[2], eta[1], 1.0, false,
        )
        .map_err(|e| e.to_string()),
    }
}

/// Pass 1 of `get_weaklib_rates` from the image, with no special weak
/// rates and no Suzuki tables (the image exists only for such networks).
///
/// # Errors
///
/// The frozen errors: an unknown nuclide, a weak pair without a table, a
/// failed table evaluation, or weaklib's final-channel error.
pub fn weak_rates(
    im: &NetImage,
    w: &mut NetWorkState,
    temp: f64,
    rho: f64,
    ye: f64,
) -> Result<(), String> {
    let g = &im.g;
    let t9 = temp * 1.0e-9;
    let ye_rho = ye * rho;
    let mut last_wk_ierr_rxn: Option<usize> = None;
    for (k, e) in im.weak.iter().enumerate() {
        let rxn_idx = g.weak_reaction_num[k] - 1;
        let has_weaklib = g.weaklib_ids[k] > 0;
        let (ev, wk_ierr) = weak_blended(
            e,
            &g.reactions[rxn_idx].name,
            has_weaklib,
            t9,
            ye_rho,
        )?;
        if has_weaklib {
            last_wk_ierr_rxn = if wk_ierr { Some(rxn_idx) } else { None };
        }
        w.wk_lambda[k] = ev.lambda;
        w.wk_dlambda_dln_t[k] = ev.dlambda_dln_t;
        w.wk_dlambda_dln_rho[k] = ev.dlambda_dln_rho;
        w.wk_q[k] = ev.q;
        w.wk_qneu[k] = ev.qneu;
        w.wk_dqneu_dln_t[k] = ev.dqneu_dln_t;
        w.wk_dqneu_dln_rho[k] = ev.dqneu_dln_rho;
    }
    if let Some(bad) = last_wk_ierr_rxn {
        return Err(format!(
            "weak reaction '{}' final-channel weaklib ierr!=0 \
             (eval_weak.f90:237)",
            g.reactions[bad].name
        ));
    }
    Ok(())
}

/// `eval_weak_blended_no_special_ierr` with the image's table and low-`T`
/// rate.
fn weak_blended(
    e: &WeakEntry,
    rxn_name: &str,
    has_weaklib: bool,
    t9: f64,
    ye_rho: f64,
) -> Result<(WeakRateEval, bool), String> {
    let Some((lhs, rhs)) = &e.names else {
        return Ok((ZERO_WEAK, false));
    };
    let (mut ev, wk_ierr) = if has_weaklib {
        let table = e.table.as_ref().map_err(|m| {
            format!("weak reaction '{rxn_name}' ({lhs} -> {rhs}): {m}")
        })?;
        try_eval_weak_reaction_with_table_ierr(
            table, lhs, rhs, t9, ye_rho, false,
        )
        .map_err(|m| {
            format!("weak reaction '{rxn_name}' ({lhs} -> {rhs}): {m}")
        })?
    } else {
        (ZERO_WEAK, false)
    };
    let low_t_rate = e.low_t_rate;
    if low_t_rate > 0.0 {
        if has_weaklib {
            let blend = weaklib_blend();
            let (t_off, t_on) = if e.lhs_z >= blend.weaklib_blend_hi_z {
                (
                    blend.t9_weaklib_full_off_hi_z,
                    blend.t9_weaklib_full_on_hi_z,
                )
            } else {
                (blend.t9_weaklib_full_off, blend.t9_weaklib_full_on)
            };
            let (alfa, d_alfa_dln_t) = if t9 >= t_on {
                (1.0, 0.0)
            } else if t9 > t_off {
                ((t9 - t_off) / (t_on - t_off), t9 / (t_on - t_off))
            } else {
                (0.0, 0.0)
            };
            let beta = 1.0 - alfa;
            let raw_lam = ev.lambda;
            ev.lambda = alfa * raw_lam + beta * low_t_rate;
            ev.dlambda_dln_t = alfa * ev.dlambda_dln_t
                + d_alfa_dln_t * (ev.lambda - low_t_rate);
            ev.dlambda_dln_rho *= alfa;
        } else {
            ev.lambda = low_t_rate;
            ev.dlambda_dln_t = 0.0;
            ev.dlambda_dln_rho = 0.0;
        }
    }
    Ok((ev, wk_ierr))
}

/// `weak_low_t_rate` (frozen `weak_eval.rs`), evaluated once at build time.
fn low_t_rate(
    cat: &RatesCatalog,
    rxn_name: &str,
    lhs_id: u16,
    rhs_id: u16,
    has_weaklib: bool,
) -> f64 {
    let is_predefined = cat.reaction_id_by_name(rxn_name).is_some();
    if !is_predefined {
        if let Ok((is_rev, terms)) = cat.reaclib_terms(rxn_name) {
            if !terms.is_empty() {
                let slice = if has_weaklib {
                    &terms[terms.len() - 1..]
                } else {
                    terms
                };
                let t = &slice[0];
                let placeholder = t.chapter == 1
                    && t.rflag == b'w'
                    && t.coeffs == [-99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                if has_weaklib && placeholder {
                    return -1.0;
                }
                let (fw, _, rv, _) = eval_reaclib_terms(
                    slice,
                    0.01,
                    DEFAULT_REACLIB_MIN_T9,
                    false,
                );
                return if is_rev { rv } else { fw };
            }
        }
        if has_weaklib {
            return -1.0;
        }
    }
    if let Some((half_life, _)) = cat.weak_info_by_ids(lhs_id, rhs_id) {
        if half_life > 0.0 {
            return spyres_const::LN2 / half_life;
        }
    }
    -1.0e-99
}

// ---------------------------------------------------------------------
// Building.

/// Builds the image of `net_name` from the frozen objects.
///
/// # Errors
///
/// When the frozen network cannot be built, or it uses what the image does
/// not cover (`approx21`, special or user weak rates, Suzuki rates).
pub fn build_image(net_name: &str) -> Result<NetImage, String> {
    let g = NetGeneralInfo::from_name(net_name).map_err(|e| e.to_string())?;
    if g.doing_approx21 {
        return Err("approx21 network".into());
    }
    if g.special_weak_rates.is_some() || !g.user_weak_tables.is_empty() {
        return Err("special or user weak rates".into());
    }
    if g.use_suzuki_weak_rates {
        return Err("Suzuki weak rates".into());
    }
    if g.approx21_positions
        .read()
        .map_err(|e| e.to_string())?
        .is_some()
    {
        return Err("approx21 positions set".into());
    }
    let cat = RatesCatalog::builtin();
    let nuclides = NuclideCatalog::builtin_ref();
    let mut weak = Vec::with_capacity(g.num_wk_reactions);
    for k in 0..g.num_wk_reactions {
        let rxn = &g.reactions[g.weak_reaction_num[k] - 1];
        let has_weaklib = g.weaklib_ids[k] > 0;
        let [l, r] = rxn.weak_isos;
        let (names, lhs_z) = if l == 0 || r == 0 {
            (None, 0)
        } else {
            let get = |cid: u16| {
                nuclides.get_by_id(usize::from(cid)).ok_or_else(|| {
                    format!(
                        "weak reaction '{}': unknown nuclide id {cid}",
                        rxn.name
                    )
                })
            };
            let (el, er) = (get(l)?, get(r)?);
            (Some((el.name.clone(), er.name.clone())), el.z)
        };
        let table = match (&names, has_weaklib) {
            (Some((a, b)), true) => cat
                .weak_by_pair(a, b)
                .map(|t| Arc::new(t.clone()))
                .map_err(|e| e.to_string()),
            _ => Err("no weak table".into()),
        };
        weak.push(WeakEntry {
            names,
            low_t_rate: low_t_rate(cat, &rxn.name, l, r, has_weaklib),
            table,
            lhs_z,
        });
    }
    let catalog_ids = cat
        .reactions
        .iter()
        .map(|r| (r.name.clone(), r.id))
        .collect();
    Ok(NetImage {
        g: Arc::new(g),
        weak,
        catalog_ids,
        check: String::new(),
    })
}

// ---------------------------------------------------------------------
// Sources.

#[derive(Debug, Clone, PartialEq, Eq)]
struct Stamp {
    path: String,
    len: u64,
    dev: u64,
    ino: u64,
    ctime: i64,
    ctime_ns: i64,
}

/// Every file under `dir`, sorted by path, with its metadata.
fn stamps(dir: &Path) -> io::Result<Vec<Stamp>> {
    let mut out = Vec::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in fs::read_dir(&d)? {
            let e = e?;
            let p = e.path();
            let m = fs::metadata(&p)?;
            if m.is_dir() {
                todo.push(p);
            } else {
                out.push(Stamp {
                    path: p
                        .strip_prefix(dir)
                        .unwrap_or(&p)
                        .display()
                        .to_string(),
                    len: m.len(),
                    dev: m.dev(),
                    ino: m.ino(),
                    ctime: m.ctime(),
                    ctime_ns: m.ctime_nsec(),
                });
            }
        }
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(out)
}

/// SHA-256 of every file under `dir` in path order (with the paths).
fn sources_sha(dir: &Path, st: &[Stamp]) -> io::Result<[u8; 32]> {
    let mut all = Vec::new();
    for s in st {
        all.extend_from_slice(s.path.as_bytes());
        all.push(0);
        all.extend_from_slice(&fs::read(dir.join(&s.path))?);
    }
    Ok(sha(&all))
}

/// SHA-256 of the bundled network files (names and texts).
/// The frozen nuclide table compiled into `spyres-chem`
/// (`NuclideCatalog::builtin_ref`): masses, charges, binding energies and
/// partition functions enter the image (`mion`, `z158`, screening
/// parameters, `Q` values), and it is not a file the run opens.
const NUCLIDES_BIN: &[u8] =
    include_bytes!("../../spyres-chem/data/nuclides_full.bin");

/// Hash of the data compiled into the frozen crates that the image depends
/// on: every bundled network file and the nuclide table. Computed once per
/// process.
fn nets_sha() -> [u8; 32] {
    static H: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    *H.get_or_init(embedded_sha)
}

fn embedded_sha() -> [u8; 32] {
    let mut all = NUCLIDES_BIN.to_vec();
    all.push(0);
    let mut files: Vec<_> = spyres_net::builtin_net_files().iter().collect();
    files.sort_by(|a, b| a.0.cmp(b.0));
    for (name, text) in files {
        all.extend_from_slice(name.as_bytes());
        all.push(0);
        all.extend_from_slice(text.as_bytes());
        all.push(0);
    }
    sha(&all)
}

fn sha(data: &[u8]) -> [u8; 32] {
    let hex = spyres_utils::sha256::compute_sha256_bytes(data);
    let mut o = [0u8; 32];
    for (i, b) in o.iter_mut().enumerate() {
        *b = u8::from_str_radix(hex.get(2 * i..2 * i + 2).unwrap_or("00"), 16)
            .unwrap_or(0);
    }
    o
}

fn mode_code() -> u32 {
    match spyres_math::numerics_mode() {
        spyres_math::NumericsMode::Strict => 0,
        spyres_math::NumericsMode::Fast => 1,
    }
}

// ---------------------------------------------------------------------
// File.

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// The image file name of `net_name` in the current numerics mode.
#[must_use]
pub fn file_name(net_name: &str) -> String {
    let mode = if mode_code() == 0 { "strict" } else { "fast" };
    format!("{}.{mode}.v{BUILDER_VERSION}.img", net_name.trim())
}

struct Header {
    builder: u32,
    mode: u32,
    nets: [u8; 32],
    stamps: Vec<Stamp>,
    sources: [u8; 32],
    payload_sha: [u8; 32],
    payload_len: u64,
}

/// Loads the image of `net_name` from `dir`, building it when it is
/// missing, unreadable, stale or built from different sources.
///
/// # Errors
///
/// When neither the file nor a build can serve the network.
pub fn load_or_build(
    dir: &Path,
    rates_dir: &Path,
    net_name: &str,
    full_hash: bool,
) -> Result<NetImage, String> {
    let path = dir.join(file_name(net_name));
    let now = stamps(rates_dir)
        .map_err(|e| format!("{}: {e}", rates_dir.display()))?;
    let why = match read_header(&path) {
        Ok((h, mut f)) => {
            let fresh = if h.builder != BUILDER_VERSION {
                Err("builder version changed")
            } else if h.mode != mode_code() {
                Err("numerics mode differs")
            } else if h.nets != nets_sha() {
                Err("embedded network or nuclide data changed")
            } else if !full_hash && h.stamps == now {
                Ok("metadata")
            } else if sources_sha(rates_dir, &now).map_err(|e| e.to_string())?
                == h.sources
            {
                Ok("full hash")
            } else {
                Err("sources changed")
            };
            match fresh {
                Ok(check) => {
                    match read_payload(&path, &mut f, &h) {
                        Ok(mut im) => {
                            check.clone_into(&mut im.check);
                            return Ok(im);
                        }
                        Err(e) => {
                            log(format!("{net_name}: image unreadable ({e}); rebuilding"));
                            "unreadable payload"
                        }
                    }
                }
                Err(why) => why,
            }
        }
        Err(e) if e.starts_with("open:") => "missing",
        Err(_) => "unreadable or corrupt header",
    };
    let mut im = build_image(net_name)?;
    let payload = encode_image(&im);
    let h = Header {
        builder: BUILDER_VERSION,
        mode: mode_code(),
        nets: nets_sha(),
        sources: sources_sha(rates_dir, &now).map_err(|e| e.to_string())?,
        stamps: now,
        payload_sha: sha(&payload),
        payload_len: payload.len() as u64,
    };
    write_atomic(&path, &encode_header(&h), &payload)
        .map_err(|e| format!("{}: writing the image: {e}", path.display()))?;
    im.check = format!("built ({why})");
    Ok(im)
}

fn write_atomic(path: &Path, header: &[u8], payload: &[u8]) -> io::Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(dir)?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp =
        path.with_extension(format!("img.tmp.{}.{seq}", std::process::id()));
    let res = (|| {
        let mut f =
            OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(header)?;
        f.write_all(payload)?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

fn encode_header(h: &Header) -> Vec<u8> {
    let mut w = Enc::default();
    w.raw(MAGIC);
    w.u32(h.builder);
    w.u32(h.mode);
    w.raw(&h.nets);
    w.usize(h.stamps.len());
    for s in &h.stamps {
        w.str(&s.path);
        w.u64(s.len);
        w.u64(s.dev);
        w.u64(s.ino);
        w.i64(s.ctime);
        w.i64(s.ctime_ns);
    }
    w.raw(&h.sources);
    w.raw(&h.payload_sha);
    w.u64(h.payload_len);
    let body = w.b;
    let mut out = Vec::with_capacity(body.len() + 40);
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(&body);
    out.extend_from_slice(&sha(&body));
    out
}

fn read_header(path: &Path) -> Result<(Header, File), String> {
    let mut f = File::open(path).map_err(|e| format!("open: {e}"))?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb).map_err(|e| e.to_string())?;
    let n =
        usize::try_from(u64::from_le_bytes(lb)).map_err(|e| e.to_string())?;
    if n > 1 << 24 {
        return Err("header too long".into());
    }
    let mut body = vec![0u8; n + 32];
    f.read_exact(&mut body).map_err(|e| e.to_string())?;
    if sha(&body[..n]) != body[n..] {
        return Err("header hash does not match".into());
    }
    let mut r = Dec {
        b: &body[..n],
        at: 0,
    };
    if r.raw::<8>()? != *MAGIC {
        return Err("bad magic".into());
    }
    let builder = r.u32()?;
    let mode = r.u32()?;
    let nets = r.raw::<32>()?;
    let ns = r.usize()?;
    let mut st = Vec::with_capacity(ns.min(1 << 16));
    for _ in 0..ns {
        st.push(Stamp {
            path: r.str()?,
            len: r.u64()?,
            dev: r.u64()?,
            ino: r.u64()?,
            ctime: r.i64()?,
            ctime_ns: r.i64()?,
        });
    }
    let sources = r.raw::<32>()?;
    let payload_sha = r.raw::<32>()?;
    let payload_len = r.u64()?;
    Ok((
        Header {
            builder,
            mode,
            nets,
            stamps: st,
            sources,
            payload_sha,
            payload_len,
        },
        f,
    ))
}

fn read_payload(
    path: &Path,
    f: &mut File,
    h: &Header,
) -> Result<NetImage, String> {
    let n = usize::try_from(h.payload_len).map_err(|e| e.to_string())?;
    let mut p = vec![0u8; n];
    f.read_exact(&mut p)
        .map_err(|e| format!("{}: reading the payload: {e}", path.display()))?;
    if sha(&p) != h.payload_sha {
        return Err(format!("{}: payload hash does not match", path.display()));
    }
    decode_image(&p).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------------
// Encoding.

#[derive(Default)]
struct Enc {
    b: Vec<u8>,
}

impl Enc {
    fn raw(&mut self, v: &[u8]) {
        self.b.extend_from_slice(v);
    }
    fn u8(&mut self, v: u8) {
        self.b.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.raw(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.raw(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.raw(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.raw(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.raw(&v.to_le_bytes());
    }
    fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }
    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn str(&mut self, v: &str) {
        self.usize(v.len());
        self.raw(v.as_bytes());
    }
    fn usizes(&mut self, v: &[usize]) {
        self.usize(v.len());
        for &x in v {
            self.usize(x);
        }
    }
    fn i32s(&mut self, v: &[i32]) {
        self.usize(v.len());
        for &x in v {
            self.i32(x);
        }
    }
    fn f64s(&mut self, v: &[f64]) {
        self.usize(v.len());
        for &x in v {
            self.f64(x);
        }
    }
}

struct Dec<'a> {
    b: &'a [u8],
    at: usize,
}

type DecResult<T> = Result<T, String>;

impl Dec<'_> {
    fn raw<const N: usize>(&mut self) -> DecResult<[u8; N]> {
        let s = self
            .b
            .get(self.at..self.at + N)
            .ok_or_else(|| "truncated".to_owned())?;
        self.at += N;
        let mut o = [0u8; N];
        o.copy_from_slice(s);
        Ok(o)
    }
    fn u8(&mut self) -> DecResult<u8> {
        Ok(self.raw::<1>()?[0])
    }
    fn u16(&mut self) -> DecResult<u16> {
        Ok(u16::from_le_bytes(self.raw()?))
    }
    fn u32(&mut self) -> DecResult<u32> {
        Ok(u32::from_le_bytes(self.raw()?))
    }
    fn i32(&mut self) -> DecResult<i32> {
        Ok(i32::from_le_bytes(self.raw()?))
    }
    fn i8(&mut self) -> DecResult<i8> {
        Ok(i8::from_le_bytes(self.raw()?))
    }
    fn u64(&mut self) -> DecResult<u64> {
        Ok(u64::from_le_bytes(self.raw()?))
    }
    fn i64(&mut self) -> DecResult<i64> {
        Ok(i64::from_le_bytes(self.raw()?))
    }
    fn usize(&mut self) -> DecResult<usize> {
        usize::try_from(self.u64()?).map_err(|e| e.to_string())
    }
    /// A length, bounded by the bytes left.
    fn len(&mut self, unit: usize) -> DecResult<usize> {
        let n = self.usize()?;
        if n.saturating_mul(unit) > self.b.len() - self.at {
            return Err("length beyond the payload".into());
        }
        Ok(n)
    }
    fn f64(&mut self) -> DecResult<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn bool(&mut self) -> DecResult<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(format!("bad bool {v}")),
        }
    }
    fn str(&mut self) -> DecResult<String> {
        let n = self.len(1)?;
        let s = self.b[self.at..self.at + n].to_vec();
        self.at += n;
        String::from_utf8(s).map_err(|e| e.to_string())
    }
    fn usizes(&mut self) -> DecResult<Vec<usize>> {
        let n = self.len(8)?;
        (0..n).map(|_| self.usize()).collect()
    }
    fn i32s(&mut self) -> DecResult<Vec<i32>> {
        let n = self.len(4)?;
        (0..n).map(|_| self.i32()).collect()
    }
    fn f64s(&mut self) -> DecResult<Vec<f64>> {
        let n = self.len(8)?;
        (0..n).map(|_| self.f64()).collect()
    }
    fn arr3_u8(&mut self) -> DecResult<[u8; 3]> {
        self.raw()
    }
    fn arr3_u16(&mut self) -> DecResult<[u16; 3]> {
        Ok([self.u16()?, self.u16()?, self.u16()?])
    }
}

fn enc_reaction(w: &mut Enc, r: &ReactionInfo) {
    // Destructured without `..`: a new frozen field breaks this build.
    let ReactionInfo {
        id,
        name,
        op_code,
        is_reverse,
        target_handle,
        num_in,
        in_num,
        in_iso,
        num_out,
        out_num,
        out_iso,
        ye_exp,
        rho_exp,
        category,
        screening_isos,
        weak_isos,
        std_q,
        std_qneu,
        weak_lowt_rate,
        info,
    } = r;
    w.usize(*id);
    w.str(name);
    w.u8(*op_code);
    w.bool(*is_reverse);
    w.str(target_handle);
    w.usize(*num_in);
    w.raw(in_num);
    for &v in in_iso {
        w.u16(v);
    }
    w.usize(*num_out);
    w.raw(out_num);
    for &v in out_iso {
        w.u16(v);
    }
    w.raw(&ye_exp.to_le_bytes());
    w.raw(&rho_exp.to_le_bytes());
    w.u8(*category);
    for &v in screening_isos {
        w.u16(v);
    }
    for &v in weak_isos {
        w.u16(v);
    }
    w.f64(*std_q);
    w.f64(*std_qneu);
    w.f64(*weak_lowt_rate);
    w.str(info);
}

fn dec_reaction(r: &mut Dec<'_>) -> DecResult<ReactionInfo> {
    Ok(ReactionInfo {
        id: r.usize()?,
        name: r.str()?,
        op_code: r.u8()?,
        is_reverse: r.bool()?,
        target_handle: r.str()?,
        num_in: r.usize()?,
        in_num: r.arr3_u8()?,
        in_iso: r.arr3_u16()?,
        num_out: r.usize()?,
        out_num: r.arr3_u8()?,
        out_iso: r.arr3_u16()?,
        ye_exp: r.i8()?,
        rho_exp: r.i8()?,
        category: r.u8()?,
        screening_isos: r.arr3_u16()?,
        weak_isos: [r.u16()?, r.u16()?],
        std_q: r.f64()?,
        std_qneu: r.f64()?,
        weak_lowt_rate: r.f64()?,
        info: r.str()?,
    })
}

fn reaclib_kind(v: u8) -> DecResult<ReaclibKind> {
    Ok(match v {
        0 => ReaclibKind::Other,
        1 => ReaclibKind::Ng,
        2 => ReaclibKind::Pn,
        3 => ReaclibKind::Pg,
        4 => ReaclibKind::Ap,
        5 => ReaclibKind::An,
        6 => ReaclibKind::Ag,
        7 => ReaclibKind::GeneralOneOne,
        8 => ReaclibKind::GeneralTwoOne,
        9 => ReaclibKind::GeneralTwoTwo,
        _ => return Err(format!("bad reaclib kind {v}")),
    })
}

fn reaction_kind(v: u8) -> DecResult<ReactionKind> {
    Ok(match v {
        1 => ReactionKind::Weak,
        2 => ReactionKind::Neut,
        3 => ReactionKind::Prot,
        4 => ReactionKind::OtherStrong,
        _ => return Err(format!("bad reaction kind {v}")),
    })
}

fn enc_weak_table(w: &mut Enc, t: &WeakTable) {
    // Destructured without `..`: a new frozen field breaks this build.
    let WeakTable {
        id,
        lhs_id,
        rhs_id,
        lhs_name,
        rhs_name,
        q_tot,
        t9s,
        lyerhos,
        ldecay,
        lcapture,
        lneutrino,
    } = t;
    w.usize(*id);
    w.u16(*lhs_id);
    w.u16(*rhs_id);
    w.str(lhs_name);
    w.str(rhs_name);
    w.f64(*q_tot);
    w.f64s(t9s);
    w.f64s(lyerhos);
    w.f64s(ldecay);
    w.f64s(lcapture);
    w.f64s(lneutrino);
}

fn dec_weak_table(r: &mut Dec<'_>) -> DecResult<WeakTable> {
    Ok(WeakTable {
        id: r.usize()?,
        lhs_id: r.u16()?,
        rhs_id: r.u16()?,
        lhs_name: r.str()?,
        rhs_name: r.str()?,
        q_tot: r.f64()?,
        t9s: r.f64s()?,
        lyerhos: r.f64s()?,
        ldecay: r.f64s()?,
        lcapture: r.f64s()?,
        lneutrino: r.f64s()?,
    })
}

fn sorted<K: Ord + Clone, V: Copy>(m: &HashMap<K, V>) -> Vec<(K, V)> {
    let mut v: Vec<_> = m.iter().map(|(k, v)| (k.clone(), *v)).collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// Serialises an image (the network must be one [`build_image`] accepts).
/// The encoding of every field of `g`, by name. The struct is
/// destructured without `..`, so a field added to the frozen
/// `NetGeneralInfo` breaks this build instead of being left out of the
/// image (#2228); the three fields the image does not cover must be empty,
/// as [`build_image`] requires.
fn definition_fields(g: &NetGeneralInfo) -> Vec<(&'static str, Vec<u8>)> {
    let NetGeneralInfo {
        net_filename,
        identity_id,
        num_isos,
        num_reactions,
        num_wk_reactions,
        chem_id,
        net_iso,
        reactions,
        net_reaction_by_name,
        net_reaction_by_id,
        reaction_reaclib_kind,
        reaction_kind,
        reverse_id_for_kind_ne_other,
        weak_reaction_index,
        weak_reaction_num,
        weaklib_ids,
        reaction_max_z,
        reaction_max_z_plus_n,
        z158,
        z52,
        mion,
        screen_params,
        rattab_splines,
        log_tcut_lo,
        log_tcut_lim,
        doing_approx21,
        add_co56_to_approx21,
        approx21_ye_iso,
        fe56ec_n_neut,
        fe56ec_fake_factor,
        min_t_for_fe56ec_fake_factor,
        reaction_neuqs_factor,
        use_3a_fl87,
        use_suzuki_weak_rates,
        special_weak_rates,
        max_safe_logt_for_rates,
        user_weak_tables,
        approx21_positions,
    } = g;
    let mut out: Vec<(&'static str, Vec<u8>)> = Vec::with_capacity(40);
    let mut f = |name: &'static str, put: &dyn Fn(&mut Enc)| {
        let mut w = Enc::default();
        put(&mut w);
        out.push((name, w.b));
    };
    f("net_filename", &|w| w.str(net_filename));
    f("identity_id", &|w| w.u64(*identity_id));
    f("num_isos", &|w| w.usize(*num_isos));
    f("num_reactions", &|w| w.usize(*num_reactions));
    f("num_wk_reactions", &|w| w.usize(*num_wk_reactions));
    f("chem_id", &|w| w.usizes(chem_id));
    f("net_iso", &|w| w.usizes(net_iso));
    f("reactions", &|w| {
        w.usize(reactions.len());
        for r in reactions {
            enc_reaction(w, r);
        }
    });
    f("net_reaction_by_name", &|w| {
        let v = sorted(net_reaction_by_name);
        w.usize(v.len());
        for (k, v) in v {
            w.str(&k);
            w.usize(v);
        }
    });
    f("net_reaction_by_id", &|w| {
        let v = sorted(net_reaction_by_id);
        w.usize(v.len());
        for (k, v) in v {
            w.usize(k);
            w.usize(v);
        }
    });
    f("reaction_reaclib_kind", &|w| {
        w.usize(reaction_reaclib_kind.len());
        for &k in reaction_reaclib_kind {
            w.u8(k as u8);
        }
    });
    f("reaction_kind", &|w| {
        w.usize(reaction_kind.len());
        for &k in reaction_kind {
            w.u8(k as u8);
        }
    });
    f("reverse_id_for_kind_ne_other", &|w| {
        w.usizes(reverse_id_for_kind_ne_other);
    });
    f("weak_reaction_index", &|w| w.usizes(weak_reaction_index));
    f("weak_reaction_num", &|w| w.usizes(weak_reaction_num));
    f("weaklib_ids", &|w| w.usizes(weaklib_ids));
    f("reaction_max_z", &|w| w.i32s(reaction_max_z));
    f("reaction_max_z_plus_n", &|w| w.i32s(reaction_max_z_plus_n));
    f("z158", &|w| w.f64s(z158));
    f("z52", &|w| w.f64s(z52));
    f("mion", &|w| w.f64s(mion));
    f("screen_params", &|w| {
        w.usize(screen_params.len());
        for p in screen_params {
            let ScreenPairParams {
                zs13,
                zhat,
                zhat2,
                lzav,
                aznut,
                zs13inv,
            } = *p;
            for v in [zs13, zhat, zhat2, lzav, aznut, zs13inv] {
                w.f64(v);
            }
        }
    });
    f("rattab_splines", &|w| {
        w.usize(rattab_splines.len());
        for s in rattab_splines {
            w.usize(s.len());
            for c in s.iter() {
                for &v in c {
                    w.f64(v);
                }
            }
        }
    });
    f("log_tcut_lo", &|w| w.f64(*log_tcut_lo));
    f("log_tcut_lim", &|w| w.f64(*log_tcut_lim));
    f("doing_approx21", &|w| w.bool(*doing_approx21));
    f("add_co56_to_approx21", &|w| w.bool(*add_co56_to_approx21));
    f("approx21_ye_iso", &|w| w.usize(*approx21_ye_iso));
    f("fe56ec_n_neut", &|w| w.i32(*fe56ec_n_neut));
    f("fe56ec_fake_factor", &|w| w.f64(*fe56ec_fake_factor));
    f("min_t_for_fe56ec_fake_factor", &|w| {
        w.f64(*min_t_for_fe56ec_fake_factor);
    });
    f("reaction_neuqs_factor", &|w| w.f64(*reaction_neuqs_factor));
    f("use_3a_fl87", &|w| w.bool(*use_3a_fl87));
    f("use_suzuki_weak_rates", &|w| w.bool(*use_suzuki_weak_rates));
    f("max_safe_logt_for_rates", &|w| {
        w.f64(*max_safe_logt_for_rates);
    });
    // Not carried by the image: present only as "empty" so that a loaded
    // image and a frozen object compare equal exactly when both are empty.
    f("special_weak_rates", &|w| {
        w.bool(special_weak_rates.is_some());
    });
    f("user_weak_tables", &|w| w.usize(user_weak_tables.len()));
    f("approx21_positions", &|w| {
        w.bool(approx21_positions.read().map_or(true, |p| p.is_some()));
    });
    out
}

/// Fields whose encodings differ between `a` and `b` (bit for bit on
/// floats); empty when the two definitions are the same.
#[doc(hidden)]
#[must_use]
pub fn definition_diffs(a: &NetGeneralInfo, b: &NetGeneralInfo) -> Vec<String> {
    definition_fields(a)
        .into_iter()
        .zip(definition_fields(b))
        .filter(|(x, y)| x.1 != y.1)
        .map(|(x, _)| x.0.to_string())
        .collect()
}

/// The field encodings of `g` that the payload stores (the last three of
/// [`definition_fields`] are checked empty at build and not stored).
const UNSTORED: [&str; 3] = [
    "special_weak_rates",
    "user_weak_tables",
    "approx21_positions",
];

/// Two guards against a frozen field being left out of the image: the
/// encoder destructures every struct without `..` ([`definition_fields`],
/// `enc_reaction`, `enc_weak_table`), and the decoder builds them with
/// struct literals without `..`; either breaks the build on a new field.
fn encode_image(im: &NetImage) -> Vec<u8> {
    let mut w = Enc::default();
    for (name, bytes) in definition_fields(&im.g) {
        if !UNSTORED.contains(&name) {
            w.raw(&bytes);
        }
    }
    // Weak entries.
    w.usize(im.weak.len());
    for e in &im.weak {
        match &e.names {
            Some((a, b)) => {
                w.bool(true);
                w.str(a);
                w.str(b);
            }
            None => w.bool(false),
        }
        w.f64(e.low_t_rate);
        w.usize(e.lhs_z);
        match &e.table {
            Ok(t) => {
                w.bool(true);
                enc_weak_table(&mut w, t);
            }
            Err(m) => {
                w.bool(false);
                w.str(m);
            }
        }
    }
    let ids = sorted(&im.catalog_ids);
    w.usize(ids.len());
    for (k, v) in ids {
        w.str(&k);
        w.usize(v);
    }
    w.b
}

fn decode_image(p: &[u8]) -> DecResult<NetImage> {
    let mut r = Dec { b: p, at: 0 };
    let net_filename = r.str()?;
    let identity_id = r.u64()?;
    let num_isos = r.usize()?;
    let num_reactions = r.usize()?;
    let num_wk_reactions = r.usize()?;
    let chem_id = r.usizes()?;
    let net_iso = r.usizes()?;
    let n = r.len(1)?;
    let reactions = (0..n)
        .map(|_| dec_reaction(&mut r))
        .collect::<DecResult<Vec<_>>>()?;
    let n = r.len(1)?;
    let mut net_reaction_by_name = HashMap::with_capacity(n);
    for _ in 0..n {
        let k = r.str()?;
        net_reaction_by_name.insert(k, r.usize()?);
    }
    let n = r.len(16)?;
    let mut net_reaction_by_id = HashMap::with_capacity(n);
    for _ in 0..n {
        let k = r.usize()?;
        net_reaction_by_id.insert(k, r.usize()?);
    }
    let n = r.len(1)?;
    let reaction_reaclib_kind = (0..n)
        .map(|_| reaclib_kind(r.u8()?))
        .collect::<DecResult<Vec<_>>>()?;
    let n = r.len(1)?;
    let reaction_kind = (0..n)
        .map(|_| reaction_kind(r.u8()?))
        .collect::<DecResult<Vec<_>>>()?;
    let reverse_id_for_kind_ne_other = r.usizes()?;
    let weak_reaction_index = r.usizes()?;
    let weak_reaction_num = r.usizes()?;
    let weaklib_ids = r.usizes()?;
    let reaction_max_z = r.i32s()?;
    let reaction_max_z_plus_n = r.i32s()?;
    let z158 = r.f64s()?;
    let z52 = r.f64s()?;
    let mion = r.f64s()?;
    let n = r.len(48)?;
    let mut screen_params = Vec::with_capacity(n);
    for _ in 0..n {
        screen_params.push(ScreenPairParams {
            zs13: r.f64()?,
            zhat: r.f64()?,
            zhat2: r.f64()?,
            lzav: r.f64()?,
            aznut: r.f64()?,
            zs13inv: r.f64()?,
        });
    }
    let n = r.len(8)?;
    let mut rattab_splines = Vec::with_capacity(n);
    for _ in 0..n {
        let m = r.len(32)?;
        let mut s = Vec::with_capacity(m);
        for _ in 0..m {
            s.push([r.f64()?, r.f64()?, r.f64()?, r.f64()?]);
        }
        rattab_splines.push(Arc::new(s));
    }
    let g = NetGeneralInfo {
        net_filename,
        identity_id,
        num_isos,
        num_reactions,
        num_wk_reactions,
        chem_id,
        net_iso,
        reactions,
        net_reaction_by_name,
        net_reaction_by_id,
        reaction_reaclib_kind,
        reaction_kind,
        reverse_id_for_kind_ne_other,
        weak_reaction_index,
        weak_reaction_num,
        weaklib_ids,
        reaction_max_z,
        reaction_max_z_plus_n,
        z158,
        z52,
        mion,
        screen_params,
        rattab_splines,
        log_tcut_lo: r.f64()?,
        log_tcut_lim: r.f64()?,
        doing_approx21: r.bool()?,
        add_co56_to_approx21: r.bool()?,
        approx21_ye_iso: r.usize()?,
        fe56ec_n_neut: r.i32()?,
        fe56ec_fake_factor: r.f64()?,
        min_t_for_fe56ec_fake_factor: r.f64()?,
        reaction_neuqs_factor: r.f64()?,
        use_3a_fl87: r.bool()?,
        use_suzuki_weak_rates: r.bool()?,
        special_weak_rates: None,
        max_safe_logt_for_rates: r.f64()?,
        user_weak_tables: HashMap::new(),
        approx21_positions: Arc::new(RwLock::new(None)),
    };
    let n = r.len(1)?;
    let mut weak = Vec::with_capacity(n);
    for _ in 0..n {
        let names = if r.bool()? {
            Some((r.str()?, r.str()?))
        } else {
            None
        };
        let low_t_rate = r.f64()?;
        let lhs_z = r.usize()?;
        let table = if r.bool()? {
            Ok(Arc::new(dec_weak_table(&mut r)?))
        } else {
            Err(r.str()?)
        };
        weak.push(WeakEntry {
            names,
            low_t_rate,
            table,
            lhs_z,
        });
    }
    let n = r.len(1)?;
    let mut catalog_ids = HashMap::with_capacity(n);
    for _ in 0..n {
        let k = r.str()?;
        catalog_ids.insert(k, r.usize()?);
    }
    if r.at != p.len() {
        return Err("trailing bytes in the payload".into());
    }
    if weak.len() != g.num_wk_reactions
        || g.weak_reaction_num.len() != g.num_wk_reactions
    {
        return Err("weak reaction count does not match".into());
    }
    Ok(NetImage {
        g: Arc::new(g),
        weak,
        catalog_ids,
        check: String::new(),
    })
}

/// Encodes an image's network definition alone, for tests that compare a
/// loaded image with a fresh frozen build field by field.
#[doc(hidden)]
#[must_use]
pub fn encode_for_test(im: &NetImage) -> Vec<u8> {
    encode_image(im)
}
