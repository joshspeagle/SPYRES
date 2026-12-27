// SPDX-License-Identifier: GPL-3.0-or-later
//! A tiled derived store for one `FreeEOS` slice, read lazily (#2225).
//!
//! The frozen loader reads a whole slice (82.6 MB) on first use and hashes
//! both the raw file and its own cache, about 0.3 s per slice, although a
//! star touches well under 2% of the vertices. This store keeps, for each
//! vertex, the 44 spline coefficients the combined evaluation uses
//! ([`NC`]), in tiles of 16 x 16 vertices. A tile is read with a positioned
//! read the first time a zone needs it and checked against its own
//! SHA-256 on that read.
//!
//! The store is built from the raw slice with the frozen spline fit
//! ([`EosDtXzTable::from_raw_bin`], the same function that fills the frozen
//! cache), so its values are the frozen values. Its header records the raw
//! file's SHA-256, its length, device, inode and change time, the builder
//! version and the numerics mode. On open the source is checked by metadata
//! or, when the metadata differ or full hashing is forced, by hashing the
//! raw file; a mismatch rebuilds. Writes go to a temporary file and are
//! renamed into place, so concurrent builders leave one complete store.

#![allow(clippy::many_single_char_names)] // header fields, tile indices

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use spyres_eos::EosDtXzTable;

/// Spline coefficients kept per vertex: the runs of [`crate::table::QUANTITIES`].
pub const NC: usize = 44;
/// `(destination offset, source offset, length)` of the kept coefficients
/// in the frozen 64-coefficient vertex (`0..10` incl. `I_MU`, plus `I_GAMMA1`).
pub(crate) const RUNS: [(usize, usize, usize); 2] = [(0, 0, 40), (40, 56, 4)];
/// Vertices per tile side.
const TILE: usize = 16;
const MAGIC: &[u8; 8] = b"SPNXEOS1";
/// Bumped whenever the layout or the kept coefficients change.
const BUILDER_VERSION: u32 = 2;
/// Size of the fixed part of the header, in bytes.
const FIXED: usize =
    8 + 4 + 4 + 5 * 8 + 32 + 4 + 4 + 2 * 8 + 4 * 8 + 4 * 8 + 3 * 8;

/// The kept coefficients of a frozen vertex.
#[inline]
#[must_use]
pub fn pick(c: &[f64; 64]) -> [f64; NC] {
    let mut o = [0.0; NC];
    for &(d, s, n) in &RUNS {
        o[d..d + n].copy_from_slice(&c[s..s + n]);
    }
    o
}

/// Why the store could not serve a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreError {
    /// The file concerned.
    pub path: PathBuf,
    /// What went wrong.
    pub detail: String,
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path.display(), self.detail)
    }
}

impl std::error::Error for StoreError {}

fn err(path: &Path, detail: impl Into<String>) -> StoreError {
    StoreError {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

/// How the store's source was checked when it was opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceCheck {
    /// Length, device, inode and change time matched the header.
    Metadata,
    /// The raw file's SHA-256 matched the header.
    FullHash,
    /// Built in this run, for the reason given.
    Built(&'static str),
}

impl std::fmt::Display for SourceCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Metadata => f.write_str("metadata"),
            Self::FullHash => f.write_str("full hash"),
            Self::Built(why) => write!(f, "built ({why})"),
        }
    }
}

/// Where stores live and how sources are checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreOptions {
    /// Directory of the stores; `None` turns the store off.
    pub dir: Option<PathBuf>,
    /// Directory of the raw slices (`<stem>.raw`).
    pub raw_dir: PathBuf,
    /// Hash the raw file on every open instead of trusting matching
    /// metadata.
    pub full_hash: bool,
}

impl StoreOptions {
    /// The default locations: `<cache>/next_eos_tiles` beside the frozen
    /// caches and the data directory's `eos_4d_raw`. `SPYRES_NEXT_EOS_STORE=off`
    /// turns the store off (as does a disabled runtime cache), any other
    /// value names the store directory, and
    /// `SPYRES_NEXT_EOS_VERIFY=full` forces full hashing.
    #[must_use]
    pub fn from_env() -> Self {
        let var = std::env::var("SPYRES_NEXT_EOS_STORE").unwrap_or_default();
        let full_hash = std::env::var("SPYRES_NEXT_EOS_VERIFY")
            .is_ok_and(|v| v.eq_ignore_ascii_case("full"));
        let dir = if var.eq_ignore_ascii_case("off") {
            None
        } else if var.is_empty() {
            spyres_utils::resolve_spyres_cache_dir()
                .map(|d| d.join("next_eos_tiles"))
        } else {
            Some(PathBuf::from(var))
        };
        Self {
            dir,
            raw_dir: spyres_utils::resolve_spyres_data_dir().join("eos_4d_raw"),
            full_hash,
        }
    }

    /// The store turned off: every slice comes from the frozen loader.
    #[must_use]
    pub fn off() -> Self {
        Self {
            dir: None,
            raw_dir: PathBuf::new(),
            full_hash: false,
        }
    }
}

/// The grid of a slice, as recorded in the store header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliceMeta {
    /// Table format version.
    pub version: i32,
    /// Hydrogen mass fraction.
    pub x: f64,
    /// Metal mass fraction.
    pub z: f64,
    /// Number of `logT` points.
    pub nt: usize,
    /// Lowest `logT`.
    pub t_min: f64,
    /// Highest `logT`.
    pub t_max: f64,
    /// `logT` step.
    pub dt: f64,
    /// Number of `logQ` points.
    pub nq: usize,
    /// Lowest `logQ`.
    pub q_min: f64,
    /// Highest `logQ`.
    pub q_max: f64,
    /// `logQ` step.
    pub dq: f64,
}

impl SliceMeta {
    /// The grid of a frozen slice.
    #[must_use]
    pub fn of(t: &EosDtXzTable) -> Self {
        Self {
            version: t.version,
            x: t.x,
            z: t.z,
            nt: t.num_log_ts,
            t_min: t.log_t_min,
            t_max: t.log_t_max,
            dt: t.del_log_t,
            nq: t.num_log_qs,
            q_min: t.log_q_min,
            q_max: t.log_q_max,
            dq: t.del_log_q,
        }
    }

    fn tiles(&self) -> (usize, usize) {
        (self.nq.div_ceil(TILE), self.nt.div_ceil(TILE))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stamp {
    len: u64,
    dev: u64,
    ino: u64,
    ctime: i64,
    ctime_ns: i64,
}

impl Stamp {
    fn of(path: &Path) -> io::Result<Self> {
        let m = fs::metadata(path)?;
        Ok(Self {
            len: m.len(),
            dev: m.dev(),
            ino: m.ino(),
            ctime: m.ctime(),
            ctime_ns: m.ctime_nsec(),
        })
    }
}

#[derive(Debug, Clone)]
struct Header {
    builder: u32,
    mode: u32,
    stamp: Stamp,
    raw_sha: [u8; 32],
    meta: SliceMeta,
    tile_sha: Vec<[u8; 32]>,
    data_off: u64,
}

fn mode_code() -> u32 {
    match spyres_math::numerics_mode() {
        spyres_math::NumericsMode::Strict => 0,
        spyres_math::NumericsMode::Fast => 1,
    }
}

fn sha(data: &[u8]) -> [u8; 32] {
    hex32(&spyres_utils::sha256::compute_sha256_bytes(data))
}

fn hex32(hex: &str) -> [u8; 32] {
    let mut o = [0u8; 32];
    for (i, b) in o.iter_mut().enumerate() {
        *b = u8::from_str_radix(hex.get(2 * i..2 * i + 2).unwrap_or("00"), 16)
            .unwrap_or(0);
    }
    o
}

fn header_len(n_tiles: usize) -> usize {
    FIXED + 32 * n_tiles + 32
}

fn usize_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

impl Header {
    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(header_len(self.tile_sha.len()));
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&self.builder.to_le_bytes());
        b.extend_from_slice(&self.mode.to_le_bytes());
        let s = &self.stamp;
        b.extend_from_slice(&s.len.to_le_bytes());
        b.extend_from_slice(&s.dev.to_le_bytes());
        b.extend_from_slice(&s.ino.to_le_bytes());
        b.extend_from_slice(&s.ctime.to_le_bytes());
        b.extend_from_slice(&s.ctime_ns.to_le_bytes());
        b.extend_from_slice(&self.raw_sha);
        let m = &self.meta;
        b.extend_from_slice(&m.version.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        for v in [m.x, m.z] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&usize_u64(m.nt).to_le_bytes());
        for v in [m.t_min, m.t_max, m.dt] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&usize_u64(m.nq).to_le_bytes());
        for v in [m.q_min, m.q_max, m.dq] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&usize_u64(TILE).to_le_bytes());
        b.extend_from_slice(&usize_u64(self.tile_sha.len()).to_le_bytes());
        b.extend_from_slice(&self.data_off.to_le_bytes());
        for t in &self.tile_sha {
            b.extend_from_slice(t);
        }
        let h = sha(&b);
        b.extend_from_slice(&h);
        b
    }

    fn decode(path: &Path, f: &File) -> Result<Self, StoreError> {
        let mut fixed = [0u8; FIXED];
        f.read_exact_at(&mut fixed, 0)
            .map_err(|e| err(path, format!("reading the header: {e}")))?;
        let mut r = Cursor { b: &fixed, at: 0 };
        if r.take::<8>() != *MAGIC {
            return Err(err(path, "not a tile store (bad magic)"));
        }
        let builder = u32::from_le_bytes(r.take());
        let mode = u32::from_le_bytes(r.take());
        let stamp = Stamp {
            len: r.u64(),
            dev: r.u64(),
            ino: r.u64(),
            ctime: r.i64(),
            ctime_ns: r.i64(),
        };
        let raw_sha = r.take::<32>();
        let version = i32::from_le_bytes(r.take());
        let _pad = r.take::<4>();
        let (x, z) = (r.f64(), r.f64());
        let nt = r.usize();
        let (t_min, t_max, dt) = (r.f64(), r.f64(), r.f64());
        let nq = r.usize();
        let (q_min, q_max, dq) = (r.f64(), r.f64(), r.f64());
        let tile = r.usize();
        let n_tiles = r.usize();
        let data_off = r.u64();
        let meta = SliceMeta {
            version,
            x,
            z,
            nt,
            t_min,
            t_max,
            dt,
            nq,
            q_min,
            q_max,
            dq,
        };
        let (bq, bt) = meta.tiles();
        if tile != TILE || n_tiles != bq * bt || n_tiles > 1 << 20 {
            return Err(err(path, "header tile layout does not match"));
        }
        let mut rest = vec![0u8; 32 * n_tiles + 32];
        f.read_exact_at(&mut rest, usize_u64(FIXED))
            .map_err(|e| err(path, format!("reading the header: {e}")))?;
        let mut all = fixed.to_vec();
        all.extend_from_slice(&rest[..32 * n_tiles]);
        if sha(&all) != rest[32 * n_tiles..] {
            return Err(err(path, "header hash does not match"));
        }
        let tile_sha = rest[..32 * n_tiles].as_chunks::<32>().0.to_vec();
        Ok(Self {
            builder,
            mode,
            stamp,
            raw_sha,
            meta,
            tile_sha,
            data_off,
        })
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut o = [0u8; N];
        o.copy_from_slice(&self.b[self.at..self.at + N]);
        self.at += N;
        o
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take())
    }
    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take())
    }
    fn usize(&mut self) -> usize {
        usize::try_from(self.u64()).unwrap_or(usize::MAX)
    }
}

/// One tile: `tq x tt` vertices, row-major in `logQ` then `logT`.
type Tile = Result<Box<[[f64; NC]]>, StoreError>;

/// One slice's store, opened.
#[derive(Debug)]
pub struct SliceStore {
    path: PathBuf,
    file: File,
    meta: SliceMeta,
    nbt: usize,
    data_off: u64,
    offsets: Vec<u64>,
    tile_sha: Vec<[u8; 32]>,
    tiles: Vec<OnceLock<Tile>>,
    check: SourceCheck,
}

/// Byte offset of each tile from the start of the data.
fn tile_offsets(meta: &SliceMeta) -> Vec<u64> {
    let (bq, bt) = meta.tiles();
    let mut o = Vec::with_capacity(bq * bt + 1);
    let mut at = 0u64;
    for i in 0..bq {
        for j in 0..bt {
            o.push(at);
            let (tq, tt) = tile_dims(meta, i, j);
            at += usize_u64(tq * tt * NC * 8);
        }
    }
    o.push(at);
    o
}

fn tile_dims(meta: &SliceMeta, i: usize, j: usize) -> (usize, usize) {
    (TILE.min(meta.nq - i * TILE), TILE.min(meta.nt - j * TILE))
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
static TILES_READ: AtomicU64 = AtomicU64::new(0);
static TILE_NANOS: AtomicU64 = AtomicU64::new(0);

/// Wall time during which at least one thread reads a tile: the number of
/// threads reading, since when, and the closed intervals' total (ns).
static TILE_WALL: Mutex<(u32, Option<Instant>, u64)> = Mutex::new((0, None, 0));

/// Tiles read from stores in this process so far, with the time spent
/// reading, hashing and decoding them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TileReads {
    /// Tiles read.
    pub count: u64,
    /// Time summed over threads (s).
    pub cpu_s: f64,
    /// Wall time during which at least one thread was reading (s).
    pub wall_s: f64,
}

impl TileReads {
    /// The reads since `earlier`.
    #[must_use]
    pub fn since(self, earlier: Self) -> Self {
        Self {
            count: self.count - earlier.count,
            cpu_s: self.cpu_s - earlier.cpu_s,
            wall_s: self.wall_s - earlier.wall_s,
        }
    }
}

/// [`TileReads`] of this process so far.
#[must_use]
pub fn tile_reads() -> TileReads {
    let wall = TILE_WALL.lock().map_or(0, |g| g.2);
    #[allow(clippy::cast_precision_loss)]
    TileReads {
        count: TILES_READ.load(Ordering::Relaxed),
        cpu_s: TILE_NANOS.load(Ordering::Relaxed) as f64 * 1e-9,
        wall_s: wall as f64 * 1e-9,
    }
}

fn nanos(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// Marks a thread starting (`true`) or ending a tile read for the wall
/// clock of [`TileReads::wall_s`].
fn tile_wall(start: bool) {
    let mut g = TILE_WALL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if start {
        if g.0 == 0 {
            g.1 = Some(Instant::now());
        }
        g.0 += 1;
    } else {
        g.0 = g.0.saturating_sub(1);
        if g.0 == 0 {
            if let Some(t) = g.1.take() {
                g.2 += nanos(t.elapsed());
            }
        }
    }
}

/// One process-wide store per store file and hash setting. Only stores
/// that opened are kept: a failed open is retried by the next caller, so a
/// file repaired inside one process is read again (`#2225`). The per-key
/// mutex is held only while that store is opened; tiles are read without
/// it ([`SliceStore::vertex`]).
type Shared = Arc<Mutex<Option<Arc<SliceStore>>>>;
static STORES: Mutex<BTreeMap<(PathBuf, bool), Shared>> =
    Mutex::new(BTreeMap::new());

/// The map key of slice `stem` in `dir`: the store file under the
/// canonical directory, so two spellings of one directory share a store.
fn store_key(dir: &Path, stem: &str, full_hash: bool) -> (PathBuf, bool) {
    let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    (dir.join(SliceStore::file_name(stem)), full_hash)
}

fn shared_cell(key: (PathBuf, bool)) -> Shared {
    Arc::clone(
        STORES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(key)
            .or_default(),
    )
}

/// [`SliceStore::open_or_build`] once per process for each store file and
/// hash setting (`#2225`): every table of every EOS instance that reads
/// slice `stem` shares the one store, so the store is opened and checked
/// once and each tile is read, hashed and decoded once. Returns the store
/// and whether this call opened it; the error names the store or raw file.
/// A failure is not kept: the next call tries again.
///
/// # Errors
///
/// The error of [`SliceStore::open_or_build`] as text.
pub fn open_shared(
    dir: &Path,
    raw_dir: &Path,
    stem: &str,
    full_hash: bool,
) -> Result<(Arc<SliceStore>, bool), String> {
    let cell = shared_cell(store_key(dir, stem, full_hash));
    let mut held = cell
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(s) = held.as_ref() {
        return Ok((Arc::clone(s), false));
    }
    let s = Arc::new(
        SliceStore::open_or_build(dir, raw_dir, stem, full_hash)
            .map_err(|e| e.to_string())?,
    );
    crate::table::log_source(format!(
        "{stem}: store, source checked by {}",
        s.check()
    ));
    *held = Some(Arc::clone(&s));
    Ok((s, true))
}

/// Drops `store` from the process-wide map after one of its tiles failed
/// (`#2225`), so the next table that needs the slice opens the file again;
/// tables that already hold `store` keep it, and with it the failure.
pub fn forget_shared(
    dir: &Path,
    stem: &str,
    full_hash: bool,
    store: &Arc<SliceStore>,
) {
    let cell = shared_cell(store_key(dir, stem, full_hash));
    let mut held = cell
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if held.as_ref().is_some_and(|s| Arc::ptr_eq(s, store)) {
        *held = None;
    }
}

/// The number of stores the process-wide map holds.
#[must_use]
pub fn shared_stores() -> usize {
    STORES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .values()
        .filter(|c| {
            c.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_some()
        })
        .count()
}

impl SliceStore {
    /// The store file name for slice `stem` in the current numerics mode.
    #[must_use]
    pub fn file_name(stem: &str) -> String {
        let mode = if mode_code() == 0 { "strict" } else { "fast" };
        format!("{stem}.{mode}.v{BUILDER_VERSION}.tiles")
    }

    /// Opens the store of slice `stem` in `dir`, building it from
    /// `<raw_dir>/<stem>.raw` when it is missing, unreadable, stale or
    /// built from a different source.
    ///
    /// # Errors
    ///
    /// A [`StoreError`] naming the raw file or the store when neither an
    /// existing store nor a build can serve the slice.
    pub fn open_or_build(
        dir: &Path,
        raw_dir: &Path,
        stem: &str,
        full_hash: bool,
    ) -> Result<Self, StoreError> {
        let raw = raw_dir.join(format!("{stem}.raw"));
        let path = dir.join(Self::file_name(stem));
        let stamp = Stamp::of(&raw)
            .map_err(|e| err(&raw, format!("raw slice unavailable: {e}")))?;
        let why = match Self::open(&path) {
            Ok((file, h)) if h.builder != BUILDER_VERSION => {
                drop(file);
                "builder version changed"
            }
            Ok((file, h)) if h.mode != mode_code() => {
                drop(file);
                "numerics mode differs"
            }
            Ok((file, h)) => {
                if !full_hash && h.stamp == stamp {
                    return Ok(Self::from_parts(
                        path,
                        file,
                        h,
                        SourceCheck::Metadata,
                    ));
                }
                let raw_sha =
                    spyres_utils::sha256::compute_sha256_file(&raw)
                        .map_err(|e| err(&raw, format!("hashing: {e}")))?;
                if hex32(&raw_sha) == h.raw_sha {
                    return Ok(Self::from_parts(
                        path,
                        file,
                        h,
                        SourceCheck::FullHash,
                    ));
                }
                "source changed"
            }
            Err(e) if e.detail.starts_with("open:") => "missing",
            Err(_) => "unreadable or corrupt header",
        };
        Self::build(&path, &raw)?;
        let (file, h) = Self::open(&path)?;
        Ok(Self::from_parts(path, file, h, SourceCheck::Built(why)))
    }

    fn open(path: &Path) -> Result<(File, Header), StoreError> {
        let file =
            File::open(path).map_err(|e| err(path, format!("open: {e}")))?;
        let h = Header::decode(path, &file)?;
        Ok((file, h))
    }

    fn from_parts(
        path: PathBuf,
        file: File,
        h: Header,
        check: SourceCheck,
    ) -> Self {
        let (_, nbt) = h.meta.tiles();
        let offsets = tile_offsets(&h.meta);
        let tiles = (0..h.tile_sha.len()).map(|_| OnceLock::new()).collect();
        Self {
            path,
            file,
            meta: h.meta,
            nbt,
            data_off: h.data_off,
            offsets,
            tile_sha: h.tile_sha,
            tiles,
            check,
        }
    }

    /// Builds the store at `path` from the raw slice `raw`: the frozen
    /// spline fit, written to a temporary file in the same directory and
    /// renamed into place.
    fn build(path: &Path, raw: &Path) -> Result<(), StoreError> {
        let before = Stamp::of(raw).map_err(|e| err(raw, e.to_string()))?;
        let raw_sha = spyres_utils::sha256::compute_sha256_file(raw)
            .map_err(|e| err(raw, format!("hashing: {e}")))?;
        let table = EosDtXzTable::from_raw_bin(raw)
            .map_err(|e| err(raw, format!("spline fit: {e}")))?;
        let after = Stamp::of(raw).map_err(|e| err(raw, e.to_string()))?;
        if before != after {
            return Err(err(
                raw,
                "raw slice changed while the store was built",
            ));
        }
        let dense = table
            .dense
            .as_deref()
            .ok_or_else(|| err(raw, "spline fit has no dense vertices"))?;
        let meta = SliceMeta::of(&table);
        if dense.len() != meta.nq * meta.nt {
            return Err(err(raw, "dense vertex count does not match the grid"));
        }
        let (bq, bt) = meta.tiles();
        let data_off = usize_u64(header_len(bq * bt).next_multiple_of(4096));

        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(dir)
            .map_err(|e| err(dir, format!("create: {e}")))?;
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path
            .with_extension(format!("tiles.tmp.{}.{seq}", std::process::id()));
        let write = || -> io::Result<()> {
            let f =
                OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            let mut tile_sha = Vec::with_capacity(bq * bt);
            let mut at = data_off;
            let mut buf = Vec::with_capacity(TILE * TILE * NC * 8);
            for i in 0..bq {
                for j in 0..bt {
                    let (tq, tt) = tile_dims(&meta, i, j);
                    buf.clear();
                    for a in 0..tq {
                        for b in 0..tt {
                            let k = (i * TILE + a) * meta.nt + j * TILE + b;
                            for v in pick(&dense[k].coeffs) {
                                buf.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    tile_sha.push(sha(&buf));
                    f.write_all_at(&buf, at)?;
                    at += usize_u64(buf.len());
                }
            }
            let h = Header {
                builder: BUILDER_VERSION,
                mode: mode_code(),
                stamp: before,
                raw_sha: hex32(&raw_sha),
                meta,
                tile_sha,
                data_off,
            };
            f.write_all_at(&h.encode(), 0)?;
            f.sync_all()?;
            fs::rename(&tmp, path)
        };
        write().map_err(|e| {
            let _ = fs::remove_file(&tmp);
            err(path, format!("writing the store: {e}"))
        })
    }

    /// The slice grid.
    #[must_use]
    pub fn meta(&self) -> &SliceMeta {
        &self.meta
    }

    /// How the source was checked when the store was opened.
    #[must_use]
    pub fn check(&self) -> &SourceCheck {
        &self.check
    }

    /// The store file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Byte range of each tile in the store file, for tests that damage
    /// tiles.
    #[doc(hidden)]
    #[must_use]
    pub fn tile_byte_ranges(&self) -> Vec<(u64, u64)> {
        self.offsets
            .windows(2)
            .map(|w| (self.data_off + w[0], self.data_off + w[1]))
            .collect()
    }

    /// Number of tiles read so far.
    #[must_use]
    pub fn tiles_read(&self) -> usize {
        self.tiles.iter().filter(|t| t.get().is_some()).count()
    }

    /// The kept coefficients of vertex `(iq, jt)`, 1-based.
    ///
    /// # Errors
    ///
    /// A [`StoreError`] naming the store when the vertex lies outside the
    /// grid or its tile cannot be read or fails its hash. A failed tile
    /// stays failed for the life of this store.
    #[inline]
    pub fn vertex(
        &self,
        iq: usize,
        jt: usize,
    ) -> Result<&[f64; NC], StoreError> {
        if iq == 0 || jt == 0 || iq > self.meta.nq || jt > self.meta.nt {
            return Err(err(
                &self.path,
                format!("vertex ({iq}, {jt}) outside the grid"),
            ));
        }
        let (i, j) = ((iq - 1) / TILE, (jt - 1) / TILE);
        let k = i * self.nbt + j;
        let tile = self.tiles[k]
            .get_or_init(|| self.read_tile(k, i, j))
            .as_ref()
            .map_err(Clone::clone)?;
        let (_, tt) = tile_dims(&self.meta, i, j);
        Ok(&tile[(iq - 1 - i * TILE) * tt + (jt - 1 - j * TILE)])
    }

    fn read_tile(&self, k: usize, i: usize, j: usize) -> Tile {
        tile_wall(true);
        let t0 = Instant::now();
        let out = self.read_tile_untimed(k, i, j);
        TILES_READ.fetch_add(1, Ordering::Relaxed);
        TILE_NANOS.fetch_add(nanos(t0.elapsed()), Ordering::Relaxed);
        tile_wall(false);
        out
    }

    fn read_tile_untimed(&self, k: usize, i: usize, j: usize) -> Tile {
        let (tq, tt) = tile_dims(&self.meta, i, j);
        let n = tq * tt;
        let mut buf = vec![0u8; n * NC * 8];
        self.file
            .read_exact_at(&mut buf, self.data_off + self.offsets[k])
            .map_err(|e| err(&self.path, format!("reading tile {k}: {e}")))?;
        if sha(&buf) != self.tile_sha[k] {
            return Err(err(&self.path, format!("tile {k} fails its hash")));
        }
        let mut out = vec![[0.0; NC]; n].into_boxed_slice();
        for (c, b) in out
            .iter_mut()
            .flat_map(|v| v.iter_mut())
            .zip(buf.as_chunks::<8>().0)
        {
            *c = f64::from_le_bytes(*b);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A store whose header names another builder version is rebuilt.
    #[test]
    fn stale_builder_version_rebuilds() {
        let opts = StoreOptions::from_env();
        let dir = std::env::temp_dir()
            .join(format!("store_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let stem = "mesa-FreeEOS_02z70x";
        let s = SliceStore::open_or_build(&dir, &opts.raw_dir, stem, false)
            .expect("build");
        assert_eq!(s.check(), &SourceCheck::Built("missing"));
        let path = s.path().to_path_buf();
        drop(s);
        let (f, mut h) = SliceStore::open(&path).expect("open");
        drop(f);
        h.builder = BUILDER_VERSION + 1;
        let f = OpenOptions::new().write(true).open(&path).expect("rw");
        f.write_all_at(&h.encode(), 0).expect("write header");
        drop(f);
        let s = SliceStore::open_or_build(&dir, &opts.raw_dir, stem, false)
            .expect("rebuild");
        assert_eq!(s.check(), &SourceCheck::Built("builder version changed"));
        let _ = fs::remove_dir_all(&dir);
    }
}
