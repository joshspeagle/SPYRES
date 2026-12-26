// SPDX-License-Identifier: GPL-3.0-or-later
//! The `FreeEOS` 4D table as one combined bicubic evaluation (#2225).
//!
//! The frozen engine evaluates the 16-quantity bicubic spline on each of
//! up to eight `(X, Z)` tables (two metallicities, up to four hydrogen
//! fractions) and then interpolates the results in `X` and `Z`. Both steps
//! are linear in the tables' spline coefficients, so this module combines
//! the coefficients of the four cell vertices with the `X`/`Z` weights first
//! and evaluates one spline, for only the quantities the engine uses. The
//! result is the same function up to rounding.
//!
//! Borrowed from the frozen engine (labelled): the `X`/`Z` weight formulas
//! (`get1_eosdt_results`, `get1_eosdt_for_x` in `spyres-eos`, upstream
//! `eosdt_eval.f90:1632-2020`), the cell location (`Locate_logQ`,
//! `Locate_logT`, `eosdt_eval.f90:2023-2080`) and the bicubic formula
//! (`Do_EoS_Interpolations`, `eosdt_support.f90:32-172`).

use std::sync::{Arc, Mutex, OnceLock};

use spyres_eos::{
    eosdt_table_stem, EosDtTableKind, EosDtTableSet, EosDtXzTable, I_CHI_RHO,
    I_CHI_T, I_CP, I_ETA, I_GAMMA1, I_GRAD_AD, I_LN_E, I_LN_FREE_E, I_LN_PGAS,
    I_LN_S,
};

use crate::store::{
    open_shared, pick, SliceMeta, SliceStore, StoreOptions, NC,
};

/// Quantities evaluated, as indices into the frozen 16-value table.
pub const QUANTITIES: [usize; NQ] = [
    I_LN_PGAS,
    I_LN_E,
    I_LN_S,
    I_LN_FREE_E,
    I_ETA,
    I_GRAD_AD,
    I_CHI_RHO,
    I_CHI_T,
    I_CP,
    I_GAMMA1,
];
/// Number of quantities evaluated.
pub const NQ: usize = 10;
const _: () = assert!(NC == NQ * 4);

const LN10: f64 = spyres_const::LN10;
const ONE_SIXTH: f64 = 1.0 / 6.0;
/// Position of `ln S` in [`QUANTITIES`].
const QI_LN_S: usize = 2;

/// Why the combined path declined a zone; the caller then runs the frozen
/// cascade, which handles every case below in its own way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decline {
    /// Outside the table grid, or a grid the combined path does not handle.
    Grid,
    /// A non-finite or out-of-range result.
    Bad,
}

/// Up to eight `(iz, ix, weight)` table weights, 1-based indices.
#[derive(Debug, Clone, Copy, Default)]
pub struct Weights {
    w: [(usize, usize, f64); 8],
    n: usize,
}

impl Weights {
    fn push(&mut self, iz: usize, ix: usize, w: f64) {
        self.w[self.n] = (iz, ix, w);
        self.n += 1;
    }

    /// The weights.
    #[must_use]
    pub fn as_slice(&self) -> &[(usize, usize, f64)] {
        &self.w[..self.n]
    }
}

/// Table values and partials for [`QUANTITIES`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TableOut {
    /// Values.
    pub val: [f64; NQ],
    /// Partials in `ln rho` at fixed `ln T`.
    pub d_lnd: [f64; NQ],
    /// Partials in `ln T` at fixed `ln rho`.
    pub d_lnt: [f64; NQ],
}

/// The `FreeEOS` tables with their uniform `(logQ, logT)` grid. Tables
/// share the grid's origin, steps and `logT` extent; some end at a lower
/// `logQ`, so the cell is checked against each table's own extent.
///
/// Each table comes from its tiled store ([`crate::store`]) when one is
/// configured and its raw slice exists, and otherwise from the frozen
/// loader. A store that fails in the middle of a run (an unreadable tile, a
/// tile that fails its hash) hands its table to the frozen loader for the
/// rest of the run, so a value is never taken from a bad tile.
#[derive(Debug)]
pub struct CombinedTable {
    set: &'static EosDtTableSet,
    tables: Vec<Vec<Slot>>,
    opts: StoreOptions,
    use_linear_interp_for_x: bool,
    tiny: f64,
    grid: OnceLock<Option<Grid>>,
}

/// One `(X, Z)` table: its first source, and the frozen fallback taken
/// when the store fails.
#[derive(Debug, Default)]
struct Slot {
    src: OnceLock<Src>,
    fallback: OnceLock<Option<Arc<EosDtXzTable>>>,
    /// Why the store did not serve the table, when it was asked to: its
    /// raw slice is missing, or opening or checking the store failed.
    store_failed: OnceLock<String>,
}

#[derive(Debug)]
enum Src {
    Store(Arc<SliceStore>),
    Frozen(Arc<EosDtXzTable>, SliceMeta),
    /// The frozen loader failed too; the caller runs the frozen cascade,
    /// which reports the error.
    Missing,
}

static SOURCE_LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub(crate) fn log_source(line: String) {
    SOURCE_LOG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(line);
}

/// One line per `FreeEOS` table opened in this process, in order: the
/// table, and whether it came from the store (and how the store's source
/// was checked: metadata, full hash, or built) or from the frozen loader,
/// including any store that failed during the run. For the run record.
#[must_use]
pub fn source_log() -> Vec<String> {
    SOURCE_LOG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// How one table was served, for the run record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableSource {
    /// Table file stem.
    pub stem: String,
    /// `store (<check>)`, `frozen loader`, `store failed, frozen loader:
    /// <error>`, or `unavailable`.
    pub source: String,
    /// Tiles read from the store.
    pub tiles_read: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Grid {
    q_min: f64,
    dq: f64,
    t_min: f64,
    dt: f64,
    nt: usize,
}

impl Grid {
    fn of(m: &SliceMeta) -> Self {
        Self {
            q_min: m.q_min,
            dq: m.dq,
            t_min: m.t_min,
            dt: m.dt,
            nt: m.nt,
        }
    }
}

/// `Locate_logQ`/`Locate_logT` with `return_err_beyond_bounds = true`:
/// the 1-based cell index and the cell's lower edge.
fn locate(v: f64, v_min: f64, del: f64, n: usize) -> Option<(usize, f64)> {
    let pos = (v - v_min) / del + 1.0e-4;
    if !pos.is_finite() || pos.abs() > 1.0e15 {
        return None;
    }
    // Truncation toward zero, as `cvttsd2si` on the in-range values above.
    #[allow(clippy::cast_possible_truncation)]
    let i_raw = pos as i64 + 1;
    let i = usize::try_from(i_raw).ok().filter(|&i| i >= 1 && i < n)?;
    #[allow(clippy::cast_precision_loss)]
    let v0 = v_min + ((i - 1) as f64) * del;
    Some((i, v0))
}

impl CombinedTable {
    /// The frozen `FreeEOS` table set with the default controls, with the
    /// stores of [`StoreOptions::from_env`].
    #[must_use]
    pub fn free_eos(use_linear_interp_for_x: bool, tiny: f64) -> Self {
        Self::free_eos_with_store(
            use_linear_interp_for_x,
            tiny,
            StoreOptions::from_env(),
        )
    }

    /// As [`CombinedTable::free_eos`] with explicit store options.
    #[must_use]
    pub fn free_eos_with_store(
        use_linear_interp_for_x: bool,
        tiny: f64,
        opts: StoreOptions,
    ) -> Self {
        let set = EosDtTableSet::builtin();
        let tables = set
            .free_xz
            .xs_for_z
            .iter()
            .map(|xs| xs.iter().map(|_| Slot::default()).collect())
            .collect();
        Self {
            set,
            tables,
            opts,
            use_linear_interp_for_x,
            tiny,
            grid: OnceLock::new(),
        }
    }

    fn stem(&self, iz: usize, ix: usize) -> String {
        eosdt_table_stem(EosDtTableKind::FreeEos, &self.set.free_xz, ix, iz)
    }

    fn frozen(&self, iz: usize, ix: usize) -> Option<Arc<EosDtXzTable>> {
        self.set
            .get_table(EosDtTableKind::FreeEos, ix, iz)
            .ok()
            .filter(|t| t.dense.is_some())
    }

    fn slot(&self, iz: usize, ix: usize) -> Result<&Slot, Decline> {
        iz.checked_sub(1)
            .and_then(|i| self.tables.get(i))
            .and_then(|r| ix.checked_sub(1).and_then(|j| r.get(j)))
            .ok_or(Decline::Grid)
    }

    /// The source of table `(iz, ix)`, opened on first use, with its grid
    /// checked against the shared grid.
    fn src(
        &self,
        iz: usize,
        ix: usize,
    ) -> Result<(&Slot, &SliceMeta), Decline> {
        let slot = self.slot(iz, ix)?;
        let src = slot.src.get_or_init(|| {
            if let Some(dir) = &self.opts.dir {
                let stem = self.stem(iz, ix);
                let raw = self.opts.raw_dir.join(format!("{stem}.raw"));
                if raw.is_file() {
                    match open_shared(
                        dir,
                        &self.opts.raw_dir,
                        &stem,
                        self.opts.full_hash,
                    ) {
                        Ok((s, _)) => return Src::Store(s),
                        Err(e) => {
                            eprintln!(
                                "spyres-next-eos: tile store for {stem} unavailable \
                                 ({e}); using the frozen loader"
                            );
                            log_source(format!("{stem}: store unavailable ({e}); frozen loader"));
                            let _ = slot.store_failed.set(e);
                        }
                    }
                } else {
                    let _ = slot.store_failed.set(format!(
                        "raw slice {} missing",
                        raw.display()
                    ));
                }
            }
            let src = self.frozen(iz, ix).map_or(Src::Missing, |t| {
                let m = SliceMeta::of(&t);
                Src::Frozen(t, m)
            });
            if !matches!(src, Src::Missing) {
                log_source(format!("{}: frozen loader", self.stem(iz, ix)));
            }
            src
        });
        let meta = match src {
            Src::Store(s) => s.meta(),
            Src::Frozen(_, m) => m,
            Src::Missing => return Err(Decline::Grid),
        };
        let g = Grid::of(meta);
        if *self.grid.get_or_init(|| Some(g)) != Some(g) {
            return Err(Decline::Grid);
        }
        Ok((slot, meta))
    }

    /// Opens table `(iz, ix)` from the source this table is set up for:
    /// its store when a store directory is set (the tile store of
    /// [`crate::store::open_shared`], shared by the whole process), else
    /// the frozen loader (`#2225`). Before a run's first step: a missing
    /// table or a store that fails to open or pass its check is an error
    /// naming the file, never a silent fall back to the frozen loader.
    ///
    /// # Errors
    ///
    /// The table cannot be served from that source, with the reason.
    pub fn open_strict(&self, iz: usize, ix: usize) -> Result<(), String> {
        let stem = self.stem(iz, ix);
        // The store first, so a failing one stops before the frozen
        // loader is read as a fall back.
        if let Some(dir) = &self.opts.dir {
            let raw = self.opts.raw_dir.join(format!("{stem}.raw"));
            let store = dir.join(SliceStore::file_name(&stem));
            if !raw.is_file() {
                return Err(format!(
                    "FreeEOS table {stem}: store {} unavailable: raw slice \
                     {} missing",
                    store.display(),
                    raw.display()
                ));
            }
            open_shared(dir, &self.opts.raw_dir, &stem, self.opts.full_hash)
                .map_err(|e| {
                    format!(
                        "FreeEOS table {stem}: store {} unavailable: {e}",
                        store.display()
                    )
                })?;
        }
        let opened = self.src(iz, ix);
        let slot = self
            .slot(iz, ix)
            .map_err(|_| format!("FreeEOS table {stem}: not in the grid"))?;
        match (slot.src.get(), &self.opts.dir) {
            (Some(Src::Store(_)), Some(_)) | (Some(Src::Frozen(..)), None) => {}
            (_, Some(dir)) => {
                let why =
                    slot.store_failed.get().cloned().unwrap_or_else(|| {
                        "not served by its store".to_owned()
                    });
                return Err(format!(
                    "FreeEOS table {stem}: store {} unavailable: {why}",
                    dir.join(SliceStore::file_name(&stem)).display()
                ));
            }
            (_, None) => {
                return Err(format!(
                    "FreeEOS table {stem}: the frozen loader has no table"
                ));
            }
        }
        opened.map(|_| ()).map_err(|_| {
            format!("FreeEOS table {stem}: grid differs from the other tables")
        })
    }

    /// Every table `(iz, ix)` that compositions with hydrogen and metal
    /// fractions `(xh, xz)` read: all hydrogen tables of each metallicity
    /// the weights of [`CombinedTable::weights`] touch, so that a star
    /// burning its hydrogen finds its tables open. Sorted, without
    /// repeats.
    #[must_use]
    pub fn tables_for(
        &self,
        comps: impl IntoIterator<Item = (f64, f64)>,
    ) -> Vec<(usize, usize)> {
        let mut zs = std::collections::BTreeSet::new();
        for (xh, xz) in comps {
            if let Ok(w) = self.weights(xh, xz) {
                zs.extend(w.as_slice().iter().map(|e| e.0));
            }
        }
        zs.into_iter()
            .flat_map(|iz| {
                let n =
                    self.set.free_xz.xs_for_z.get(iz - 1).map_or(0, Vec::len);
                (1..=n).map(move |ix| (iz, ix))
            })
            .collect()
    }

    /// Adds `wt` times the kept coefficients of the cell's four vertices
    /// `(iq, jt)`, `(iq+1, jt)`, `(iq, jt+1)`, `(iq+1, jt+1)` of table
    /// `(iz, ix)` to `c`.
    fn add_cell(
        &self,
        c: &mut [[f64; NC]; 4],
        iz: usize,
        ix: usize,
        iq: usize,
        jt: usize,
        wt: f64,
    ) -> Result<(), Decline> {
        const CORNERS: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
        let (slot, meta) = self.src(iz, ix)?;
        // `Locate_logQ` on this table: the cell must lie inside it.
        if iq >= meta.nq {
            return Err(Decline::Grid);
        }
        if let (Some(Src::Store(s)), None) =
            (slot.src.get(), slot.fallback.get())
        {
            let mut v = [&[0.0; NC]; 4];
            let mut failed = None;
            for (vk, (di, dj)) in v.iter_mut().zip(CORNERS) {
                match s.vertex(iq + di, jt + dj) {
                    Ok(x) => *vk = x,
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            match failed {
                None => {
                    for (cv, vk) in c.iter_mut().zip(v) {
                        accumulate(cv, vk, wt);
                    }
                    return Ok(());
                }
                Some(e) => {
                    slot.fallback.get_or_init(|| {
                        let stem = self.stem(iz, ix);
                        eprintln!(
                            "spyres-next-eos: {e}; using the frozen loader \
                             for {stem} from here on"
                        );
                        log_source(format!("{stem}: store failed during the run ({e}); frozen loader"));
                        self.frozen(iz, ix)
                    });
                }
            }
        }
        let ((_, Some(Some(t))) | (Some(Src::Frozen(t, _)), None)) =
            (slot.src.get(), slot.fallback.get())
        else {
            return Err(Decline::Grid);
        };
        let dense = t.dense.as_deref().ok_or(Decline::Grid)?;
        let nt = t.num_log_ts;
        for (cv, (di, dj)) in c.iter_mut().zip(CORNERS) {
            let k = (iq + di - 1) * nt + (jt + dj - 1);
            let v = dense.get(k).ok_or(Decline::Grid)?;
            accumulate(cv, &pick(&v.coeffs), wt);
        }
        Ok(())
    }

    /// How each table opened so far was served.
    #[must_use]
    pub fn sources(&self) -> Vec<TableSource> {
        let mut out = Vec::new();
        for (iz, row) in self.tables.iter().enumerate() {
            for (ix, slot) in row.iter().enumerate() {
                let Some(src) = slot.src.get() else { continue };
                let (source, tiles_read) = match (src, slot.fallback.get()) {
                    (Src::Store(s), None) => {
                        (format!("store ({})", s.check()), s.tiles_read())
                    }
                    (Src::Store(s), Some(f)) => (
                        format!(
                            "store failed, {}",
                            if f.is_some() {
                                "frozen loader"
                            } else {
                                "unavailable"
                            }
                        ),
                        s.tiles_read(),
                    ),
                    (Src::Frozen(..), _) => ("frozen loader".to_owned(), 0),
                    (Src::Missing, _) => ("unavailable".to_owned(), 0),
                };
                out.push(TableSource {
                    stem: self.stem(iz + 1, ix + 1),
                    source,
                    tiles_read,
                });
            }
        }
        out
    }

    /// The `X`/`Z` weights of `Get1_eosdt_Results` and `Get1_eosdt_for_X`.
    ///
    /// # Errors
    ///
    /// [`Decline::Grid`] where the frozen code errors on the grid.
    pub fn weights(&self, x: f64, z: f64) -> Result<Weights, Decline> {
        let xz = &self.set.free_xz;
        let zs = &xz.zs;
        let n_zs = zs.len();
        if n_zs < 3
            || zs[0] != 0.0
            || (zs[0] - 2.0 * zs[1] + zs[2]).abs() > self.tiny
        {
            return Err(Decline::Grid);
        }
        let mut w = Weights::default();
        if z <= spyres_autodiff::f_max_mesa(zs[0], 1.0e-20) {
            self.x_weights(1, x, 1.0, &mut w)?;
            return Ok(w);
        }
        if z >= zs[n_zs - 1] {
            self.x_weights(n_zs, x, 1.0, &mut w)?;
            return Ok(w);
        }
        let mut iz_hi = 2;
        for iz in 2..=n_zs {
            if z < zs[iz - 1] {
                iz_hi = iz;
                break;
            }
        }
        let (z1, z2) = (zs[iz_hi - 2], zs[iz_hi - 1]);
        let c2 = (z - z1) / (z2 - z1);
        let c1 = 1.0 - c2;
        self.x_weights(iz_hi - 1, x, c1, &mut w)?;
        self.x_weights(iz_hi, x, c2, &mut w)?;
        Ok(w)
    }

    fn x_weights(
        &self,
        iz: usize,
        x: f64,
        cz: f64,
        w: &mut Weights,
    ) -> Result<(), Decline> {
        let tiny = self.tiny;
        let xs = &self.set.free_xz.xs_for_z[iz - 1];
        let num_xs = xs.len();
        if num_xs == 0 || xs[0] != 0.0 {
            return Err(Decline::Grid);
        }
        if x < tiny || num_xs == 1 {
            w.push(iz, 1, cz);
            return Ok(());
        }
        if x >= xs[num_xs - 1] {
            w.push(iz, num_xs, cz);
            return Ok(());
        }
        let linear = |w: &mut Weights| {
            let mut ix = 2;
            for c in 2..=num_xs {
                if xs[c - 1] >= x {
                    ix = c;
                    break;
                }
            }
            let (x1, x2) = (xs[ix - 2], xs[ix - 1]);
            let alfa = (x - x2) / (x1 - x2);
            let beta = 1.0 - alfa;
            w.push(iz, ix - 1, cz * alfa);
            w.push(iz, ix, cz * beta);
        };
        if self.use_linear_interp_for_x || num_xs == 2 {
            linear(w);
            return Ok(());
        }
        let (ix_lo, ix_hi) = if x <= xs[1] {
            (1, 3)
        } else if x >= xs[num_xs - 2] {
            (num_xs - 2, num_xs)
        } else {
            let mut found = None;
            for ix in 3..num_xs {
                if x <= xs[ix - 1] {
                    found = Some((ix - 2, ix + 1));
                    break;
                }
            }
            found.ok_or(Decline::Grid)?
        };
        let dx1 = xs[ix_lo] - xs[ix_lo - 1];
        let dx2 = xs[ix_lo + 1] - xs[ix_lo];
        let equal = if ix_hi - ix_lo == 2 {
            (dx1 - dx2).abs() <= tiny
        } else {
            let dx3 = xs[ix_hi - 1] - xs[ix_lo + 1];
            (dx1 - dx2).abs() <= tiny && (dx2 - dx3).abs() <= tiny
        };
        if !equal {
            linear(w);
            return Ok(());
        }
        let dx = dx1;
        if ix_hi - ix_lo == 2 {
            let del_x = x - xs[ix_lo - 1];
            let denom = (2.0 * dx) * dx;
            let c = [
                ((2.0 * dx) * dx - (3.0 * dx) * del_x + del_x * del_x) / denom,
                (2.0 * (2.0 * dx - del_x)) * del_x / denom,
                del_x * (del_x - dx) / denom,
            ];
            for (k, ck) in c.iter().enumerate() {
                w.push(iz, ix_lo + k, cz * ck);
            }
        } else {
            let raw = (x - xs[ix_lo]) / dx;
            let coef = spyres_autodiff::f_min_mesa(
                spyres_autodiff::f_max_mesa(raw, 0.0),
                1.0,
            );
            let c = [
                -coef * (coef - 1.0) * (coef - 1.0) / 2.0,
                (2.0 - coef * coef * (5.0 - 3.0 * coef)) / 2.0,
                coef * (1.0 + coef * (4.0 - 3.0 * coef)) / 2.0,
                coef * coef * (coef - 1.0) / 2.0,
            ];
            for (k, ck) in c.iter().enumerate() {
                w.push(iz, ix_lo + k, cz * ck);
            }
        }
        Ok(())
    }

    /// Evaluates the combined table at `(log10 rho, log10 T)` for hydrogen
    /// fraction `x` and metallicity `z`.
    ///
    /// # Errors
    ///
    /// A [`Decline`] wherever the frozen table evaluation would error or the
    /// result is not finite.
    pub fn eval(
        &self,
        x: f64,
        z: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<TableOut, Decline> {
        let w = self.weights(x, z)?;
        self.eval_weighted(&w, log_rho, log_t)
    }

    /// As [`CombinedTable::eval`] with precomputed weights.
    ///
    /// # Errors
    ///
    /// As [`CombinedTable::eval`].
    pub fn eval_weighted(
        &self,
        w: &Weights,
        log_rho: f64,
        log_t: f64,
    ) -> Result<TableOut, Decline> {
        let ws = w.as_slice();
        // First use: open the tables this zone needs at once, on scoped
        // threads (no work stealing, so no re-entrant `OnceLock` init); a
        // first run builds their stores in parallel.
        let unopened = ws
            .iter()
            .filter(|&&(iz, ix, _)| {
                self.slot(iz, ix).is_ok_and(|s| s.src.get().is_none())
            })
            .count();
        if unopened > 1 {
            std::thread::scope(|sc| {
                for &(iz, ix, _) in ws {
                    sc.spawn(move || {
                        let _ = self.src(iz, ix);
                    });
                }
            });
        }
        // Open the first table so that the grid is known.
        let (iz0, ix0, _) = *ws.first().ok_or(Decline::Grid)?;
        self.src(iz0, ix0)?;
        let g = self.grid.get().copied().flatten().ok_or(Decline::Grid)?;
        let log_q = log_rho - 2.0 * log_t + 12.0;
        let (iq, q0) =
            locate(log_q, g.q_min, g.dq, usize::MAX).ok_or(Decline::Grid)?;
        let (jt, t0) =
            locate(log_t, g.t_min, g.dt, g.nt).ok_or(Decline::Grid)?;

        // Combined coefficients of the four vertices: [vertex][q*4 + m].
        let mut c = [[0.0_f64; NC]; 4];
        for &(iz, ix, wt) in ws {
            self.add_cell(&mut c, iz, ix, iq, jt, wt)?;
        }
        let out = bicubic(&c, q0, log_q, q0 + g.dq, t0, log_t, t0 + g.dt);
        let ln_s = out.val[QI_LN_S];
        if !ln_s.is_finite() || ln_s > LN10 * 100.0 {
            return Err(Decline::Bad);
        }
        if out
            .val
            .iter()
            .chain(&out.d_lnd)
            .chain(&out.d_lnt)
            .any(|v| !v.is_finite())
        {
            return Err(Decline::Bad);
        }
        Ok(out)
    }
}

/// Adds `wt` times one vertex's kept coefficients to `cv`.
#[inline]
fn accumulate(cv: &mut [f64; NC], vc: &[f64; NC], wt: f64) {
    for (c, v) in cv.iter_mut().zip(vc) {
        *c += wt * v;
    }
}

/// `Do_EoS_Interpolations` for the combined vertices, with the conversion
/// of `Get1_eosdt_XTable_Results` to `ln rho`/`ln T` partials.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
fn bicubic(
    c: &[[f64; NQ * 4]; 4],
    x0: f64,
    xget: f64,
    x1: f64,
    y0: f64,
    yget: f64,
    y1: f64,
) -> TableOut {
    let (hx, hy) = (x1 - x0, y1 - y0);
    let (hxi, hyi) = (1.0 / hx, 1.0 / hy);
    let (hx2, hy2) = (hx * hx, hy * hy);
    let (xp, yp) = ((xget - x0) * hxi, (yget - y0) * hyi);
    let (xpi, ypi) = (1.0 - xp, 1.0 - yp);
    let (xp2, xpi2) = (xp * xp, xpi * xpi);
    let (yp2, ypi2) = (yp * yp, ypi * ypi);
    let (cx, cxi) = (xp * (xp2 - 1.0), xpi * (xpi2 - 1.0));
    let (cxd, cxdi) = (3.0 * xp2 - 1.0, -3.0 * xpi2 + 1.0);
    let (cy, cyi) = (yp * (yp2 - 1.0), ypi * (ypi2 - 1.0));
    let (cyd, cydi) = (3.0 * yp2 - 1.0, -3.0 * ypi2 + 1.0);
    let (sixth_hx2, sixth_hy2) = (ONE_SIXTH * hx2, ONE_SIXTH * hy2);
    let z36th_hx2_hy2 = sixth_hx2 * sixth_hy2;
    let (sixth_hx, sixth_hxi_hy2) = (ONE_SIXTH * hx, sixth_hy2 * hxi);
    let z36th_hx_hy2 = sixth_hx * sixth_hy2;
    let (sixth_hx2_hyi, sixth_hy) = (sixth_hx2 * hyi, ONE_SIXTH * hy);
    let z36th_hx2_hy = sixth_hx2 * sixth_hy;

    let mut o = TableOut::default();
    for k in 0..NQ {
        let b = k * 4;
        let (f1_ij, f2_ij, f3_ij, f4_ij) =
            (c[0][b], c[0][b + 1], c[0][b + 2], c[0][b + 3]);
        let (f1_ip1_j, f2_ip1_j, f3_ip1_j, f4_ip1_j) =
            (c[1][b], c[1][b + 1], c[1][b + 2], c[1][b + 3]);
        let (f1_i_jp1, f2_i_jp1, f3_i_jp1, f4_i_jp1) =
            (c[2][b], c[2][b + 1], c[2][b + 2], c[2][b + 3]);
        let (f1_ip1_jp1, f2_ip1_jp1, f3_ip1_jp1, f4_ip1_jp1) =
            (c[3][b], c[3][b + 1], c[3][b + 2], c[3][b + 3]);

        o.val[k] = xpi * (ypi * f1_ij + yp * f1_i_jp1)
            + xp * (ypi * f1_ip1_j + yp * f1_ip1_jp1)
            + sixth_hx2
                * (cxi * (ypi * f2_ij + yp * f2_i_jp1)
                    + cx * (ypi * f2_ip1_j + yp * f2_ip1_jp1))
            + sixth_hy2
                * (xpi * (cyi * f3_ij + cy * f3_i_jp1)
                    + xp * (cyi * f3_ip1_j + cy * f3_ip1_jp1))
            + z36th_hx2_hy2
                * (cxi * (cyi * f4_ij + cy * f4_i_jp1)
                    + cx * (cyi * f4_ip1_j + cy * f4_ip1_jp1));

        let df_dx = hxi
            * (-(ypi * f1_ij + yp * f1_i_jp1)
                + (ypi * f1_ip1_j + yp * f1_ip1_jp1))
            + sixth_hx
                * (cxdi * (ypi * f2_ij + yp * f2_i_jp1)
                    + cxd * (ypi * f2_ip1_j + yp * f2_ip1_jp1))
            + sixth_hxi_hy2
                * (-(cyi * f3_ij + cy * f3_i_jp1)
                    + (cyi * f3_ip1_j + cy * f3_ip1_jp1))
            + z36th_hx_hy2
                * (cxdi * (cyi * f4_ij + cy * f4_i_jp1)
                    + cxd * (cyi * f4_ip1_j + cy * f4_ip1_jp1));

        let df_dy = hyi
            * (xpi * (-f1_ij + f1_i_jp1) + xp * (-f1_ip1_j + f1_ip1_jp1))
            + sixth_hx2_hyi
                * (cxi * (-f2_ij + f2_i_jp1) + cx * (-f2_ip1_j + f2_ip1_jp1))
            + sixth_hy
                * (xpi * (cydi * f3_ij + cyd * f3_i_jp1)
                    + xp * (cydi * f3_ip1_j + cyd * f3_ip1_jp1))
            + z36th_hx2_hy
                * (cxi * (cydi * f4_ij + cyd * f4_i_jp1)
                    + cx * (cydi * f4_ip1_j + cyd * f4_ip1_jp1));

        let dlnd = df_dx / LN10;
        o.d_lnd[k] = dlnd;
        o.d_lnt[k] = df_dy / LN10 - 2.0 * dlnd;
    }
    o
}
