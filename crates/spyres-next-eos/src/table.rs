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
    eosdt_table_stem, DtXzInfo, EosDtTableKind, EosDtTableSet, EosDtXzTable,
    EosEvalOutput, I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_DE_DRHO, I_DS_DRHO,
    I_DS_DT, I_ETA, I_GAMMA1, I_GAMMA3, I_GRAD_AD, I_LATENT_DDLNRHO, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS, I_LN_S, I_MU, I_PHASE, NUM_EOS_BASIC_RESULTS,
};

use crate::store::{
    forget_shared, open_shared, pick, SliceMeta, SliceStore, StoreOptions, NC,
};

/// Quantities evaluated, as indices into the frozen 16-value table.
pub const QUANTITIES: [usize; NQ] = [
    I_LN_PGAS,
    I_LN_E,
    I_LN_S,
    I_MU,
    I_LN_FREE_E,
    I_ETA,
    I_GRAD_AD,
    I_CHI_RHO,
    I_CHI_T,
    I_CP,
    I_GAMMA1,
];
/// Number of quantities evaluated.
pub const NQ: usize = 11;
const _: () = assert!(NC == NQ * 4);

const LN10: f64 = spyres_const::LN10;
const ONE_SIXTH: f64 = 1.0 / 6.0;
/// Position of `ln S` in [`QUANTITIES`].
const QI_LN_S: usize = 2;
/// Position of `ln Pgas` in [`QUANTITIES`].
const QI_LN_PGAS: usize = 0;

/// Why the combined path declined a zone. On [`Decline::Grid`] and
/// [`Decline::Bad`] the caller runs the frozen cascade, which handles those
/// cases in its own way; [`Decline::Store`] is an error that stops the
/// caller (`#2225`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decline {
    /// Outside the table grid, or a grid the combined path does not handle.
    Grid,
    /// A non-finite or out-of-range result.
    Bad,
    /// A table the zone needs cannot be served by its store: its raw slice
    /// is missing, the store does not open or pass its check, or a tile
    /// fails its hash. The message names the table and the file.
    Store(String),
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

/// Result indices absent from the tiled EOS stores. Both `Route::Table`
/// routes fill `res`, `d_dlnd`, and `d_dln_t` with `f64::NAN` at these slots
/// unconditionally so accidental reads fail loudly in both dev and CI builds.
pub const TABLE_ABSENT_RESULTS: [usize; 5] =
    [I_CV, I_DE_DRHO, I_DS_DT, I_DS_DRHO, I_GAMMA3];

impl TableOut {
    /// Converts this 11-quantity result (including `I_MU`) to a 26-channel
    /// [`EosEvalOutput`] with `f64::NAN` on [`TABLE_ABSENT_RESULTS`], zeroed
    /// phase/latent slots (`I_PHASE..=I_LATENT_DDLNRHO`), and component
    /// fraction `frac_idx` set to `1.0` (`I_FRAC_HELM..=I_FRAC_IDEAL` zeroed
    /// elsewhere).
    #[must_use]
    pub fn to_eos_eval_output(&self, frac_idx: usize) -> EosEvalOutput {
        let mut out = EosEvalOutput {
            res: [f64::NAN; NUM_EOS_BASIC_RESULTS],
            d_dlnd: [f64::NAN; NUM_EOS_BASIC_RESULTS],
            d_dln_t: [f64::NAN; NUM_EOS_BASIC_RESULTS],
            d_dxa: Vec::new(),
        };
        for (q, &k) in QUANTITIES.iter().enumerate() {
            out.res[k] = self.val[q];
            out.d_dlnd[k] = self.d_lnd[q];
            out.d_dln_t[k] = self.d_lnt[q];
        }
        // Match frozen `spyres-eos` (`tables_4d/mod.rs:721-727`).
        for k in I_PHASE..=I_LATENT_DDLNRHO {
            out.res[k] = 0.0;
            out.d_dlnd[k] = 0.0;
            out.d_dln_t[k] = 0.0;
        }
        out.set_single_component_fraction(frac_idx);
        out
    }
}

/// The `FreeEOS` or `OPAL/SCVH` tables with their `(logQ, logT)` grids.
/// The combined path ([`CombinedTable::eval`]) requires tables to share the
/// grid's origin, steps and `logT` extent; some end at a lower `logQ`, so the
/// cell is checked against each table's own extent. The exact-order path
/// ([`CombinedTable::eval_exact`]) evaluates each slice on its own grid and
/// combines in the frozen `X`/`Z` order (`get1_eosdt_for_x`,
/// `get1_eosdt_results`).
///
/// Each table comes from its tiled store ([`crate::store`]) when a store
/// directory is configured, and from the frozen loader when the store is
/// turned off. With the store on, a table whose store cannot serve it (a
/// missing raw slice, a store that does not open or pass its check, an
/// unreadable tile or one that fails its hash) is a [`Decline::Store`]
/// error whenever the table is needed, at the start of a run or later;
/// there is no fall back to the frozen loader (`#2225`).
#[derive(Debug)]
pub struct CombinedTable {
    kind: EosDtTableKind,
    set: &'static EosDtTableSet,
    tables: Vec<Vec<Slot>>,
    opts: StoreOptions,
    use_linear_interp_for_x: bool,
    tiny: f64,
    grid: OnceLock<Option<Grid>>,
}

/// One `(X, Z)` table and its source, set on first use.
#[derive(Debug, Default)]
struct Slot {
    src: OnceLock<Src>,
}

#[derive(Debug)]
enum Src {
    Store(Arc<SliceStore>),
    Frozen(Arc<EosDtXzTable>, SliceMeta),
    /// The store was asked for the table and could not serve it; the
    /// message names the table and the file.
    Failed(String),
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
    /// `store (<check>)`, `frozen loader`, `failed: <error>`, or
    /// `unavailable`.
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

/// Exact match of `locate_uniform_axis` with `return_err_beyond_bounds = true`
/// in `spyres-eos` (`tables_4d/spline.rs:101-139`), including `fortran_cvttsd2si`
/// truncation and bounds checks on `n_pts`.
fn locate_exact(
    v: f64,
    v_min: f64,
    del: f64,
    n: usize,
) -> Option<(usize, f64)> {
    if spyres_utils::is_bad(v_min) || spyres_utils::is_bad(del) {
        return None;
    }
    let pos = (v - v_min) / del + 1.0e-4;
    let i_raw = if pos > -2_147_483_649.0 && pos < 2_147_483_648.0 {
        #[allow(clippy::cast_possible_truncation)]
        {
            (pos as i32) as isize
        }
    } else {
        i32::MIN as isize
    } + 1;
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
        Self::with_kind(
            EosDtTableKind::FreeEos,
            use_linear_interp_for_x,
            tiny,
            opts,
        )
    }

    /// The frozen `OPAL/SCVH` table set with the stores of
    /// [`StoreOptions::from_env`].
    #[must_use]
    pub fn opal_scvh(use_linear_interp_for_x: bool, tiny: f64) -> Self {
        Self::opal_scvh_with_store(
            use_linear_interp_for_x,
            tiny,
            StoreOptions::from_env(),
        )
    }

    /// As [`CombinedTable::opal_scvh`] with explicit store options.
    #[must_use]
    pub fn opal_scvh_with_store(
        use_linear_interp_for_x: bool,
        tiny: f64,
        opts: StoreOptions,
    ) -> Self {
        Self::with_kind(
            EosDtTableKind::OpalScvh,
            use_linear_interp_for_x,
            tiny,
            opts,
        )
    }

    /// Constructs a tiled table handle for `kind` with explicit store options.
    #[must_use]
    pub fn with_kind(
        kind: EosDtTableKind,
        use_linear_interp_for_x: bool,
        tiny: f64,
        opts: StoreOptions,
    ) -> Self {
        let set = EosDtTableSet::builtin();
        let xz = match kind {
            EosDtTableKind::FreeEos => &set.free_xz,
            EosDtTableKind::OpalScvh => &set.opal_xz,
        };
        let tables = xz
            .xs_for_z
            .iter()
            .map(|xs| xs.iter().map(|_| Slot::default()).collect())
            .collect();
        Self {
            kind,
            set,
            tables,
            opts,
            use_linear_interp_for_x,
            tiny,
            grid: OnceLock::new(),
        }
    }

    fn xz(&self) -> &'static DtXzInfo {
        match self.kind {
            EosDtTableKind::FreeEos => &self.set.free_xz,
            EosDtTableKind::OpalScvh => &self.set.opal_xz,
        }
    }

    fn label(&self) -> &'static str {
        match self.kind {
            EosDtTableKind::FreeEos => "FreeEOS",
            EosDtTableKind::OpalScvh => "OPAL/SCVH",
        }
    }

    fn stem(&self, iz: usize, ix: usize) -> String {
        eosdt_table_stem(self.kind, self.xz(), ix, iz)
    }

    fn frozen(&self, iz: usize, ix: usize) -> Option<Arc<EosDtXzTable>> {
        self.set
            .get_table(self.kind, ix, iz)
            .ok()
            .filter(|t| t.dense.is_some())
    }

    fn slot(&self, iz: usize, ix: usize) -> Result<&Slot, Decline> {
        iz.checked_sub(1)
            .and_then(|i| self.tables.get(i))
            .and_then(|r| ix.checked_sub(1).and_then(|j| r.get(j)))
            .ok_or(Decline::Grid)
    }

    /// Opens table `(iz, ix)` without requiring its grid to match the other
    /// slices (used by [`CombinedTable::eval_exact`], where each slice is
    /// interpolated on its own grid).
    fn src_unchecked(
        &self,
        iz: usize,
        ix: usize,
    ) -> Result<(&Slot, &SliceMeta), Decline> {
        let slot = self.slot(iz, ix)?;
        let src = slot.src.get_or_init(|| {
            let stem = self.stem(iz, ix);
            if let Some(dir) = &self.opts.dir {
                return self
                    .open_store(dir, &stem)
                    .map_or_else(Src::Failed, Src::Store);
            }
            let src = self.frozen(iz, ix).map_or(Src::Missing, |t| {
                let m = SliceMeta::of(&t);
                Src::Frozen(t, m)
            });
            if !matches!(src, Src::Missing) {
                log_source(format!("{stem}: frozen loader"));
            }
            src
        });
        let meta = match src {
            Src::Store(s) => s.meta(),
            Src::Frozen(_, m) => m,
            Src::Failed(e) => return Err(Decline::Store(e.clone())),
            Src::Missing => return Err(Decline::Grid),
        };
        Ok((slot, meta))
    }

    /// The source of table `(iz, ix)`, opened on first use, with its grid
    /// checked against the shared grid.
    fn src(
        &self,
        iz: usize,
        ix: usize,
    ) -> Result<(&Slot, &SliceMeta), Decline> {
        let (slot, meta) = self.src_unchecked(iz, ix)?;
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
        let lbl = self.label();
        if self.slot(iz, ix).is_err() {
            return Err(format!(
                "{lbl} table (iz {iz}, ix {ix}): not in the grid"
            ));
        }
        let stem = self.stem(iz, ix);
        match self.src(iz, ix) {
            Ok(_) => Ok(()),
            Err(Decline::Store(e)) => Err(e),
            Err(_) => match self.slot(iz, ix).ok().and_then(|s| s.src.get()) {
                None => Err(format!("{lbl} table {stem}: not opened")),
                Some(Src::Missing) => Err(format!(
                    "{lbl} table {stem}: the frozen loader has no table"
                )),
                Some(_) => Err(format!(
                    "{lbl} table {stem}: grid differs from the other tables"
                )),
            },
        }
    }

    /// The shared store of table `stem` in `dir`
    /// ([`crate::store::open_shared`]), or the reason it cannot serve the
    /// table, naming the table and the file.
    fn open_store(
        &self,
        dir: &std::path::Path,
        stem: &str,
    ) -> Result<Arc<SliceStore>, String> {
        let lbl = self.label();
        let raw = self.opts.raw_dir.join(format!("{stem}.raw"));
        let store = dir.join(SliceStore::file_name(stem));
        if !raw.is_file() {
            return Err(format!(
                "{lbl} table {stem}: store {} unavailable: raw slice {} \
                 missing",
                store.display(),
                raw.display()
            ));
        }
        open_shared(dir, &self.opts.raw_dir, stem, self.opts.full_hash)
            .map(|(s, _)| s)
            .map_err(|e| {
                format!(
                    "{lbl} table {stem}: store {} unavailable: {e}",
                    store.display()
                )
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
        let xz_info = self.xz();
        zs.into_iter()
            .flat_map(|iz| {
                let n = xz_info.xs_for_z.get(iz - 1).map_or(0, Vec::len);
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
        let t = match slot.src.get() {
            Some(Src::Store(s)) => {
                let mut v = [&[0.0; NC]; 4];
                for (vk, (di, dj)) in v.iter_mut().zip(CORNERS) {
                    *vk = s.vertex(iq + di, jt + dj).map_err(|e| {
                        let stem = self.stem(iz, ix);
                        if let Some(dir) = &self.opts.dir {
                            forget_shared(dir, &stem, self.opts.full_hash, s);
                        }
                        Decline::Store(format!("FreeEOS table {stem}: {e}"))
                    })?;
                }
                for (cv, vk) in c.iter_mut().zip(v) {
                    accumulate(cv, vk, wt);
                }
                return Ok(());
            }
            Some(Src::Frozen(t, _)) => t,
            _ => return Err(Decline::Grid),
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
                let (source, tiles_read) = match src {
                    Src::Store(s) => {
                        (format!("store ({})", s.check()), s.tiles_read())
                    }
                    Src::Frozen(..) => ("frozen loader".to_owned(), 0),
                    Src::Failed(e) => (format!("failed: {e}"), 0),
                    Src::Missing => ("unavailable".to_owned(), 0),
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
        let xz = self.xz();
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
        let xs = &self.xz().xs_for_z[iz - 1];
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

    /// Evaluates one `(iz, ix)` slice on its own grid from `SliceStore` (or
    /// the frozen loader when the store is off), matching `eval_xtable_16`.
    fn eval_slice_exact(
        &self,
        iz: usize,
        ix: usize,
        log_rho: f64,
        log_t: f64,
    ) -> Result<TableOut, Decline> {
        const CORNERS: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
        let (slot, meta) = self.src_unchecked(iz, ix)?;
        let log_q = log_rho - 2.0 * log_t + 12.0;
        let (iq, q0) = locate_exact(log_q, meta.q_min, meta.dq, meta.nq)
            .ok_or(Decline::Grid)?;
        let (jt, t0) = locate_exact(log_t, meta.t_min, meta.dt, meta.nt)
            .ok_or(Decline::Grid)?;
        let mut c = [[0.0_f64; NC]; 4];
        match slot.src.get() {
            Some(Src::Store(s)) => {
                for (cv, (di, dj)) in c.iter_mut().zip(CORNERS) {
                    let v = s.vertex(iq + di, jt + dj).map_err(|e| {
                        let stem = self.stem(iz, ix);
                        if let Some(dir) = &self.opts.dir {
                            forget_shared(dir, &stem, self.opts.full_hash, s);
                        }
                        Decline::Store(format!(
                            "{} table {stem}: {e}",
                            self.label()
                        ))
                    })?;
                    *cv = *v;
                }
            }
            Some(Src::Frozen(t, _)) => {
                let dense = t.dense.as_deref().ok_or(Decline::Grid)?;
                let nt = t.num_log_ts;
                for (cv, (di, dj)) in c.iter_mut().zip(CORNERS) {
                    let k = (iq + di - 1) * nt + (jt + dj - 1);
                    let v = dense.get(k).ok_or(Decline::Grid)?;
                    *cv = pick(&v.coeffs);
                }
            }
            _ => return Err(Decline::Grid),
        }
        let out = bicubic(&c, q0, log_q, q0 + meta.dq, t0, log_t, t0 + meta.dt);
        if spyres_utils::is_bad(out.val[QI_LN_S])
            || out.val[QI_LN_S] > LN10 * 100.0
            || spyres_utils::is_bad(out.d_lnd[QI_LN_S])
            || spyres_utils::is_bad(out.d_lnt[QI_LN_S])
        {
            return Err(Decline::Bad);
        }
        Ok(out)
    }

    /// Exact operation-order port of `get1_eosdt_for_x`
    /// (`tables_4d/mod.rs:213-489`) over the 10 kept [`QUANTITIES`].
    #[allow(clippy::too_many_lines)]
    fn eval_for_x_exact(
        &self,
        iz: usize,
        x: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<TableOut, Decline> {
        use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};
        let xs = self.xz().xs_for_z.get(iz - 1).ok_or(Decline::Grid)?;
        let num_xs = xs.len();
        if num_xs == 0 || xs[0] != 0.0 {
            return Err(Decline::Grid);
        }
        if x < self.tiny || num_xs == 1 {
            return self.eval_slice_exact(iz, 1, log_rho, log_t);
        }
        if x >= xs[num_xs - 1] {
            let out = self.eval_slice_exact(iz, num_xs, log_rho, log_t)?;
            if spyres_utils::is_bad(out.val[QI_LN_S]) {
                return Err(Decline::Bad);
            }
            return Ok(out);
        }
        let do_linear = || -> Result<TableOut, Decline> {
            let mut ix = 2;
            for candidate in 2..=num_xs {
                if xs[candidate - 1] >= x {
                    ix = candidate;
                    break;
                }
            }
            let o1 = self.eval_slice_exact(iz, ix - 1, log_rho, log_t)?;
            let o2 = self.eval_slice_exact(iz, ix, log_rho, log_t)?;
            let x1 = xs[ix - 2];
            let x2 = xs[ix - 1];
            let denom = x1 - x2;
            let alfa = (x - x2) / denom;
            let beta = 1.0 - alfa;
            let dalfa_dx = 1.0 / denom;
            let dbeta_dx = -dalfa_dx;
            let mut out = TableOut::default();
            let mut d_dx0 =
                dalfa_dx * o1.val[QI_LN_PGAS] + dbeta_dx * o2.val[QI_LN_PGAS];
            let mut nan_acc = denom + alfa + beta + dalfa_dx;
            for j in 0..NQ {
                let rv = alfa * o1.val[j] + beta * o2.val[j];
                let dv = alfa * o1.d_lnd[j] + beta * o2.d_lnd[j];
                let tv = alfa * o1.d_lnt[j] + beta * o2.d_lnt[j];
                let xv = dalfa_dx * o1.val[j] + dbeta_dx * o2.val[j];
                out.val[j] = rv;
                out.d_lnd[j] = dv;
                out.d_lnt[j] = tv;
                nan_acc += rv + dv + tv + xv;
            }
            if nan_acc.is_nan() {
                let denom = f_sub_mesa(x1, x2);
                let alfa = f_div_mesa(f_sub_mesa(x, x2), denom);
                let beta = f_sub_mesa(1.0, alfa);
                let dalfa_dx = f_div_mesa(1.0, denom);
                let dbeta_dx = -dalfa_dx;
                d_dx0 = f_add_mesa(
                    f_mul_mesa(dalfa_dx, o1.val[QI_LN_PGAS]),
                    f_mul_mesa(dbeta_dx, o2.val[QI_LN_PGAS]),
                );
                for j in 0..NQ {
                    out.val[j] = f_add_mesa(
                        f_mul_mesa(alfa, o1.val[j]),
                        f_mul_mesa(beta, o2.val[j]),
                    );
                    out.d_lnd[j] = f_add_mesa(
                        f_mul_mesa(alfa, o1.d_lnd[j]),
                        f_mul_mesa(beta, o2.d_lnd[j]),
                    );
                    out.d_lnt[j] = f_add_mesa(
                        f_mul_mesa(alfa, o1.d_lnt[j]),
                        f_mul_mesa(beta, o2.d_lnt[j]),
                    );
                }
            }
            if spyres_utils::is_bad(d_dx0) {
                return Err(Decline::Bad);
            }
            Ok(out)
        };
        if self.use_linear_interp_for_x || num_xs == 2 {
            return do_linear();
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
        let equal_spaced = if ix_hi - ix_lo == 2 {
            (dx1 - dx2).abs() <= self.tiny
        } else {
            let dx3 = xs[ix_hi - 1] - xs[ix_lo + 1];
            (dx1 - dx2).abs() <= self.tiny && (dx2 - dx3).abs() <= self.tiny
        };
        if !equal_spaced {
            return do_linear();
        }
        let mut outs = [TableOut::default(); 4];
        for (slot, ix) in (ix_lo..=ix_hi).enumerate() {
            outs[slot] = self.eval_slice_exact(iz, ix, log_rho, log_t)?;
        }
        let del_x = x - xs[ix_lo - 1];
        let dx = dx1;
        let mut out = TableOut::default();
        if ix_hi - ix_lo == 2 {
            let denom = (2.0 * dx) * dx;
            let c = [
                ((2.0 * dx) * dx - (3.0 * dx) * del_x + del_x * del_x) / denom,
                (2.0 * (2.0 * dx - del_x)) * del_x / denom,
                del_x * (del_x - dx) / denom,
            ];
            let dcdx = [
                (-3.0 * dx + 2.0 * del_x) / denom,
                2.0 * (2.0 * dx - 2.0 * del_x) / denom,
                (2.0 * del_x - dx) / denom,
            ];
            let mut d_dx0 = dcdx[0] * outs[0].val[QI_LN_PGAS]
                + dcdx[1] * outs[1].val[QI_LN_PGAS]
                + dcdx[2] * outs[2].val[QI_LN_PGAS];
            let mut nan_acc =
                denom + c[0] + c[1] + c[2] + dcdx[0] + dcdx[1] + dcdx[2];
            for j in 0..NQ {
                let rv = c[0] * outs[0].val[j]
                    + c[1] * outs[1].val[j]
                    + c[2] * outs[2].val[j];
                let dv = c[0] * outs[0].d_lnd[j]
                    + c[1] * outs[1].d_lnd[j]
                    + c[2] * outs[2].d_lnd[j];
                let tv = c[0] * outs[0].d_lnt[j]
                    + c[1] * outs[1].d_lnt[j]
                    + c[2] * outs[2].d_lnt[j];
                let xv = dcdx[0] * outs[0].val[j]
                    + dcdx[1] * outs[1].val[j]
                    + dcdx[2] * outs[2].val[j];
                out.val[j] = rv;
                out.d_lnd[j] = dv;
                out.d_lnt[j] = tv;
                nan_acc += rv + dv + tv + xv;
            }
            if nan_acc.is_nan() {
                let denom = f_mul_mesa(f_mul_mesa(2.0, dx), dx);
                let c = [
                    f_div_mesa(
                        f_add_mesa(
                            f_sub_mesa(
                                f_mul_mesa(f_mul_mesa(2.0, dx), dx),
                                f_mul_mesa(f_mul_mesa(3.0, dx), del_x),
                            ),
                            f_mul_mesa(del_x, del_x),
                        ),
                        denom,
                    ),
                    f_div_mesa(
                        f_mul_mesa(
                            f_mul_mesa(
                                2.0,
                                f_sub_mesa(f_mul_mesa(2.0, dx), del_x),
                            ),
                            del_x,
                        ),
                        denom,
                    ),
                    f_div_mesa(f_mul_mesa(del_x, f_sub_mesa(del_x, dx)), denom),
                ];
                let dcdx = [
                    f_div_mesa(
                        f_add_mesa(
                            f_mul_mesa(-3.0, dx),
                            f_mul_mesa(2.0, del_x),
                        ),
                        denom,
                    ),
                    f_div_mesa(
                        f_mul_mesa(
                            2.0,
                            f_sub_mesa(
                                f_mul_mesa(2.0, dx),
                                f_mul_mesa(2.0, del_x),
                            ),
                        ),
                        denom,
                    ),
                    f_div_mesa(f_sub_mesa(f_mul_mesa(2.0, del_x), dx), denom),
                ];
                d_dx0 = f_add_mesa(
                    f_add_mesa(
                        f_mul_mesa(dcdx[0], outs[0].val[QI_LN_PGAS]),
                        f_mul_mesa(dcdx[1], outs[1].val[QI_LN_PGAS]),
                    ),
                    f_mul_mesa(dcdx[2], outs[2].val[QI_LN_PGAS]),
                );
                for j in 0..NQ {
                    out.val[j] = f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(c[0], outs[0].val[j]),
                            f_mul_mesa(c[1], outs[1].val[j]),
                        ),
                        f_mul_mesa(c[2], outs[2].val[j]),
                    );
                    out.d_lnd[j] = f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(c[0], outs[0].d_lnd[j]),
                            f_mul_mesa(c[1], outs[1].d_lnd[j]),
                        ),
                        f_mul_mesa(c[2], outs[2].d_lnd[j]),
                    );
                    out.d_lnt[j] = f_add_mesa(
                        f_add_mesa(
                            f_mul_mesa(c[0], outs[0].d_lnt[j]),
                            f_mul_mesa(c[1], outs[1].d_lnt[j]),
                        ),
                        f_mul_mesa(c[2], outs[2].d_lnt[j]),
                    );
                }
            }
            if spyres_utils::is_bad(d_dx0) {
                return Err(Decline::Bad);
            }
        } else {
            let raw_coef = (x - xs[ix_lo]) / dx;
            let coef_ge0 = spyres_autodiff::f_max_mesa(raw_coef, 0.0);
            let coef = spyres_autodiff::f_min_mesa(coef_ge0, 1.0);
            let c = [
                -coef * (coef - 1.0) * (coef - 1.0) / 2.0,
                (2.0 - coef * coef * (5.0 - 3.0 * coef)) / 2.0,
                coef * (1.0 + coef * (4.0 - 3.0 * coef)) / 2.0,
                coef * coef * (coef - 1.0) / 2.0,
            ];
            let dcoef_dx = 1.0 / dx;
            let dcdx = [
                -(3.0 * coef * coef - 4.0 * coef + 1.0) / 2.0 * dcoef_dx,
                (9.0 * coef * coef - 10.0 * coef) / 2.0 * dcoef_dx,
                -(9.0 * coef * coef - 8.0 * coef - 1.0) / 2.0 * dcoef_dx,
                coef * (3.0 * coef - 2.0) / 2.0 * dcoef_dx,
            ];
            let d_dx0 = dcdx[0] * outs[0].val[QI_LN_PGAS]
                + dcdx[1] * outs[1].val[QI_LN_PGAS]
                + dcdx[2] * outs[2].val[QI_LN_PGAS]
                + dcdx[3] * outs[3].val[QI_LN_PGAS];
            for j in 0..NQ {
                out.val[j] = c[0] * outs[0].val[j]
                    + (c[1] * outs[1].val[j]
                        + (c[2] * outs[2].val[j] + c[3] * outs[3].val[j]));
                out.d_lnd[j] = c[0] * outs[0].d_lnd[j]
                    + (c[1] * outs[1].d_lnd[j]
                        + (c[2] * outs[2].d_lnd[j] + c[3] * outs[3].d_lnd[j]));
                out.d_lnt[j] = c[0] * outs[0].d_lnt[j]
                    + (c[1] * outs[1].d_lnt[j]
                        + (c[2] * outs[2].d_lnt[j] + c[3] * outs[3].d_lnt[j]));
            }
            if spyres_utils::is_bad(d_dx0) {
                return Err(Decline::Bad);
            }
        }
        Ok(out)
    }

    /// Evaluates `(log10 rho, log10 T)` at `(x, z)` from `SliceStore` tiles
    /// using the exact per-slice spline evaluation and `X`/`Z` accumulation
    /// order of frozen `spyres_eos::tables_4d::get1_eosdt_results` (0 ULP).
    /// Unlike [`CombinedTable::eval`], slices need not share a common grid.
    ///
    /// # Errors
    ///
    /// [`Decline::Store`] on store/tile failure, or [`Decline::Grid`] /
    /// [`Decline::Bad`] wherever frozen `get1_eosdt_results` errors.
    pub fn eval_exact(
        &self,
        x: f64,
        z: f64,
        log_rho: f64,
        log_t: f64,
    ) -> Result<TableOut, Decline> {
        let xz = self.xz();
        let zs = &xz.zs;
        let n_zs = zs.len();
        if n_zs < 3
            || zs[0] != 0.0
            || (zs[0] - 2.0 * zs[1] + zs[2]).abs() > self.tiny
        {
            return Err(Decline::Grid);
        }
        // Open any needed slices in parallel on first use (safe with differing
        // per-slice grids).
        if let Ok(w) = self.weights(x, z) {
            let ws = w.as_slice();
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
                            let _ = self.src_unchecked(iz, ix);
                        });
                    }
                });
            }
        }
        if z <= spyres_autodiff::f_max_mesa(zs[0], 1.0e-20) {
            return self.eval_for_x_exact(1, x, log_rho, log_t);
        }
        if z >= zs[n_zs - 1] {
            return self.eval_for_x_exact(n_zs, x, log_rho, log_t);
        }
        let mut iz_hi = 2;
        for iz in 2..=n_zs {
            if z < zs[iz - 1] {
                iz_hi = iz;
                break;
            }
        }
        let iz1 = iz_hi - 1;
        let iz2 = iz_hi;
        let z1 = zs[iz1 - 1];
        let z2 = zs[iz2 - 1];
        let c2 = (z - z1) / (z2 - z1);
        let c1 = 1.0 - c2;
        let out1 = self.eval_for_x_exact(iz1, x, log_rho, log_t)?;
        let out2 = self.eval_for_x_exact(iz2, x, log_rho, log_t)?;
        let mut out = TableOut::default();
        for j in 0..NQ {
            out.val[j] = c1 * out1.val[j] + c2 * out2.val[j];
            out.d_lnd[j] = c1 * out1.d_lnd[j] + c2 * out2.d_lnd[j];
            out.d_lnt[j] = c1 * out1.d_lnt[j] + c2 * out2.d_lnt[j];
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
