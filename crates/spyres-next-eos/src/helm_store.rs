// SPDX-License-Identifier: GPL-3.0-or-later
//! The `HELM` electron-positron table, read lazily in tiles (#2225).
//!
//! The frozen [`HelmTable::builtin`] reads all `2701 x 1001` vertices of
//! `helm_table_full.bin` (454 MB) on first use, holding the file's bytes
//! and the decoded vertices at once (about 900 MB at the peak), although a
//! star's `Skye` zones touch a small part of the grid. [`HelmStore`] reads
//! the same file in tiles of [`TI`] x [`TJ`] vertices, each the first time
//! a zone needs it, and decodes every `f64` from its little-endian bytes as
//! the frozen loader does, so each vertex has the frozen bits.
//!
//! [`IdealEle`] is the one table call `Skye` makes, `compute_ideal_ele`
//! (`eos/private/skye_ideal.f90:85-706`). The store's version copies the
//! frozen cell lookup (`HelmTable::cell`) and arithmetic verbatim, reading
//! the four corner vertices from tiles. The frozen routines that index the
//! dense table themselves (the frozen cascade) still load the full table.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use spyres_autodiff::AutoDiffReal2VarOrder3 as D3;
use spyres_eos::helm::{HELM_IMAX, HELM_JMAX};
use spyres_eos::{
    h3, h5, CubicBasis1D, EosError, HelmCell, HelmTable, HelmVertex,
    QuinticBasis1D,
};

/// Density points per tile.
pub const TI: usize = 64;
/// Temperature points per tile.
pub const TJ: usize = 16;
/// Header of `helm_table_full.bin`: magic, `imax`, `jmax`.
const HEADER: u64 = 16;
const MAGIC: &[u8; 8] = b"FMHELM01";
/// `f64` values per vertex: `f[9]`, `dpdf[4]`, `ef[4]`, `xf[4]`.
const FLOATS: usize = 21;
const BYTES: usize = FLOATS * 8;
const CONTEXT: &str = "HelmStore";

/// `compute_ideal_ele` (`eos/private/skye_ideal.f90:85-706`): the
/// electrons' free energy, degeneracy and number density with their
/// derivatives (`val1 = T`, `val2 = Rho`).
pub trait IdealEle: Sync {
    /// `(F, eta, xne)` at `temp_in`, `din_in = ye * den_in`,
    /// `logtemp_in = log10(temp_in)` and `ye`.
    ///
    /// # Errors
    ///
    /// A tile of the table that cannot be read.
    fn ideal_ele(
        &self,
        temp_in: f64,
        din_in: f64,
        logtemp_in: f64,
        ye: f64,
    ) -> Result<(D3, D3, D3), EosError>;
}

impl IdealEle for HelmTable {
    fn ideal_ele(
        &self,
        temp_in: f64,
        din_in: f64,
        logtemp_in: f64,
        ye: f64,
    ) -> Result<(D3, D3, D3), EosError> {
        // The frozen routine reads none of the arguments passed as zero.
        Ok(self.compute_ideal_ele(
            temp_in, 0.0, din_in, logtemp_in, 0.0, 0.0, 0.0, ye,
        ))
    }
}

/// The grid of the `HELM` table (`d`, `t` and their deltas) without
/// vertices.
#[must_use]
pub fn grid() -> &'static HelmTable {
    static G: OnceLock<HelmTable> = OnceLock::new();
    G.get_or_init(|| HelmTable::with_dense_vertices(Vec::new()))
}

type Tile = Box<[HelmVertex]>;

/// `helm_table_full.bin`, read in tiles on first use.
#[derive(Debug)]
pub struct HelmStore {
    path: PathBuf,
    /// The open file, behind a lock: tiles are read rarely, by seek and
    /// read, which keeps the store portable.
    file: Mutex<File>,
    /// Tiles along the density axis.
    nbi: usize,
    /// Tiles, density-major: tile `(bi, bj)` at `bi * nbj + bj`.
    tiles: Vec<OnceLock<Tile>>,
}

fn io_err(path: &Path, what: impl std::fmt::Display) -> EosError {
    EosError::TableIo {
        context: CONTEXT,
        detail: format!("{}: {what}", path.display()),
    }
}

/// Mirrors `spyres_eos`'s `fortran_cvttsd2si`: `int()` of a double as
/// `cvttsd2si`, the integer indefinite outside the `i32` range.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fortran_cvttsd2si(pos: f64) -> isize {
    if pos > -2_147_483_649.0 && pos < 2_147_483_648.0 {
        (pos as i32) as isize
    } else {
        i32::MIN as isize
    }
}

impl HelmStore {
    /// Opens `path`, checking its magic, dimensions and length: what the
    /// frozen loader checks on `helm_table_full.bin`, which it does not hash.
    ///
    /// # Errors
    ///
    /// A file that cannot be opened or is not a full `2701 x 1001` table.
    pub fn open(path: &Path) -> Result<Self, EosError> {
        let mut file = File::open(path).map_err(|e| io_err(path, e))?;
        let mut h = [0u8; 16];
        file.read_exact(&mut h).map_err(|e| io_err(path, e))?;
        let dim = |k: usize| {
            u32::from_le_bytes([h[k], h[k + 1], h[k + 2], h[k + 3]]) as usize
        };
        if &h[0..8] != MAGIC || dim(8) != HELM_IMAX || dim(12) != HELM_JMAX {
            return Err(io_err(path, "not a full FMHELM01 table"));
        }
        let len = file.metadata().map_err(|e| io_err(path, e))?.len();
        let want = HEADER + (HELM_IMAX * HELM_JMAX * BYTES) as u64;
        if len != want {
            return Err(io_err(path, format!("{len} bytes, expected {want}")));
        }
        let nbi = HELM_IMAX.div_ceil(TI);
        let nbj = HELM_JMAX.div_ceil(TJ);
        Ok(Self {
            path: path.to_path_buf(),
            file: Mutex::new(file),
            nbi,
            tiles: (0..nbi * nbj).map(|_| OnceLock::new()).collect(),
        })
    }

    /// Tiles read so far.
    #[must_use]
    pub fn tiles_read(&self) -> usize {
        self.tiles.iter().filter(|t| t.get().is_some()).count()
    }

    /// Vertex `(i, j)`, 0-based (`i` density, `j` temperature).
    ///
    /// # Errors
    ///
    /// A vertex outside the grid, or a tile that cannot be read. A failed
    /// read is not kept: the next zone that needs the tile reads it again.
    #[inline]
    pub fn vertex(&self, i: usize, j: usize) -> Result<&HelmVertex, EosError> {
        if i >= HELM_IMAX || j >= HELM_JMAX {
            return Err(io_err(
                &self.path,
                format!("vertex ({i}, {j}) outside"),
            ));
        }
        let (bi, bj) = (i / TI, j / TJ);
        let nbj = self.tiles.len() / self.nbi;
        let slot = &self.tiles[bi * nbj + bj];
        let tile = if let Some(t) = slot.get() {
            t
        } else {
            let t = self.read_tile(bi, bj)?;
            // Two threads may read the same tile; the bytes are the same,
            // and the first one stored is kept.
            slot.get_or_init(|| t)
        };
        let ti = TI.min(HELM_IMAX - bi * TI);
        Ok(&tile[(j - bj * TJ) * ti + (i - bi * TI)])
    }

    /// Tile `(bi, bj)`: `ti` density points per row, `tj` rows, read with
    /// one seek and read per row under the file's lock.
    fn read_tile(&self, bi: usize, bj: usize) -> Result<Tile, EosError> {
        let (i0, j0) = (bi * TI, bj * TJ);
        let ti = TI.min(HELM_IMAX - i0);
        let tj = TJ.min(HELM_JMAX - j0);
        let mut buf = vec![0u8; ti * BYTES];
        let mut out = Vec::with_capacity(ti * tj);
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        for j in j0..j0 + tj {
            let at = HEADER + ((j * HELM_IMAX + i0) * BYTES) as u64;
            file.seek(SeekFrom::Start(at))
                .and_then(|_| file.read_exact(&mut buf))
                .map_err(|e| {
                    io_err(&self.path, format!("tile ({bi}, {bj}): {e}"))
                })?;
            out.extend(buf.as_chunks::<BYTES>().0.iter().map(decode));
        }
        Ok(out.into_boxed_slice())
    }

    /// The 4-corner stencil for `(log_temp, din)`, as `HelmTable::cell`
    /// (`eos/private/helm_electron_positron.dek:20-62`).
    ///
    /// # Errors
    ///
    /// As [`HelmStore::vertex`].
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    pub fn cell(&self, log_temp: f64, din: f64) -> Result<HelmCell, EosError> {
        let g = grid();
        let ldin = spyres_math::log10(din);
        let iat_raw = fortran_cvttsd2si((ldin - g.logdlo) * g.logdstpi) + 1;
        let iat = iat_raw.clamp(1, (g.imax - 1) as isize) as usize;
        let jat_raw = fortran_cvttsd2si((log_temp - g.logtlo) * g.logtstpi) + 1;
        let jat = jat_raw.clamp(1, (g.jmax - 1) as isize) as usize;

        let (v00, v10, v01, v11) = (
            self.vertex(iat - 1, jat - 1)?,
            self.vertex(iat, jat - 1)?,
            self.vertex(iat - 1, jat)?,
            self.vertex(iat, jat)?,
        );

        let fi_f = [
            v00.f[0], v10.f[0], v01.f[0], v11.f[0], v00.f[2], v10.f[2],
            v01.f[2], v11.f[2], v00.f[4], v10.f[4], v01.f[4], v11.f[4],
            v00.f[1], v10.f[1], v01.f[1], v11.f[1], v00.f[3], v10.f[3],
            v01.f[3], v11.f[3], v00.f[5], v10.f[5], v01.f[5], v11.f[5],
            v00.f[6], v10.f[6], v01.f[6], v11.f[6], v00.f[7], v10.f[7],
            v01.f[7], v11.f[7], v00.f[8], v10.f[8], v01.f[8], v11.f[8],
        ];
        let pack16 =
            |a: &[f64; 4], b: &[f64; 4], c: &[f64; 4], d: &[f64; 4]| {
                [
                    a[0], b[0], c[0], d[0], a[2], b[2], c[2], d[2], a[1], b[1],
                    c[1], d[1], a[3], b[3], c[3], d[3],
                ]
            };

        Ok(HelmCell {
            iat,
            jat,
            d_lo: g.d[iat - 1],
            d_hi: g.d[iat],
            dd: g.dd_sav[iat - 1],
            dd2: g.dd2_sav[iat - 1],
            ddi: g.ddi_sav[iat - 1],
            dd2i: g.dd2i_sav[iat - 1],
            dd3i: g.dd3i_sav[iat - 1],
            t_lo: g.t[jat - 1],
            t_hi: g.t[jat],
            dth: g.dt_sav[jat - 1],
            dt2: g.dt2_sav[jat - 1],
            dti: g.dti_sav[jat - 1],
            dt2i: g.dt2i_sav[jat - 1],
            dt3i: g.dt3i_sav[jat - 1],
            fi_f,
            fi_dpdf: pack16(&v00.dpdf, &v10.dpdf, &v01.dpdf, &v11.dpdf),
            fi_ef: pack16(&v00.ef, &v10.ef, &v01.ef, &v11.ef),
            fi_xf: pack16(&v00.xf, &v10.xf, &v01.xf, &v11.xf),
        })
    }
}

/// One vertex from its 168 little-endian bytes, as the frozen loader's
/// `decode_vertex`.
fn decode(b: &[u8; BYTES]) -> HelmVertex {
    let at = |k: usize| {
        let mut w = [0u8; 8];
        w.copy_from_slice(&b[k * 8..k * 8 + 8]);
        f64::from_le_bytes(w)
    };
    HelmVertex {
        f: std::array::from_fn(at),
        dpdf: std::array::from_fn(|k| at(9 + k)),
        ef: std::array::from_fn(|k| at(13 + k)),
        xf: std::array::from_fn(|k| at(17 + k)),
    }
}

impl IdealEle for HelmStore {
    #[allow(clippy::similar_names)]
    fn ideal_ele(
        &self,
        temp_in: f64,
        din_in: f64,
        logtemp_in: f64,
        ye: f64,
    ) -> Result<(D3, D3, D3), EosError> {
        let c = self.cell(logtemp_in, din_in)?;
        let xt = spyres_autodiff::f_max_mesa((temp_in - c.t_lo) * c.dti, 0.0);
        let xd = spyres_autodiff::f_max_mesa((din_in - c.d_lo) * c.ddi, 0.0);

        let qt = QuinticBasis1D::eval(xt, c.dth, c.dt2, c.dti, c.dt2i, c.dt3i);
        let qd = QuinticBasis1D::eval(xd, c.dd, c.dd2, c.ddi, c.dd2i, c.dd3i);
        let ct = CubicBasis1D::eval(xt, c.dth, c.dti, c.dt2i, c.dt3i);
        let cd = CubicBasis1D::eval(xd, c.dd, c.ddi, c.dd2i, c.dd3i);

        let ye2 = ye * ye;
        let ye3 = ye2 * ye;
        // Match upstream eos/private/skye_ideal.f90:647 `pow4(ye)` (`ye * ye * ye * ye`).
        let ye4 = ye3 * ye;

        let f_ele = D3 {
            val: h5(&c.fi_f, &qt.w0, &qd.w0) * ye,
            d1val1: h5(&c.fi_f, &qt.w1, &qd.w0) * ye,
            d1val2: h5(&c.fi_f, &qt.w0, &qd.w1) * ye2,
            d2val1: h5(&c.fi_f, &qt.w2, &qd.w0) * ye,
            d1val1_d1val2: h5(&c.fi_f, &qt.w1, &qd.w1) * ye2,
            d2val2: h5(&c.fi_f, &qt.w0, &qd.w2) * ye3,
            d3val1: h5(&c.fi_f, &qt.w3, &qd.w0) * ye,
            d2val1_d1val2: h5(&c.fi_f, &qt.w2, &qd.w1) * ye2,
            d1val1_d2val2: h5(&c.fi_f, &qt.w1, &qd.w2) * ye3,
            d3val2: h5(&c.fi_f, &qt.w0, &qd.w3) * ye4,
        };

        let eta_ele = D3 {
            val: h3(&c.fi_ef, &ct.w0, &cd.w0),
            d1val1: h3(&c.fi_ef, &ct.w1, &cd.w0),
            d1val2: h3(&c.fi_ef, &ct.w0, &cd.w1) * ye,
            d2val1: h3(&c.fi_ef, &ct.w2, &cd.w0),
            d1val1_d1val2: h3(&c.fi_ef, &ct.w1, &cd.w1) * ye,
            d2val2: h3(&c.fi_ef, &ct.w0, &cd.w2) * ye2,
            d3val1: h3(&c.fi_ef, &ct.w3, &cd.w0),
            d2val1_d1val2: h3(&c.fi_ef, &ct.w2, &cd.w1) * ye,
            d1val1_d2val2: h3(&c.fi_ef, &ct.w1, &cd.w2) * ye2,
            d3val2: h3(&c.fi_ef, &ct.w0, &cd.w3) * ye3,
        };

        let dxne_ddin =
            spyres_autodiff::f_max_mesa(h3(&c.fi_xf, &ct.w0, &cd.w1), 1.0e-30);
        let xne_fer = D3 {
            val: h3(&c.fi_xf, &ct.w0, &cd.w0),
            d1val1: h3(&c.fi_xf, &ct.w1, &cd.w0),
            d1val2: dxne_ddin * ye,
            d2val1: h3(&c.fi_xf, &ct.w2, &cd.w0),
            d1val1_d1val2: h3(&c.fi_xf, &ct.w1, &cd.w1) * ye,
            d2val2: h3(&c.fi_xf, &ct.w0, &cd.w2) * ye2,
            d3val1: h3(&c.fi_xf, &ct.w3, &cd.w0),
            d2val1_d1val2: h3(&c.fi_xf, &ct.w2, &cd.w1) * ye,
            d1val1_d2val2: h3(&c.fi_xf, &ct.w1, &cd.w2) * ye2,
            d3val2: h3(&c.fi_xf, &ct.w0, &cd.w3) * ye3,
        };

        Ok((f_ele, eta_ele, xne_fer))
    }
}

/// `helm_table_full.bin` in the data directory, where the frozen loader
/// looks first.
#[must_use]
pub fn default_path() -> PathBuf {
    spyres_utils::resolve_spyres_data_dir().join("helm_table_full.bin")
}

static SHARED: OnceLock<Result<Option<HelmStore>, EosError>> = OnceLock::new();

/// Tiles the shared store of [`ideal_ele_table`] has read, `None` before
/// it is opened or when the frozen full table serves instead.
#[must_use]
pub fn shared_tiles_read() -> Option<usize> {
    match SHARED.get() {
        Some(Ok(Some(s))) => Some(s.tiles_read()),
        _ => None,
    }
}

/// The table `Skye` reads: the tiled store over [`default_path`] when that
/// file exists (opened once), else the frozen full table.
///
/// # Errors
///
/// The frozen loader's error, or a file that is not a full table.
pub fn ideal_ele_table() -> Result<&'static dyn IdealEle, EosError> {
    let s = SHARED.get_or_init(|| {
        let p = default_path();
        if p.is_file() {
            crate::table::log_source(
                "HELM table: tiles read on use".to_owned(),
            );
            HelmStore::open(&p).map(Some)
        } else {
            Ok(None)
        }
    });
    match s {
        Ok(Some(store)) => Ok(store),
        Ok(None) => Ok(HelmTable::builtin()?),
        Err(e) => Err(e.clone()),
    }
}
