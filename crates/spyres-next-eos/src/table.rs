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

use std::sync::{Arc, OnceLock};

use spyres_eos::{
    EosDtTableKind, EosDtTableSet, EosDtVertex, EosDtXzTable, I_CHI_RHO,
    I_CHI_T, I_CP, I_ETA, I_GAMMA1, I_GRAD_AD, I_LN_E, I_LN_FREE_E, I_LN_PGAS,
    I_LN_S,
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
/// [`QUANTITIES`] as contiguous runs of vertex coefficients:
/// `(destination offset, source offset, length)`.
const RUNS: [(usize, usize, usize); 3] =
    [(0, 0, 12), (12, 16, 24), (36, 56, 4)];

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
#[derive(Debug)]
pub struct CombinedTable {
    set: &'static EosDtTableSet,
    tables: Vec<Vec<OnceLock<Arc<EosDtXzTable>>>>,
    use_linear_interp_for_x: bool,
    tiny: f64,
    grid: OnceLock<Option<Grid>>,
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
    fn of(t: &EosDtXzTable) -> Self {
        Self {
            q_min: t.log_q_min,
            dq: t.del_log_q,
            t_min: t.log_t_min,
            dt: t.del_log_t,
            nt: t.num_log_ts,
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
    /// The frozen `FreeEOS` table set with the default controls.
    #[must_use]
    pub fn free_eos(use_linear_interp_for_x: bool, tiny: f64) -> Self {
        let set = EosDtTableSet::builtin();
        let tables = set
            .free_xz
            .xs_for_z
            .iter()
            .map(|xs| xs.iter().map(|_| OnceLock::new()).collect())
            .collect();
        Self {
            set,
            tables,
            use_linear_interp_for_x,
            tiny,
            grid: OnceLock::new(),
        }
    }

    fn table(&self, iz: usize, ix: usize) -> Result<&EosDtXzTable, Decline> {
        let cell = self
            .tables
            .get(iz - 1)
            .and_then(|r| r.get(ix - 1))
            .ok_or(Decline::Grid)?;
        if let Some(t) = cell.get() {
            return Ok(t);
        }
        let t = self
            .set
            .get_table(EosDtTableKind::FreeEos, ix, iz)
            .map_err(|_| Decline::Grid)?;
        if t.dense.is_none() {
            return Err(Decline::Grid);
        }
        let g = *self.grid.get_or_init(|| Some(Grid::of(&t)));
        if g != Some(Grid::of(&t)) {
            return Err(Decline::Grid);
        }
        Ok(cell.get_or_init(|| t))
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
        // Load the first table so that the grid is known.
        let (iz0, ix0, _) = *ws.first().ok_or(Decline::Grid)?;
        self.table(iz0, ix0)?;
        let g = self.grid.get().copied().flatten().ok_or(Decline::Grid)?;
        let log_q = log_rho - 2.0 * log_t + 12.0;
        let (iq, q0) =
            locate(log_q, g.q_min, g.dq, usize::MAX).ok_or(Decline::Grid)?;
        let (jt, t0) =
            locate(log_t, g.t_min, g.dt, g.nt).ok_or(Decline::Grid)?;

        // Combined coefficients of the four vertices: [vertex][q*4 + m].
        let mut c = [[0.0_f64; NQ * 4]; 4];
        for &(iz, ix, wt) in ws {
            let t = self.table(iz, ix)?;
            // `Locate_logQ` on this table: the cell must lie inside it.
            if iq >= t.num_log_qs {
                return Err(Decline::Grid);
            }
            let dense = t.dense.as_deref().ok_or(Decline::Grid)?;
            let idx = |i: usize, j: usize| (i - 1) * g.nt + (j - 1);
            let verts: [&EosDtVertex; 4] = [
                dense.get(idx(iq, jt)).ok_or(Decline::Grid)?,
                dense.get(idx(iq + 1, jt)).ok_or(Decline::Grid)?,
                dense.get(idx(iq, jt + 1)).ok_or(Decline::Grid)?,
                dense.get(idx(iq + 1, jt + 1)).ok_or(Decline::Grid)?,
            ];
            for (cv, v) in c.iter_mut().zip(verts) {
                accumulate(cv, &v.coeffs, wt);
            }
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

/// Adds `wt` times the [`RUNS`] of one vertex's coefficients to `cv`, with
/// constant bounds so that the loops unroll and vectorise.
#[inline]
fn accumulate(cv: &mut [f64; NQ * 4], vc: &[f64; 64], wt: f64) {
    const _: () = assert!(RUNS[0].0 == 0 && RUNS[0].1 == 0 && RUNS[0].2 == 12);
    const _: () =
        assert!(RUNS[1].0 == 12 && RUNS[1].1 == 16 && RUNS[1].2 == 24);
    const _: () = assert!(RUNS[2].0 == 36 && RUNS[2].1 == 56 && RUNS[2].2 == 4);
    for i in 0..12 {
        cv[i] += wt * vc[i];
    }
    for i in 0..24 {
        cv[12 + i] += wt * vc[16 + i];
    }
    for i in 0..4 {
        cv[36 + i] += wt * vc[56 + i];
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
