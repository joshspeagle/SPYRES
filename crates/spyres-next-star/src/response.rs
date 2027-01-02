// SPDX-License-Identifier: GPL-3.0-or-later
//! The response corrector of the split composition solve (`#2226`).
//!
//! The coupled burn and mix ([`crate::compose`]) solves the composition at
//! a prediction of the end-of-step `rho`, `T`; the structure solve that
//! follows moves them. Plain splitting hands the structure the network's
//! `eps_nuc` at the solved state and keeps the composition burned at the
//! prediction, so the two disagree on the step's nuclear energy by an
//! amount first order in the prediction's miss. The response corrector
//! removes that first-order term on both sides:
//!
//! - the structure takes the burn's `eps_nuc` with its change along the
//!   burn's backward Euler solution, `d eps / d ln q = d eps / d ln q
//!   |_Y + d eps / dY . dY / d ln q` with `dY / d ln q = (I - dt J)^-1 dt
//!   d f / d ln q` over the species fast on the step (`dt |J_ii|` above
//!   [`ResponseCorrector::fast_rate_above`]; slow ones keep their
//!   abundance), plus the hydrogen change of each mixed region as one body
//!   ([`region_response`], He-4 its mirror);
//! - after the structure solve the burn's end composition moves by the
//!   same response to the solved `ln rho`, `ln T` ([`zone_response`],
//!   region term included).
//!
//! The term neglected in `eps_nuc` is second order in the miss. The whole
//! corrector is not: against the converged coupling, one step of a 1.3 Msun
//! model misses the central hydrogen by about half of the single pass's
//! miss, at the same order in the step (the hydrogen response leaves out
//! the CNO chain), so the estimate below is no bound on the error. The
//! neglected burn
//! energy `sum dm eps (d ln eps)^2 / 2 / sum dm eps` with `d ln eps` the
//! linearized change from the prediction to the solve ([`estimate`]),
//! decides whether a second pass runs: above
//! [`ResponseCorrector::second_pass_above`] the composition is solved again
//! at the solved `rho`, `T` with the first pass's mixing and the structure
//! re-converged; at or below it the pass and its structure solve are
//! skipped and the estimate is the step's splitting error.
//!
//! Every network quantity here is the composition solve's last evaluation
//! per zone, reused: the corrector evaluates no network of its own. The
//! species count `n` is the network's, read from the lengths of the
//! inputs (`#2228`).

use std::sync::{Arc, Mutex};

use crate::block_solve::Factored;
use crate::dense::{lu_factor, lu_solve};

/// Settings of the response corrector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResponseCorrector {
    /// A second pass runs when the estimated neglected burn energy, as a
    /// fraction of the step's nuclear energy ([`estimate`]), exceeds this.
    /// Default infinite (no second pass): the step control of
    /// [`ResponseCorrector::reject_est_above`] keeps the estimate small
    /// instead, at a fraction of the cost (`#2226`).
    pub second_pass_above: f64,
    /// A species follows its balance in the response when `dt |J_ii|`
    /// exceeds this; slower species keep their abundance. Default `0`:
    /// every species, the full backward Euler linearisation, which keeps
    /// `sum_i A_i dY_i = 0` to round-off; a positive cut drops what fast
    /// fuels hand to slow products, so the sum of mass fractions departs
    /// from 1 at first order (`#2226`).
    pub fast_rate_above: f64,
    /// The composition solve's stop with this corrector (default `1e-7`,
    /// in place of the single pass's
    /// [`crate::recipe::StarConfig::compose_stop`]): at `1e-5` the
    /// stopping error dominated the energy mismatch the corrector removes.
    pub compose_stop: f64,
    /// Step control (`#2226`): a try is rejected when its neglected burn
    /// energy, against the gross burning `sum dm |eps|` of the star
    /// ([`estimate_gross`]), exceeds this (default `1e-4`); infinite
    /// turns the step control off.
    pub reject_est_above: f64,
    /// Step control (`#2226`): a try is rejected when the move clips more
    /// than this mass fraction from one cell, fuel the linear move
    /// overshot (default `5e-4`, MESA's `sum_xa_hard_limit` before
    /// silicon burning); infinite turns this test off.
    pub reject_clip_above: f64,
    /// The estimate's order in `dt` for the step control (default `1`,
    /// measured: the order is near 1 at long steps and 2 to 3.5 at short
    /// ones, so `1` never overshoots). The next step, and the retry after
    /// a rejection, is bounded by `0.9 dt (limit / estimate)^(1 / order)`
    /// ([`crate::time::StepHint`]); `0` sets no bound.
    pub est_order: f64,
    /// Regrowth after a cut by the step control (`#2226`, departure from
    /// MESA's `max_timestep_factor`; default `2`, `0` turns it off). In a
    /// 20 Msun run through core carbon burning it took 17% fewer tries
    /// (245 against 294) at a slightly smaller error in log `rho_c`. When
    /// positive, the
    /// step after a try this corrector rejected may grow by up to this
    /// factor per step, within the estimate's own bound, until it is back
    /// at the size of the rejected try; then MESA's growth applies again.
    /// Cuts for any other reason keep MESA's growth.
    pub regrow_factor: f64,
}

impl Default for ResponseCorrector {
    fn default() -> Self {
        Self {
            second_pass_above: f64::INFINITY,
            fast_rate_above: 0.0,
            compose_stop: 1e-7,
            reject_est_above: 1e-4,
            reject_clip_above: 5e-4,
            est_order: 1.0,
            regrow_factor: 2.0,
        }
    }
}

/// What the structure solve reads from the last composition pass.
#[derive(Debug, Clone, Default)]
pub struct BurnRecord {
    /// Per zone: `eps_nuc` (erg g^-1 s^-1) at the last network evaluation,
    /// its `ln rho` and `ln T` partials along the burn's solution
    /// ([`along_solution`]), and the `ln rho`, `ln T` of the evaluation.
    pub eps: Vec<[f64; 5]>,
    /// Per zone: [`region_response`].
    pub region: Vec<[f64; 4]>,
    /// Per zone: the partials of its `eps_nuc` with respect to the
    /// neighbours' `ln rho` (zone above, zone below) and `ln T` (above,
    /// below) ([`shell_slopes`]); empty without `heat`.
    pub near: Vec<[f64; 4]>,
    /// The heat's full linear response over all zones
    /// (`STAR_BURN_ROW_SLOPES=coupled`); `None` with the cells' own
    /// partials.
    pub heat: Option<Arc<HeatResponse>>,
}

/// The linear response of every cell's binding heat to a change of
/// `ln rho` and `ln T` in all cells, mixing between the cells included.
///
/// With the last iterate's composition matrix `A = I - dt J + mixing`, the
/// abundances answer `A dY = dt (df/dln rho v_rho + df/dln T v_T)`, and the
/// heat is `sum_i Q_i (dY_i/dt)_burn - eps_neu`. Its change is taken from
/// the mixing side of the same equation, `J dY + df = (dY + mixing dY) /
/// dt`: in quasi-equilibrium `J dY` and `df` cancel to many digits. Cells
/// burned alone do not answer.
#[derive(Debug)]
pub struct HeatResponse {
    /// The factors of `A`.
    pub factors: Factored,
    /// The burn step of each cell (s).
    pub dt: Vec<f64>,
    /// `d(dY_i/dt)/dln rho` (first `n`) and `/dln T` (last `n`) at fixed
    /// composition (mol g^-1 s^-1; `nz * 2 n`).
    pub rates: Vec<f64>,
    /// Per zone: what the heat's `ln rho`, `ln T` partials at fixed
    /// composition hold beyond `sum_i Q_i rates_i` (erg g^-1 s^-1).
    pub fixed: Vec<[f64; 2]>,
    /// Binding energy of each species (erg mol^-1).
    pub q: Vec<f64>,
    /// `d eps_neu / dY_i` (erg s^-1 mol^-1; `nz * n`).
    pub d_eps_neu_dy: Vec<f64>,
    /// The cells burned alone.
    pub alone: Vec<bool>,
    /// The factor of each cell's heat in the structure, held in the
    /// response (`#2226`); `None` is 1.
    pub share: Option<Vec<f64>>,
}

impl HeatResponse {
    /// The change of every cell's heat (erg g^-1 s^-1) for the changes
    /// `v_rho` of `ln rho` and `v_t` of `ln T` (one per cell). Costs one
    /// back substitution. Non-finite input gives non-finite output.
    ///
    /// # Panics
    /// When a length does not match the zone count.
    #[must_use]
    pub fn apply(&self, v_rho: &[f64], v_t: &[f64]) -> Vec<f64> {
        let (n, nz) = (self.factors.n(), self.dt.len());
        assert!(v_rho.len() == nz && v_t.len() == nz, "shift length");
        let mut r = vec![0.0; nz * n];
        for k in 0..nz {
            let p = &self.rates[2 * n * k..2 * n * (k + 1)];
            for i in 0..n {
                r[k * n + i] =
                    self.dt[k] * (p[i] * v_rho[k] + p[n + i] * v_t[k]);
            }
        }
        let d = self.factors.solve(&r);
        let (lo, up) = self.factors.mixing();
        (0..nz)
            .map(|k| {
                if self.alone[k] {
                    return 0.0;
                }
                let mut e =
                    self.fixed[k][0] * v_rho[k] + self.fixed[k][1] * v_t[k];
                for i in 0..n {
                    let y = d[k * n + i];
                    let mut b = y;
                    if k > 0 {
                        b += lo[k] * (y - d[(k - 1) * n + i]);
                    }
                    if k + 1 < nz {
                        b += up[k] * (y - d[(k + 1) * n + i]);
                    }
                    e += self.q[i] * b / self.dt[k]
                        - self.d_eps_neu_dy[k * n + i] * y;
                }
                self.share.as_ref().map_or(e, |f| f[k] * e)
            })
            .collect()
    }

    /// Each cell's partials with respect to the cell above, itself and the
    /// cell below, `[ln rho, ln T]` ([`shell_slopes`]): what the block
    /// tridiagonal structure matrix can hold of the response.
    #[must_use]
    pub fn near(&self) -> [Vec<[f64; 3]>; 2] {
        let zero = vec![0.0; self.dt.len()];
        [
            shell_slopes(self.dt.len(), |v| self.apply(v, &zero)),
            shell_slopes(self.dt.len(), |v| self.apply(&zero, v)),
        ]
    }
}

/// Colours of [`shell_slopes`]: every `SLOPE_COLOURS`-th cell is shifted
/// at once, so a cell's three columns mix only with the response to cells
/// at least `SLOPE_COLOURS - 1` away.
pub const SLOPE_COLOURS: usize = 5;

/// The part of a linear heat response that a block tridiagonal matrix can
/// hold. `respond(v)` returns the change of every cell's heat for the
/// change `v` of one variable over the cells.
///
/// The own and neighbour terms come from [`SLOPE_COLOURS`] shifts. One
/// uniform shift gives each cell's exact answer to the whole star moving
/// together; what the three terms miss of it goes to the neighbours in
/// proportion to their terms (to the own term where both vanish), so that
/// the row sum is exact. Without it a well-mixed burning shell answers a
/// common change of temperature hundreds of times too strongly.
///
/// Returns per cell `[above, own, below]`.
pub(crate) fn shell_slopes(
    nz: usize,
    respond: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<[f64; 3]> {
    let mut e: Vec<Vec<f64>> = (0..SLOPE_COLOURS)
        .map(|c| {
            let v: Vec<f64> = (0..nz)
                .map(|k| f64::from(u8::from(k % SLOPE_COLOURS == c)))
                .collect();
            respond(&v)
        })
        .collect();
    e.push(respond(&vec![1.0; nz]));
    (0..nz)
        .map(|k| {
            let own = e[k % SLOPE_COLOURS][k];
            let mut above = if k > 0 {
                e[(k - 1) % SLOPE_COLOURS][k]
            } else {
                0.0
            };
            let mut below = if k + 1 < nz {
                e[(k + 1) % SLOPE_COLOURS][k]
            } else {
                0.0
            };
            let missing = e[SLOPE_COLOURS][k] - (above + own + below);
            let (p, q) = (above.abs(), below.abs());
            if p + q > 0.0 {
                above += missing * p / (p + q);
                below += missing * q / (p + q);
                [above, own, below]
            } else {
                [above, own + missing, below]
            }
        })
        .collect()
}

/// A [`BurnRecord`] shared by the composition solve and the structure.
pub type SharedBurn = Arc<Mutex<BurnRecord>>;

/// The composition solve's memory within one try.
#[derive(Debug, Default)]
pub(crate) struct ResponseTry {
    /// Network Jacobian per zone at its last evaluation, column-major
    /// `d(dY_i/dt)/dY_j` (s^-1), `n * n` per zone, zone after zone.
    pub jac: Vec<f64>,
    /// Per zone: `d(dY/dt)/d ln rho`, `d(dY/dt)/d ln T` and `d eps / dY`,
    /// species-wise, `3 n` per zone, zone after zone.
    pub pp: Vec<f64>,
    /// The burn's step per zone (s; `beta dt` in a BDF2 cell, `#2226`)
    /// and predicted `ln rho`, `ln T`.
    pub dt: Vec<f64>,
    pub ln_rho: Vec<f64>,
    pub ln_t: Vec<f64>,
    /// A burn waits for its back substitution.
    pub pending: bool,
    /// The second pass of this try runs.
    pub go: bool,
    /// The second pass was skipped; the structure stage after it reads
    /// and clears this.
    pub skipped: bool,
    /// The last [`estimate`].
    pub estimate: f64,
    /// The first pass's burn measure, returned by a skipped pass.
    pub first_burn: f64,
    /// Structure stages of this try that read a burn (`0` before the
    /// first).
    pub pass: u32,
    /// `STAR_BURN_ROW=compose`: full step length `dt` (s; distinct from
    /// `self.dt` which stores `beta * dt` in BDF2 cells).
    pub burn_row_dt: f64,
    /// `STAR_BURN_ROW=compose`: the per-cell `e_c` actually placed in
    /// `BurnRecord::eps[k][0]` (instantaneous or binding fallback).
    pub burn_row_eps_c: Vec<f64>,
    /// `STAR_BURN_ROW=compose`: per-cell summed `|reaction heat|`
    /// (erg g^-1 s^-1) at compose's last iterate.
    pub burn_row_eps_gross: Vec<f64>,
    /// `STAR_BURN_ROW=compose`: per-cell `eps_neu_total` (erg g^-1 s^-1)
    /// at compose's last iterate.
    pub burn_row_eps_neu: Vec<f64>,
    /// `STAR_BURN_ROW=compose`: max hot-cell relative discrepancy between
    /// instantaneous `m.eps[0]` and binding heat `(B_end - B_start)/dt -
    /// m.eps[3]`.
    pub burn_row_bind_diff: f64,
    /// `STAR_BURN_ROW=compose`: count of cells switched to the binding
    /// heat form on the latest compose sweep.
    pub burn_row_bind_cells: usize,
    /// `STAR_BURN_ROW=compose`: normalized gap metric from the prior round,
    /// used to decide whether rounds `5..=burn_row_max_sweeps` continue.
    pub burn_row_prev_gap: Option<f64>,
    /// `STAR_BURN_ROW_TRACE_MODEL`: snapshot of `h1`, zone position
    /// (`inside`/`edge`/`outside`), and accumulated per-round trace entries
    /// (empty unless `burn_row_trace_model` matches this step).
    pub burn_row_trace_model: Option<u64>,
    pub burn_row_trace_h1: Vec<f64>,
    pub burn_row_trace_pos: Vec<&'static str>,
    pub burn_row_trace_log: Vec<String>,
}

/// Which of the `n` species are fast on the step: `dt |J_ii| > cut`.
fn fast_species(dt: f64, cut: f64, jac: &[f64], n: usize) -> Vec<bool> {
    (0..n).map(|i| dt * jac[i * n + i].abs() > cut).collect()
}

/// `I - dt J` over the fast species (identity rows and columns for the
/// slow ones), column-major `n x n`, `n = fast.len()`.
fn fast_block(dt: f64, fast: &[bool], jac: &[f64]) -> Vec<f64> {
    let n = fast.len();
    let mut m = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            if fast[i] && fast[j] {
                m[j * n + i] = -dt * jac[j * n + i];
            }
        }
        m[j * n + j] += 1.0;
    }
    m
}

/// `d eps / d ln q` along the burn's backward Euler solution, `Y = Y0 +
/// dt f(Y, q)` (mixing left out): `fixed + d eps / dY . (I - dt J)^-1 dt
/// df / d ln q` over the fast species. `fixed` is the partial at fixed
/// composition, `df` the species' `d(dY/dt)/d ln q` (its length is the
/// species count); a singular block returns `fixed`.
#[must_use]
pub fn along_solution(
    dt: f64,
    cut: f64,
    jac: &[f64],
    df: &[f64],
    d_eps_dy: &[f64],
    fixed: f64,
) -> f64 {
    let n = df.len();
    let fast = fast_species(dt, cut, jac, n);
    let mut m = fast_block(dt, &fast, jac);
    let mut piv = vec![0usize; n];
    if lu_factor(&mut m, n, &mut piv).is_err() {
        return fixed;
    }
    let mut z: Vec<f64> = (0..n)
        .map(|i| if fast[i] { dt * df[i] } else { 0.0 })
        .collect();
    lu_solve(&m, n, &piv, &mut z);
    fixed + (0..n).map(|i| d_eps_dy[i] * z[i]).sum::<f64>()
}

/// `d eps_bind / d ln q` along the burn's backward Euler solution
/// (`eps_bind = sum_i Q_i (Y - Y0) / dt - eps_neu`), keeping all slow-species
/// `Q_i * df_i` terms and `-d(eps_neu)/d(ln q)|_Y` when `eps_neu != 0`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn along_bind_solution(
    dt: f64,
    cut: f64,
    jac: &[f64],
    df: &[f64],
    q_per_mol: &[f64],
    d_eps_neu_dy: &[f64],
    eps_neu: f64,
    d_eps_inst_d_lnq: f64,
) -> f64 {
    let n = df.len();
    if !(dt.is_finite() && dt > 0.0)
        || n == 0
        || q_per_mol.len() != n
        || d_eps_neu_dy.len() != n
    {
        return d_eps_inst_d_lnq;
    }
    let fast = fast_species(dt, cut, jac, n);
    let mut m = fast_block(dt, &fast, jac);
    let mut piv = vec![0usize; n];
    if lu_factor(&mut m, n, &mut piv).is_err() {
        return d_eps_inst_d_lnq;
    }
    let mut v: Vec<f64> = df.to_vec();
    lu_solve(&m, n, &piv, &mut v);
    if eps_neu == 0.0 {
        (0..n).map(|i| q_per_mol[i] * v[i]).sum::<f64>()
    } else {
        let fast_corr: f64 = (0..n)
            .filter(|&i| fast[i])
            .map(|i| q_per_mol[i] * (v[i] - df[i]))
            .sum();
        let neu_corr: f64 =
            dt * (0..n).map(|i| d_eps_neu_dy[i] * v[i]).sum::<f64>();
        d_eps_inst_d_lnq + fast_corr - neu_corr
    }
}

/// Inverse of a column-major `n x n` matrix, `None` when singular.
fn inverse(m: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut lu = m.to_vec();
    let mut piv = vec![0usize; n];
    lu_factor(&mut lu, n, &mut piv).ok()?;
    let mut inv = vec![0.0; n * n];
    let mut e = vec![0.0; n];
    for j in 0..n {
        e.fill(0.0);
        e[j] = 1.0;
        lu_solve(&lu, n, &piv, &mut e);
        inv[j * n..(j + 1) * n].copy_from_slice(&e);
    }
    Some(inv)
}

/// The change of a zone's molar abundances (mol g^-1) along the burn's
/// backward Euler response to `d ln rho`, `d ln T`, over the fast species
/// (`jac` `n x n`, `pp` `3 n`, one zone's part of [`ResponseTry`]);
/// `None` when the block is singular.
#[must_use]
pub fn zone_response(
    dt: f64,
    cut: f64,
    jac: &[f64],
    pp: &[f64],
    d_ln_rho: f64,
    d_ln_t: f64,
) -> Option<Vec<f64>> {
    let n = pp.len() / 3;
    let fast = fast_species(dt, cut, jac, n);
    let mut rhs = vec![0.0; n];
    for i in (0..n).filter(|&i| fast[i]) {
        rhs[i] = dt * (pp[i] * d_ln_rho + pp[n + i] * d_ln_t);
    }
    #[allow(clippy::float_cmp)]
    if rhs.iter().all(|&v| v == 0.0) {
        return Some(vec![0.0; n]);
    }
    let inv = inverse(&fast_block(dt, &fast, jac), n)?;
    let mut out = vec![0.0; n];
    for j in 0..n {
        for i in 0..n {
            out[i] += inv[j * n + i] * rhs[j];
        }
    }
    Some(out)
}

/// Per cell `[w_t, w_r, c, region]`: the h1 response of the cell's mixed
/// region to `ln T`, `ln rho` of each of its cells (`dY_h1 = sum_j w_j d
/// ln q_j` over the region) and `c = d eps / dY_h1 - (1/4) d eps / dY_he4`
/// (He-4 the mirror of h1). Regions are maximal runs of cells joined by
/// mixed faces (`a_k > 0`, `a` per face, `nz + 1`); an unmixed cell is its
/// own region. In a region of mass `M`, backward Euler with complete
/// mixing gives `dY_h1 = dt sum_j dm_j (d f_h1 / d ln q)_j d ln q_j / (M
/// (1 - dt <J>))`, `<J>` the mass mean of `d f_h1 / dY_h1`. `jac` and
/// `pp` are per zone as in [`ResponseTry`] for `n` species, `h1` and
/// `he4` the species indices. `dt` is the burn's step per cell (s); a
/// region whose cells burn over different steps (BDF2 and backward-Euler
/// cells, `#2226`) takes `dY_h1 = sum_j dt_j dm_j (d f_h1 / d ln q)_j d ln
/// q_j / (M - sum_j dt_j dm_j J_j)`.
#[must_use]
pub fn region_response(
    (n, h1, he4): (usize, usize, usize),
    jac: &[f64],
    pp: &[f64],
    dm: &[f64],
    a: &[f64],
    dt: &[f64],
) -> Vec<[f64; 4]> {
    let nz = dm.len();
    let per: Vec<[f64; 4]> = (0..nz)
        .map(|k| {
            let (jk, pk) = (&jac[k * n * n..], &pp[k * 3 * n..]);
            [
                pk[n + h1],
                pk[h1],
                jk[h1 * n + h1],
                pk[2 * n + h1] - 0.25 * pk[2 * n + he4],
            ]
        })
        .collect();
    let mut out = vec![[0.0; 4]; nz];
    let mut start = 0;
    let mut region = 0.0;
    while start < nz {
        let mut end = start + 1;
        while end < nz && a[end] > 0.0 {
            end += 1;
        }
        let m: f64 = dm[start..end].iter().sum();
        #[allow(clippy::float_cmp)]
        let uniform = dt[start..end].iter().all(|v| *v == dt[start]);
        let den = if uniform {
            let jbar: f64 =
                (start..end).map(|k| dm[k] * per[k][2]).sum::<f64>() / m;
            m * (1.0 - dt[start] * jbar)
        } else {
            m - (start..end).map(|k| dt[k] * dm[k] * per[k][2]).sum::<f64>()
        };
        for k in start..end {
            out[k] = [
                dt[k] * dm[k] * per[k][0] / den,
                dt[k] * dm[k] * per[k][1] / den,
                per[k][3],
                region,
            ];
        }
        region += 1.0;
        start = end;
    }
    out
}

/// The h1 change of each cell's region, `S_R = sum_j w_j (ln q_j - ln
/// q_j,pred)` ([`region_response`] records), from the burn's predicted
/// `ln rho`, `ln T` to `ln_rho`, `ln_t`.
#[must_use]
pub fn region_h1_change(
    resp: &[[f64; 4]],
    ln_rho: &[f64],
    ln_t: &[f64],
    pred_rho: impl Fn(usize) -> f64,
    pred_t: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let nz = resp.len();
    let mut out = vec![0.0; nz];
    let mut start = 0;
    while start < nz {
        let mut end = start + 1;
        #[allow(clippy::float_cmp)]
        while end < nz && resp[end][3] == resp[start][3] {
            end += 1;
        }
        let s: f64 = (start..end)
            .map(|j| {
                resp[j][0] * (ln_t[j] - pred_t(j))
                    + resp[j][1] * (ln_rho[j] - pred_rho(j))
            })
            .sum();
        for v in &mut out[start..end] {
            *v = s;
        }
        start = end;
    }
    out
}

/// The structure's `eps_nuc` (erg g^-1 s^-1) and its `ln rho`, `ln T`
/// partials at `ln_rho`, `ln_t` from `rec`: the burn's value, its
/// first-order change along the burn's solution, and the region term in
/// the value only. With [`BurnRecord::heat`] the value's change is the
/// full linear response; the slices take the own partials, and the energy
/// row adds the rest. Leaves the slices alone and returns `false` when the
/// record is not for this mesh.
pub fn structure_eps(
    rec: &BurnRecord,
    ln_rho: &[f64],
    ln_t: &[f64],
    val: &mut [f64],
    d_ln_rho: &mut [f64],
    d_ln_t: &mut [f64],
) -> bool {
    let nz = val.len();
    if rec.eps.len() != nz || rec.region.len() != nz {
        return false;
    }
    for (k, b) in rec.eps.iter().enumerate() {
        let dr = ln_rho[k] - b[3];
        let dt = ln_t[k] - b[4];
        val[k] = b[0] + b[1] * dr + b[2] * dt;
        d_ln_rho[k] = b[1];
        d_ln_t[k] = b[2];
    }
    let s = region_h1_change(
        &rec.region,
        ln_rho,
        ln_t,
        |j| rec.eps[j][3],
        |j| rec.eps[j][4],
    );
    for k in 0..nz {
        val[k] += rec.region[k][2] * s[k];
    }
    if let Some(heat) = &rec.heat {
        let shift = |x: &[f64], at: usize| -> Vec<f64> {
            x.iter().zip(&rec.eps).map(|(x, b)| x - b[at]).collect()
        };
        let e = heat.apply(&shift(ln_rho, 3), &shift(ln_t, 4));
        for ((v, b), e) in val.iter_mut().zip(&rec.eps).zip(e) {
            *v = b[0] + e;
        }
    }
    true
}

/// Relative gap tolerance for `STAR_BURN_ROW=compose`: the summed energy
/// and each cell's weighted share must satisfy `BURN_ROW_GAP_TOL`.
pub const BURN_ROW_GAP_TOL: f64 = 0.01;

/// Default L1 sum tolerance for `STAR_BURN_ROW=compose`
/// (`STAR_BURN_ROW_L1_TOL`): `sum_k dm_k |e_s[k] - e_c[k]| <=
/// BURN_ROW_L1_TOL * sum_j dm_j |e_c[j]| + sum_round`.
pub const BURN_ROW_L1_TOL: f64 = 0.003;

/// Threshold on `max |e_inst - e_bind| / max(|e_bind|, |e_inst|, 1e-30)`
/// across hot cells above which `STAR_BURN_ROW=compose` enables the
/// binding-energy heat fallback rule.
pub const BURN_ROW_BIND_SWITCH_REL: f64 = 1e-3;

/// Per-cell rule for switching to the binding-energy heat form once
/// [`BURN_ROW_BIND_SWITCH_REL`] is exceeded: summed `|reaction heat|`
/// must exceed `BURN_ROW_BIND_CELL_RATIO * |net heat|`.
pub const BURN_ROW_BIND_CELL_RATIO: f64 = 1e3;

/// Result of the `STAR_BURN_ROW=compose` consistency check between the
/// heat used by the structure solve (`e_s`) and compose's released heat
/// (`e_c`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnRowCheck {
    /// True when the summed heat, every cell's weighted-share heat gap,
    /// and the total L1 heat gap are all within tolerance.
    pub ok: bool,
    /// True when the summed heat met `sum_tol`.
    pub sum_ok: bool,
    /// True when every cell met the weighted-share rule `cell_tol`.
    pub cell_ok: bool,
    /// True when the total L1 heat gap met `l1_tol`.
    pub l1_ok: bool,
    /// `sum dm (e_s - e_c)` (erg g^-1 * g = erg s^-1).
    pub sum_gap: f64,
    /// `sum dm e_c` (erg s^-1).
    pub sum_c: f64,
    /// `sum dm |e_s - e_c|` (erg s^-1): the total L1 heat gap across all
    /// cells.
    pub l1_gap: f64,
    /// `sum dm |e_c|` (erg s^-1): normalization for the weighted-share
    /// cell rule and the L1 sum limit.
    pub sum_abs_c: f64,
    /// Floating-point rounding allowance for the summed and L1 checks
    /// (`1e-12 * max(sum dm max(|e_c|, eps_gross), 1e-30)`).
    pub sum_round: f64,
    /// Worst dimensionless gap among the summed check
    /// (`|sum_gap| / |sum_c|`) and the worst cell's weighted heat share
    /// (`|e_s[k] - e_c[k]| * dm_k / sum_abs_c`).
    pub worst_gap_rel: f64,
    /// Weighted heat share `|e_s[k] - e_c[k]| * dm_k / sum_abs_c` of
    /// `worst_cell`.
    pub worst_cell_share: f64,
    /// Unweighted relative gap `|e_s[k] - e_c[k]| / max(|e_c[k]|, 1e-30)`
    /// of `worst_cell` (diagnostic only).
    pub worst_cell_rel: f64,
    /// Zone index of the cell with the largest weighted heat share.
    pub worst_cell: usize,
}

/// Decides which cells switch from instantaneous `m.eps[0]` to the
/// binding-energy heat form `(B_end - B_start)/dt - m.eps[3]` under
/// `STAR_BURN_ROW=compose`:
///
/// 1. Over hot burning cells (`T >= 1e8 K` and
///    `dm_k max(|e_inst|, |e_bind|) > 1e-8 * sum dm max(|e_inst|, |e_bind|)`),
///    measure `max |e_inst - e_bind| / max(|e_bind|, |e_inst|, 1e-30)`.
/// 2. If that exceeds [`BURN_ROW_BIND_SWITCH_REL`], switch every cell
///    where `eps_gross > BURN_ROW_BIND_CELL_RATIO * |e_inst|`.
///
/// Returns `(use_bind, max_hot_rel_diff, switched_count)`.
#[must_use]
pub fn bind_heat_decision(
    eps_inst: &[f64],
    eps_bind: &[f64],
    eps_gross: &[f64],
    dm: &[f64],
    ln_t: &[f64],
) -> (Vec<bool>, f64, usize) {
    let nz = eps_inst.len();
    let ln_t_hot = 8.0 * crate::consts::LN10;
    let total_abs: f64 = (0..nz)
        .map(|k| dm[k] * eps_inst[k].abs().max(eps_bind[k].abs()))
        .sum();
    let hot_cut = 1e-8 * total_abs;
    let mut max_diff = 0.0_f64;
    for k in 0..nz {
        let mag = eps_inst[k].abs().max(eps_bind[k].abs());
        if ln_t[k] >= ln_t_hot && dm[k] * mag > hot_cut && mag > 0.0 {
            let rel = (eps_inst[k] - eps_bind[k]).abs() / mag.max(1e-30);
            if rel.is_nan() || rel > max_diff {
                max_diff = if rel.is_nan() { f64::INFINITY } else { rel };
            }
        }
    }
    let mut use_bind = vec![false; nz];
    let mut count = 0usize;
    if max_diff > BURN_ROW_BIND_SWITCH_REL {
        for k in 0..nz {
            if eps_gross[k] > BURN_ROW_BIND_CELL_RATIO * eps_inst[k].abs() {
                use_bind[k] = true;
                count += 1;
            }
        }
    }
    (use_bind, max_diff, count)
}

/// Checks whether the structure's heat `e_s` matches compose's heat `e_c`
/// using:
///
/// 1. Summed rule (fixed at `sum_tol = 0.01`):
///    `|sum_k dm_k (e_s[k] - e_c[k])| <= sum_tol * |sum_k dm_k e_c[k]| + round`.
/// 2. Weighted-share per-cell rule (`cell_tol`, default `0.01`, configurable
///    via `STAR_BURN_ROW_CELL_TOL`):
///    `dm_k |e_s[k] - e_c[k]| <= cell_tol * E_tot + round_k`,
///    where `E_tot = sum_j dm_j |e_c[j]|` and
///    `round_k = 1e-12 * dm_k * max(|e_c[k]|, eps_gross[k], 1e-30)`.
/// 3. Total L1 sum rule (`l1_tol`, default `0.003` = `0.3%`, configurable
///    via `STAR_BURN_ROW_L1_TOL`):
///    `sum_k dm_k |e_s[k] - e_c[k]| <= l1_tol * E_tot + sum_round`.
///    Without rule (3), up to `N` incoherent cells with alternating signs
///    cancelling in `sum_gap` could leave an unseen L1 error up to
///    `N * cell_tol * E_tot + sum round_k`. Rule (3) caps total unseen L1
///    error directly at `l1_tol * E_tot + sum_round`.
#[must_use]
pub fn burn_row_consistent(
    e_s: &[f64],
    e_c: &[f64],
    eps_gross: &[f64],
    dm: &[f64],
    sum_tol: f64,
    cell_tol: f64,
    l1_tol: f64,
) -> BurnRowCheck {
    let nz = e_c.len();
    let mut sum_s = 0.0_f64;
    let mut sum_c = 0.0_f64;
    let mut sum_abs_c = 0.0_f64;
    let mut l1_gap = 0.0_f64;
    let mut sum_round_base = 0.0_f64;
    for k in 0..nz {
        sum_s += dm[k] * e_s[k];
        sum_c += dm[k] * e_c[k];
        sum_abs_c += dm[k] * e_c[k].abs();
        l1_gap += dm[k] * (e_s[k] - e_c[k]).abs();
        let g = eps_gross.get(k).copied().unwrap_or(0.0);
        sum_round_base += dm[k] * e_c[k].abs().max(g).max(1e-30);
    }
    let sum_gap = sum_s - sum_c;
    let sum_round = 1e-12 * sum_round_base;
    let sum_ok = sum_gap.is_finite()
        && sum_c.is_finite()
        && sum_gap.abs() <= sum_tol * sum_c.abs() + sum_round;
    let l1_ok = l1_gap.is_finite()
        && sum_abs_c.is_finite()
        && l1_gap <= l1_tol * sum_abs_c + sum_round;
    let sum_rel = if !sum_gap.is_finite() || !sum_c.is_finite() {
        f64::INFINITY
    } else if sum_c.abs() > 0.0 {
        sum_gap.abs() / sum_c.abs().max(1e-30)
    } else if sum_gap.abs() > sum_round {
        f64::INFINITY
    } else {
        0.0
    };
    let mut worst_cell = 0usize;
    let mut worst_cell_share = -1.0_f64;
    let mut worst_cell_rel = 0.0_f64;
    let mut cell_ok = true;
    for k in 0..nz {
        let g = eps_gross.get(k).copied().unwrap_or(0.0);
        let round_u = 1e-12 * e_c[k].abs().max(g).max(1e-30);
        let round_k = dm[k] * round_u;
        let gap = (e_s[k] - e_c[k]).abs();
        let cell_gap_e = dm[k] * gap;
        let ok = cell_gap_e.is_finite()
            && sum_abs_c.is_finite()
            && cell_gap_e <= cell_tol * sum_abs_c + round_k;
        let share = if !cell_gap_e.is_finite() || !sum_abs_c.is_finite() {
            f64::INFINITY
        } else if sum_abs_c > 0.0 {
            cell_gap_e / sum_abs_c
        } else if cell_gap_e > round_k {
            f64::INFINITY
        } else {
            0.0
        };
        let rel = if !gap.is_finite() {
            f64::INFINITY
        } else if e_c[k].abs() > 0.0 {
            gap / e_c[k].abs().max(1e-30)
        } else if gap > round_u {
            f64::INFINITY
        } else {
            0.0
        };
        if share > worst_cell_share {
            worst_cell_share = share;
            worst_cell_rel = rel;
            worst_cell = k;
        }
        if !ok {
            cell_ok = false;
        }
    }
    if nz == 0 {
        worst_cell_share = 0.0;
    }
    let worst_gap_rel = sum_rel.max(worst_cell_share);
    BurnRowCheck {
        ok: sum_ok && cell_ok && l1_ok,
        sum_ok,
        cell_ok,
        l1_ok,
        sum_gap,
        sum_c,
        l1_gap,
        sum_abs_c,
        sum_round,
        worst_gap_rel,
        worst_cell_share,
        worst_cell_rel,
        worst_cell,
    }
}

/// The neglected second-order burn energy, as a fraction of the step's
/// nuclear energy: `sum dm eps (d ln eps)^2 / 2 / sum dm eps` over cells
/// with `eps > 0`, `d ln eps` the linearized change of the record's
/// `eps` from its `ln rho`, `ln T` to `ln_rho`, `ln_t`.
#[must_use]
pub fn estimate(
    rec: &[[f64; 5]],
    dm: &[f64],
    ln_rho: &[f64],
    ln_t: &[f64],
) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for k in 0..rec.len() {
        let [e, er, et, lr, lt] = rec[k];
        if e > 0.0 {
            let d = (er * (ln_rho[k] - lr) + et * (ln_t[k] - lt)) / e;
            num += dm[k] * e * d * d * 0.5;
            den += dm[k] * e;
        }
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// [`estimate`]'s neglected energy rate against the gross burning of the
/// whole star, `sum dm eps (d ln eps)^2 / 2` over cells with `eps > 0`
/// divided by `sum dm |eps|` over all cells (`#2226`). Unlike the net
/// release, the gross burning does not vanish where production and
/// losses cancel, so the ratio stays a measure of the step's error there.
#[must_use]
pub fn estimate_gross(
    rec: &[[f64; 5]],
    dm: &[f64],
    ln_rho: &[f64],
    ln_t: &[f64],
) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for k in 0..rec.len() {
        let [e, er, et, lr, lt] = rec[k];
        den += dm[k] * e.abs();
        if e > 0.0 {
            let d = (er * (ln_rho[k] - lr) + et * (ln_t[k] - lt)) / e;
            num += dm[k] * e * d * d * 0.5;
        }
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `#2226`: [`estimate_gross`] divides the neglected energy of the
    /// burning cells by the gross burning of every cell, so a cell with
    /// losses lowers it where [`estimate`] ignores the cell; values exact
    /// in binary.
    #[test]
    fn the_gross_estimate_counts_losses_in_the_denominator() {
        // Cell 0 burns at eps 2 with d eps / d ln T = 4 and moved 0.125
        // in ln T (d ln eps = 0.25); cell 1 loses 6 and did not move.
        let rec = [[2.0, 0.0, 4.0, 0.0, 0.0], [-6.0, 0.0, 1.0, 0.0, 0.0]];
        let (dm, ln_rho, ln_t) = ([1.0, 1.0], [0.0, 0.0], [0.125, 0.0]);
        assert_eq!(estimate(&rec, &dm, &ln_rho, &ln_t), 0.03125);
        assert_eq!(estimate_gross(&rec, &dm, &ln_rho, &ln_t), 0.007_812_5);
        let quiet = [[0.0; 5], [0.0; 5]];
        assert_eq!(estimate_gross(&quiet, &dm, &ln_rho, &ln_t), 0.0);
    }

    /// Species in the test blocks (two take part in the chain).
    const N: usize = 8;

    /// Rate `l = 1e-3 (1 + 4 s + 8 s^2)` of [`chain`] at `s = ln T` and
    /// its derivative.
    fn rate(s: f64) -> (f64, f64) {
        (
            1e-3 * (1.0 + 4.0 * s + 8.0 * s * s),
            1e-3 * (4.0 + 16.0 * s),
        )
    }

    /// A two-species chain `Y0 -> Y1` at rate `l(ln T)` ([`rate`]), `Y1`
    /// destroyed at `m Y1`: Jacobian, partials and `eps = q0 l Y0 + q1 m
    /// Y1`.
    #[allow(clippy::many_single_char_names)]
    fn chain(y: [f64; 2], ln_t: f64) -> ([f64; N * N], [f64; 3 * N], f64) {
        let (m, q0, q1) = (50.0, 2.0, 3.0);
        let (l, dl) = rate(ln_t);
        let mut jac = [0.0; N * N];
        jac[0] = -l; // d f0 / d Y0
        jac[1] = l; // d f1 / d Y0
        jac[N + 1] = -m; // d f1 / d Y1
        let mut pp = [0.0; 3 * N];
        pp[N] = -dl * y[0];
        pp[N + 1] = dl * y[0];
        pp[2 * N] = q0 * l;
        pp[2 * N + 1] = q1 * m;
        (jac, pp, q0 * l * y[0] + q1 * m * y[1])
    }

    /// Backward Euler `Y = Y0 + dt f(Y)` of [`chain`], solved exactly.
    fn burn(y0: [f64; 2], dt: f64, ln_t: f64) -> [f64; 2] {
        let l = rate(ln_t).0;
        let a = y0[0] / (1.0 + dt * l);
        [a, (y0[1] + dt * l * a) / (1.0 + dt * 50.0)]
    }

    #[test]
    fn the_zone_response_matches_the_derivative_of_the_exact_burn() {
        // Both species fast (dt l = 1, dt m = 50 at cut 0.5): the linear
        // response is the derivative of the exact backward Euler solution,
        // to second order in the step of ln T.
        let (y0, dt, lt) = ([0.7, 0.0], 1e3, 0.0);
        let y = burn(y0, dt, lt);
        let (jac, pp, _) = chain(y, lt);
        let h = 1e-5;
        let (yp, ym) = (burn(y0, dt, lt + h), burn(y0, dt, lt - h));
        let d = zone_response(dt, 0.5, &jac, &pp, 0.0, h).expect("regular");
        for i in 0..2 {
            let fd = (yp[i] - ym[i]) / 2.0;
            assert!(
                (d[i] - fd).abs() <= 1e-8 * fd.abs(),
                "species {i}: response {} against {fd}",
                d[i]
            );
        }
        assert!(d[2..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn the_eps_partial_along_the_solution_matches_the_exact_burn() {
        let (y0, dt, lt) = ([0.7, 0.0], 1e3, 0.0);
        let y = burn(y0, dt, lt);
        let (jac, pp, _) = chain(y, lt);
        let h = 1e-5;
        let eps = |t: f64| chain(burn(y0, dt, t), t).2;
        let fd = (eps(lt + h) - eps(lt - h)) / (2.0 * h);
        let fixed = 4.0 * 2.0 * 1e-3 * y[0];
        let got =
            along_solution(dt, 0.5, &jac, &pp[N..2 * N], &pp[2 * N..], fixed);
        assert!((got - fd).abs() <= 1e-8 * fd.abs(), "{got} against {fd}");
    }

    #[test]
    fn slow_species_keep_their_abundance_in_the_response() {
        // dt l = 1e-3 under the cut of 10: Y0 slow, Y1 fast.
        let (y0, dt, lt) = ([0.7, 0.0], 1.0, 0.0);
        let y = burn(y0, dt, lt);
        let (jac, pp, _) = chain(y, lt);
        let d = zone_response(dt, 10.0, &jac, &pp, 0.0, 1e-3).expect("ok");
        assert_eq!(d[0], 0.0);
        assert!(d[1] > 0.0);
    }

    #[test]
    fn the_estimate_is_half_the_mean_square_of_the_linearized_change() {
        let rec = [[2.0, 0.0, 4.0, 0.0, 0.0], [-1.0, 0.0, 9.0, 0.0, 0.0]];
        let e = estimate(&rec, &[1.0, 5.0], &[0.0, 0.0], &[0.01, 0.01]);
        // Only the burning cell: d = 4 * 0.01 / 2 = 0.02.
        assert!((e - 0.5 * 0.02 * 0.02).abs() < 1e-18, "{e}");
    }

    #[test]
    fn burn_row_bind_response_matches_fd_of_implicit_compose() {
        // Implicit derivative of e_bind(T) = q.(Y*(T)-Y0)/dt - eps_neu(Y*(T))
        // through along_solution matches central FD of the exact backward
        // Euler solution Y*(T).
        let (y0, dt, lt) = ([0.7, 0.0], 1e3, 0.0);
        let (q0, q1, m) = (10.0, 6.0, 50.0);
        let e_bind = |t: f64| {
            let y = burn(y0, dt, t);
            let b_diff = q0 * (y[0] - y0[0]) + q1 * (y[1] - y0[1]);
            let neu = 0.5 * m * y[1];
            b_diff / dt - neu
        };
        let y = burn(y0, dt, lt);
        let (jac, pp, _) = chain(y, lt);
        let mut d_bind_dy = [0.0; N];
        d_bind_dy[0] = q0 / dt;
        d_bind_dy[1] = q1 / dt - 0.5 * m;
        let got = along_solution(dt, 0.0, &jac, &pp[N..2 * N], &d_bind_dy, 0.0);
        let h = 1e-5;
        let fd = (e_bind(lt + h) - e_bind(lt - h)) / (2.0 * h);
        assert!(
            (got - fd).abs() <= 1e-8 * fd.abs(),
            "bind response {got} against FD {fd}"
        );
    }

    #[test]
    fn binding_fallback_switches_only_when_rxn_exceeds_1000x_net() {
        let ln_t_hot = 9.0 * crate::consts::LN10;
        let ln_t_cool = 7.0 * crate::consts::LN10;
        let dm = [1.0, 1.0, 1.0];
        // Case 1: hot diff <= 1e-3 -> nothing switches even if gross > 1e3*|net|.
        let (u0, d0, c0) = bind_heat_decision(
            &[1e10, 1e10, 1e10],
            &[1.0005e10, 1e10, 1e10],
            &[1e15, 1e15, 1e15],
            &dm,
            &[ln_t_hot, ln_t_hot, ln_t_hot],
        );
        assert_eq!(c0, 0);
        assert!(u0.iter().all(|&b| !b));
        assert!(d0 < 1e-3);

        // Case 2: hot diff > 1e-3 -> only cells with gross > 1e3 * |net| switch.
        let (u1, d1, c1) = bind_heat_decision(
            &[1e10, 1e10, 1e10],
            &[1.02e10, 1e10, 1.5e10],
            &[2e13, 5e12, 1e15], // cell 0: 2e3x (>1e3), cell 1: 500x, cell 2: cool but 1e5x
            &dm,
            &[ln_t_hot, ln_t_hot, ln_t_cool],
        );
        assert!(d1 > 1e-2);
        assert_eq!(u1, vec![true, false, true]);
        assert_eq!(c1, 2);
    }

    #[test]
    fn burn_row_consistency_guard_checks_sum_and_worst_cell() {
        let dm = [1.0, 1.0];
        // Sum cancels to 0, each cell has weighted share 0.025 (unweighted
        // relative gap 0.05) -> fails at cell_tol = 0.01, passes at 0.1.
        let bad = burn_row_consistent(
            &[1.05e10, -1.05e10],
            &[1.0e10, -1.0e10],
            &[1.0e10, 1.0e10],
            &dm,
            BURN_ROW_GAP_TOL,
            BURN_ROW_GAP_TOL,
            BURN_ROW_L1_TOL,
        );
        assert!(!bad.ok);
        assert!(bad.sum_ok);
        assert!(!bad.cell_ok);
        assert!(!bad.l1_ok);
        assert!(bad.sum_gap.abs() < 1e-6);
        assert!((bad.worst_cell_share - 0.025).abs() < 1e-12);
        assert!((bad.worst_gap_rel - 0.025).abs() < 1e-12);
        assert!(bad.worst_cell_rel > 0.049);

        let loose_cell = burn_row_consistent(
            &[1.05e10, -1.05e10],
            &[1.0e10, -1.0e10],
            &[1.0e10, 1.0e10],
            &dm,
            BURN_ROW_GAP_TOL,
            0.1,
            0.1,
        );
        assert!(loose_cell.ok);

        // Summed 2% error fails even when cell_tol = 0.1 and l1_tol = 0.1.
        let bad_sum = burn_row_consistent(
            &[1.02e10, 1.02e10],
            &[1.0e10, 1.0e10],
            &[1.0e10, 1.0e10],
            &dm,
            BURN_ROW_GAP_TOL,
            0.1,
            0.1,
        );
        assert!(!bad_sum.ok);
        assert!(!bad_sum.sum_ok);
        assert!(bad_sum.cell_ok);
        assert!(bad_sum.l1_ok);

        // Sum and cell pass, but L1 = 0.0045 > 0.003 -> caught by l1_ok.
        let bad_l1 = burn_row_consistent(
            &[1.005e10, 0.996e10],
            &[1.0e10, 1.0e10],
            &[1.0e10, 1.0e10],
            &dm,
            BURN_ROW_GAP_TOL,
            BURN_ROW_GAP_TOL,
            BURN_ROW_L1_TOL,
        );
        assert!(!bad_l1.ok);
        assert!(bad_l1.sum_ok);
        assert!(bad_l1.cell_ok);
        assert!(!bad_l1.l1_ok);

        // Sum, weighted share, and L1 all within tolerance -> ok.
        let good = burn_row_consistent(
            &[1.0005e10, 0.9996e10],
            &[1.0e10, 1.0e10],
            &[1.0e10, 1.0e10],
            &dm,
            BURN_ROW_GAP_TOL,
            BURN_ROW_GAP_TOL,
            BURN_ROW_L1_TOL,
        );
        assert!(good.ok);
        assert!(good.worst_gap_rel < BURN_ROW_GAP_TOL);
    }

    #[test]
    fn burn_row_weighted_cell_rule_ignores_tiny_share_and_catches_dominant() {
        // Cell 0 carries a huge relative gap (~1e4) but only ~1e-4 of the
        // star's total |eps| * dm -> must NOT trigger a retry.
        let tiny = burn_row_consistent(
            &[1.0e10, 1.0e14],
            &[1.0e6, 1.0e14],
            &[1.0e10, 1.0e14],
            &[1.0, 1.0],
            BURN_ROW_GAP_TOL,
            BURN_ROW_GAP_TOL,
            BURN_ROW_L1_TOL,
        );
        assert!(tiny.ok);
        assert!(tiny.sum_ok);
        assert!(tiny.cell_ok);
        assert!(tiny.l1_ok);
        assert_eq!(tiny.worst_cell, 0);
        assert!(tiny.worst_cell_share < 1e-3);
        assert!(tiny.worst_cell_rel > 1e3);

        // Dominant cells with cancelling signed sum (sum_gap = 0) and
        // individual weighted share 0.015 > 0.01 -> MUST trigger a retry.
        let dom = burn_row_consistent(
            &[1.03e14, -1.03e14],
            &[1.0e14, -1.0e14],
            &[1.0e14, 1.0e14],
            &[1.0, 1.0],
            BURN_ROW_GAP_TOL,
            BURN_ROW_GAP_TOL,
            BURN_ROW_L1_TOL,
        );
        assert!(!dom.ok);
        assert!(dom.sum_ok);
        assert!(!dom.cell_ok);
        assert!(!dom.l1_ok);
        assert!(dom.sum_gap.abs() < 1.0);
        assert!((dom.worst_cell_share - 0.015).abs() < 1e-12);
    }

    #[test]
    fn burn_row_consistent_sum_round_scales_with_cell_mass_for_nonburning_envelope(
    ) {
        let nonburn = burn_row_consistent(
            &[1.0e-59],
            &[1.0e-78],
            &[0.0],
            &[1.0e22],
            BURN_ROW_GAP_TOL,
            BURN_ROW_GAP_TOL,
            BURN_ROW_L1_TOL,
        );
        assert!(
            nonburn.ok,
            "non-burning envelope noise must pass: {nonburn:?}"
        );
        assert!(nonburn.sum_ok && nonburn.cell_ok && nonburn.l1_ok);

        let burning = burn_row_consistent(
            &[1.02],
            &[1.0],
            &[1.0],
            &[1.0e22],
            BURN_ROW_GAP_TOL,
            BURN_ROW_GAP_TOL,
            BURN_ROW_L1_TOL,
        );
        assert!(!burning.ok, "burning 2% mismatch must still fail");
        assert!(!burning.sum_ok && !burning.l1_ok);
    }

    #[test]
    fn along_bind_solution_slow_neutrino_matches_exact_derivative() {
        let dt = 10.0;
        let cut = 1.0e6;
        let jac = [0.0, 0.0, 0.0, 0.0];
        let df = [2.0e-3, -1.5e-3];
        let q = [1.0e18, 2.0e18];
        let d_eps_neu_dy = [3.0e16, -4.0e16];
        let d_eps_inst = 5.0e14;
        let got = along_bind_solution(
            dt,
            cut,
            &jac,
            &df,
            &q,
            &d_eps_neu_dy,
            1.0e12,
            d_eps_inst,
        );
        let want = d_eps_inst
            - (d_eps_neu_dy[0] * dt * df[0] + d_eps_neu_dy[1] * dt * df[1]);
        assert!(
            (got - want).abs() <= 1.0e-13 * want.abs(),
            "got={got:e} want={want:e}"
        );
    }

    #[test]
    fn along_bind_solution_mixed_fast_and_slow_matches_exact_implicit_step() {
        // Species 0,1 form a fast pair; species 2 is slow.
        let dt = 1.0e2;
        let cut = 1.0;
        let jac = [
            -2.0, 2.0, 0.0, // col 0
            3.0, -3.0, 0.0, // col 1
            0.0, 0.0, -1.0e-6, // col 2
        ];
        let df = [1.0e-4, -0.5e-4, 2.0e-5];
        let q = [1.0e18, 1.5e18, 2.0e18];
        let d_eps_neu_dy = [1.0e15, -2.0e15, 3.0e15];
        let fast = fast_species(dt, cut, &jac, 3);
        assert_eq!(fast, vec![true, true, false]);
        let mut m = fast_block(dt, &fast, &jac);
        let mut piv = [0usize; 3];
        lu_factor(&mut m, 3, &mut piv).expect("lu ok");
        let mut z = [dt * df[0], dt * df[1], dt * df[2]];
        lu_solve(&m, 3, &piv, &mut z);

        let got_zero = along_bind_solution(
            dt,
            cut,
            &jac,
            &df,
            &q,
            &d_eps_neu_dy,
            0.0,
            9.0e99,
        );
        let want_zero: f64 = (0..3).map(|i| (q[i] / dt) * z[i]).sum();
        assert!(
            (got_zero - want_zero).abs() <= 1.0e-13 * want_zero.abs(),
            "eps_neu=0 got={got_zero:e} want={want_zero:e}"
        );

        let d_eps_inst = 4.0e14;
        let got_neu = along_bind_solution(
            dt,
            cut,
            &jac,
            &df,
            &q,
            &d_eps_neu_dy,
            1.0e12,
            d_eps_inst,
        );
        let want_neu = d_eps_inst
            + (0..2).map(|i| q[i] * (z[i] / dt - df[i])).sum::<f64>()
            - (0..3).map(|i| d_eps_neu_dy[i] * z[i]).sum::<f64>();
        assert!(
            (got_neu - want_neu).abs() <= 1.0e-13 * want_neu.abs(),
            "eps_neu>0 got={got_neu:e} want={want_neu:e}"
        );
    }

    #[test]
    fn burn_row_weighted_cell_rule_unseen_l1_error_bound() {
        // N = 20 incoherent cells with alternating-sign gaps each at
        // 0.99 * cell_tol * E_tot cancel completely in sum_gap and pass both
        // sum_ok and cell_ok, leaving an unseen L1 sum equal to
        // N * 0.99 * cell_tol * E_tot (0.198 * E_tot). The default 0.1% L1
        // guard MUST catch it (l1_ok == false, ok == false).
        const N: usize = 20;
        let tol = BURN_ROW_GAP_TOL;
        let dm = [1.0_f64; N];
        let e_c = [1.0e10_f64; N];
        let e_tot = (N as f64) * 1.0e10_f64;
        let delta = 0.99 * tol * e_tot;
        let mut e_s = e_c;
        for (k, val) in e_s.iter_mut().enumerate() {
            *val += if k % 2 == 0 { delta } else { -delta };
        }
        let check = burn_row_consistent(
            &e_s,
            &e_c,
            &e_c,
            &dm,
            tol,
            tol,
            BURN_ROW_L1_TOL,
        );
        assert!(!check.ok);
        assert!(check.sum_ok);
        assert!(check.cell_ok);
        assert!(!check.l1_ok);
        assert!(check.sum_gap.abs() < 1e-3);
        assert!(check.worst_cell_share < tol);
        let l1_frac = check.l1_gap / check.sum_abs_c;
        let expected_frac = (N as f64) * 0.99 * tol;
        assert!((l1_frac - expected_frac).abs() < 1e-12);
        assert!(check.l1_gap <= (N as f64) * tol * check.sum_abs_c);

        // Relaxing l1_tol above 0.198 confirms the exact L1 bound behavior.
        let relaxed =
            burn_row_consistent(&e_s, &e_c, &e_c, &dm, tol, tol, 0.25);
        assert!(relaxed.ok);
        assert!(relaxed.l1_ok);
    }
}
