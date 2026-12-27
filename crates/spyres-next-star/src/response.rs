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
/// the value only. Leaves the slices alone and returns `false` when the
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
    true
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
}
